"""Loopback HTTP and Server-Sent Events for a single live inference session."""

from __future__ import annotations

import base64
import json
import socket
from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from threading import Condition, Event, Lock, Thread
from time import monotonic
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import torch

from .chat import LiveChat, Phase


class Stream:
    """An ordered event queue with a replaceable slot for regular mesh frames."""

    def __init__(self):
        self.id = uuid4().hex
        self.closed = False
        self.changed = Condition()
        self.events = deque()
        self.frame = None
        self.serial = 0

    def publish(self, event):
        with self.changed:
            if self.closed:
                return
            self.serial += 1
            entry = self.serial, event
            if event["kind"] == "frame" and not event["keyframe"]:
                self.frame = entry
            elif len(self.events) < 256:
                self.events.append(entry)
            else:
                self.closed = True
            self.changed.notify()

    def read(self):
        with self.changed:
            self.changed.wait_for(
                lambda: self.closed or self.events or self.frame, timeout=1
            )
            if self.closed:
                return None
            if self.events and (
                self.frame is None or self.events[0][0] < self.frame[0]
            ):
                return self.events.popleft()[1]
            if self.frame is not None:
                _, event = self.frame
                self.frame = None
                return event
            return {}

    def close(self):
        with self.changed:
            self.closed = True
            self.events.clear()
            self.frame = None
            self.changed.notify()


class ChatWorker:
    def __init__(self, system):
        self.system = system
        self.stream = self.chat = None
        self.commands = Queue()
        self.command_lock = Lock()
        self.stopping = Event()
        self.deadline = 0.0
        self.thread = Thread(target=self.run, name="face-inference")
        self.thread.start()

    def call(self, operation, **data):
        result = Future()
        with self.command_lock:
            if self.stopping.is_set():
                raise RuntimeError("The inference worker has stopped")
            self.commands.put((operation, data, result))
        return result.result()

    def close(self):
        with self.command_lock:
            self.stopping.set()
        self.thread.join()

    def command(self, command):
        operation, data, result = command
        try:
            if operation == "open":
                if self.stream is not None and not self.stream.closed:
                    if data["replace"] != self.stream.id:
                        raise ValueError("A browser session is already connected")
                    self.stream.close()
                stream = Stream()
                if hasattr(self.system, "completed_stages"):
                    from .reflex_chat import ReflexChat

                    chat = ReflexChat(self.system, stream.publish)
                else:
                    chat = LiveChat(self.system, stream.publish)
                self.stream, self.chat = stream, chat
                self.deadline = monotonic()
                result.set_result(stream)
                return
            if self.stream is None or data["session"] != self.stream.id:
                if operation == "close":
                    result.set_result(None)
                    return
                raise ValueError("This session has ended. Reload the page.")
            if operation == "close":
                self.stream.close()
                self.stream = self.chat = None
            elif data["revision"] != self.chat.revision:
                raise ValueError("The session changed. Try again.")
            elif operation == "turn":
                previous_turn = self.chat.turn
                try:
                    self.chat.submit(data["text"], data["system_prompt"])
                except (RuntimeError, ValueError):
                    if previous_turn is None:
                        self.chat.stop()
                    raise
            elif operation == "stop":
                self.chat.stop()
            elif operation == "reset":
                self.chat.reset()
            result.set_result(None)
        except Exception as error:
            result.set_exception(error)

    @torch.inference_mode()
    def run(self):
        try:
            qwen = self.system.qwen
            outputs = [
                value for name, value in qwen.named_parameters() if ".lora_B." in name
            ]
            # Control checkpoints have zero LoRA output matrices. Skipping their
            # exact zero contribution saves two projections per adapted linear.
            zero_lora = outputs and not any(
                torch.count_nonzero(value).item() for value in outputs
            )
            with qwen.hf.disable_adapter() if zero_lora else nullcontext():
                self.serve()
        finally:
            with self.command_lock:
                self.stopping.set()
            if self.stream is not None:
                self.stream.close()
            while True:
                try:
                    _, _, result = self.commands.get_nowait()
                except Empty:
                    break
                result.set_exception(RuntimeError("The inference worker has stopped"))

    def serve(self):
        overdue = 0
        while not self.stopping.is_set():
            try:
                self.command(self.commands.get_nowait())
            except Empty:
                pass
            if self.stream is not None and self.stream.closed:
                self.stream = self.chat = None
            chat = self.chat
            timeout = 0.1
            if chat is not None and (chat.running or chat.turn is not None):
                try:
                    now = monotonic()
                    if chat.running and now >= self.deadline:
                        lag = now - self.deadline
                        if lag > 0.1:
                            self.deadline = now
                        self.deadline += 1 / chat.hz
                        chat.tick(lag * 1000)
                        overdue += 1
                    if (
                        chat.phase in (Phase.PREFILLING, Phase.REACTING)
                        or monotonic() < self.deadline
                        or overdue >= 2
                    ):
                        was_running = chat.running
                        worked = chat.language_step()
                        if chat.running and not was_running:
                            self.deadline = monotonic()
                        overdue = 0
                        if worked:
                            continue
                    timeout = max(0, min(timeout, self.deadline - monotonic()))
                except (RuntimeError, ValueError) as error:
                    if chat.turn is not None:
                        chat.stop(str(error))
                    else:
                        chat.running = False
                        chat.emit("error", error=str(error))
            try:
                self.command(self.commands.get(timeout=timeout))
            except Empty:
                pass


def serve_chat(system, port=8766):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rig = system.plant.geometry
    if rig is None or not rig.metadata["calibrated"]:
        raise ValueError("Live chat requires a calibrated FLAME rig")
    scene = {
        "faces": rig.faces.cpu().tolist(),
        "neutral": rig.neutral.cpu().tolist(),
        "hz": system.config["plant"]["hz"],
    }
    assets = {
        url: (Path(__file__).with_name(file).read_bytes(), mime)
        for url, file, mime in (
            ("/", "chat.html", "text/html"),
            ("/mesh.js", "mesh.js", "text/javascript"),
        )
    }
    scene_json = json.dumps(scene, separators=(",", ":")).encode()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def reply(self, status, data, mime="application/json"):
            raw = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def local(self):
            return self.headers.get("Host") == authority

        def do_GET(self):
            if not self.local():
                self.reply(403, {"error": "Use the loopback URL printed by face"})
                return
            url = urlsplit(self.path)
            if url.path in assets:
                self.reply(200, *assets[url.path])
            elif url.path == "/scene":
                self.reply(200, scene_json)
            elif url.path == "/events":
                self.events(parse_qs(url.query).get("replace", [None])[0])
            else:
                self.reply(404, {"error": "Unknown resource"})

        def events(self, replace):
            try:
                stream = worker.call("open", replace=replace)
            except (ValueError, RuntimeError) as error:
                self.reply(409, {"error": str(error)})
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.write_event({"kind": "session", "session": stream.id})
                while not worker.stopping.is_set():
                    event = stream.read()
                    if event is None:
                        break
                    if not event:
                        self.wfile.write(b": keepalive\n\n")
                    else:
                        self.write_event(event)
            except OSError:
                pass
            finally:
                stream.close()
                if not worker.stopping.is_set():
                    try:
                        worker.call("close", session=stream.id)
                    except RuntimeError:
                        pass

        def write_event(self, event):
            if event["kind"] == "frame":
                event = {
                    **event,
                    "vertices": base64.b64encode(event["vertices"]).decode("ascii"),
                }
                if "felt" in event:
                    event["felt"] = base64.b64encode(event["felt"]).decode("ascii")
            payload = json.dumps(event, separators=(",", ":"), ensure_ascii=True)
            self.wfile.write(("data: " + payload + "\n\n").encode())

        def do_POST(self):
            operations = {"/turn": "turn", "/stop": "stop", "/reset": "reset"}
            if self.path not in operations:
                self.reply(404, {"error": "Unknown resource"})
                return
            if not self.local() or self.headers.get("Origin") != "http://" + authority:
                self.reply(403, {"error": "Use the local chat page"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 256 * 1024:
                    raise ValueError("Invalid request size")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                worker.call(
                    operations[self.path],
                    session=body.get("session"),
                    revision=body.get("revision"),
                    text=body.get("text"),
                    system_prompt=body.get("system_prompt", ""),
                )
                self.reply(200, {"accepted": True})
            except (RuntimeError, ValueError) as error:
                self.reply(400, {"error": str(error)})

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        authority = f"127.0.0.1:{server.server_port}"
        worker = ChatWorker(system)
        print(f"Chat at http://{authority} . Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            worker.close()
