"""Verify a saved Blender rig and optionally render neutral/jaw/lip previews.

blender --background FILE.blend --python-exit-code 1 --python tools/blender_inspect.py
    -- --rig assets/rig.npz --out runs/blender-inspection [--render]

Uses Blender's bundled NumPy. Does not save changes to the input .blend file.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np


def positions(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        result = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get("co", result.reshape(-1))
        return result
    finally:
        evaluated.to_mesh_clear()


def apply_controls(obj, controls, pairs, weights):
    keys = obj.data.shape_keys.key_blocks
    for key in keys:
        key.value = 0.0
    for name, value in weights.items():
        keys[name].value = value
    for i, (a, b) in enumerate(pairs):
        keys[f"corrective_{i:02}"].value = weights.get(
            controls[int(a)], 0.0
        ) * weights.get(controls[int(b)], 0.0)
    bpy.context.view_layer.update()


def verify(obj, rig, metadata):
    faces = np.array([tuple(p.vertices) for p in obj.data.polygons])
    if not np.array_equal(faces, rig["faces"]):
        raise ValueError("Blender triangle topology/order differs from the rig")
    expected_names = (
        ["Basis"]
        + metadata["controls"]
        + [f"corrective_{i:02}" for i in range(len(rig["corrective_pairs"]))]
    )
    if list(obj.data.shape_keys.key_blocks.keys()) != expected_names:
        raise ValueError("Blender shape-key names/order differ from the rig")
    cases = [{}] + [{name: 1.0} for name in metadata["controls"]]
    cases += [
        {metadata["controls"][int(a)]: 1.0, metadata["controls"][int(b)]: 1.0}
        for a, b in rig["corrective_pairs"]
    ]
    max_error = 0.0
    for weights in cases:
        apply_controls(obj, metadata["controls"], rig["corrective_pairs"], weights)
        a = np.array([weights.get(n, 0.0) for n in metadata["controls"]])
        pair_weights = a[rig["corrective_pairs"]].prod(-1)
        expected = (
            rig["neutral"]
            + np.einsum("i,ivc->vc", a, rig["deltas"])
            + np.einsum("i,ivc->vc", pair_weights, rig["correctives"])
        )
        max_error = max(max_error, float(np.abs(positions(obj) - expected).max()))
    apply_controls(obj, metadata["controls"], rig["corrective_pairs"], {})
    if max_error > 1e-7:
        raise ValueError(f"Blender evaluated shape mismatch: {max_error} metres")
    return {"evaluated_cases": len(cases), "maximum_coordinate_error_m": max_error}


def render_previews(obj, rig, metadata, out):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.65, 0.65, 0.65)
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.background_type = "WORLD"
    scene.world = bpy.data.worlds.new("FaceResearchInspectionWorld")
    scene.world.color = (0.07, 0.07, 0.07)
    camera_data = bpy.data.cameras.new("FaceResearchInspectionCamera")
    camera = bpy.data.objects.new("FaceResearchInspectionCamera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = float(np.ptp(rig["neutral"], axis=0).max() * 1.15)
    camera_data.clip_start = 0.001
    camera_data.clip_end = 10.0
    center = Vector((rig["neutral"].min(0) + rig["neutral"].max(0)) / 2)
    cases = {
        "neutral": {},
        "jawOpen_025": {"jawOpen": 0.25},
        "jawOpen_050": {"jawOpen": 0.5},
        "jawOpen": {"jawOpen": 1.0},
        "jawLeft": {"jawLeft": 1.0},
        "jawRight": {"jawRight": 1.0},
        "mouthClose": {"mouthClose": 1.0},
        "jawOpen_mouthClose": {"jawOpen": 1.0, "mouthClose": 1.0},
        "eyeBlink": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
        "eyeSquint": {"eyeSquintLeft": 1.0, "eyeSquintRight": 1.0},
        "eyeWide": {"eyeWideLeft": 1.0, "eyeWideRight": 1.0},
        "mouthDimple": {"mouthDimpleLeft": 1.0, "mouthDimpleRight": 1.0},
        "mouthStretch": {"mouthStretchLeft": 1.0, "mouthStretchRight": 1.0},
    }
    paths = []
    for view, direction in {"front": (0, 0, 1), "side": (1, 0, 0)}.items():
        backward = Vector(direction)
        up = Vector((0, 1, 0))  # Keep FLAME's Y axis upright in both views.
        right = up.cross(backward)
        camera.location = center + backward * 0.7
        camera.rotation_euler = Matrix((right, up, backward)).transposed().to_euler()
        for name, weights in cases.items():
            apply_controls(obj, metadata["controls"], rig["corrective_pairs"], weights)
            path = out / f"{view}_{name}.png"
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            paths.append(str(path))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rig", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    out = Path(args.out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite inspection folder {out}")
    obj = bpy.data.objects.get("FaceResearchHead")
    if obj is None or obj.type != "MESH":
        raise ValueError("Open the .blend produced by tools/blender_rig.py")
    with np.load(args.rig, allow_pickle=False) as source:
        rig = {key: source[key] for key in source.files if key != "metadata"}
        metadata = json.loads(str(source["metadata"]))
    report = {
        "blender_version": bpy.app.version_string,
        "blender_build_hash": bpy.app.build_hash.decode(),
        "blend_file": bpy.data.filepath,
        "rig_sha256": hashlib.sha256(Path(args.rig).read_bytes()).hexdigest(),
        "vertices": len(obj.data.vertices),
        "triangles": len(obj.data.polygons),
        "shape_keys": len(obj.data.shape_keys.key_blocks),
        **verify(obj, rig, metadata),
        "limitations": [
            "Shape export parity does not establish anatomical acceptance.",
            "No triangle-level lip contact/intersection test is performed.",
            "Gaze is a runtime joint and is not previewed by expression shape keys.",
        ],
    }
    out.mkdir(parents=True)
    if args.render:
        report["renders"] = render_previews(obj, rig, metadata, out)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
