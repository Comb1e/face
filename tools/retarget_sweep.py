"""Choose the retargeting L1 weight and check the solver on real MMHead frames.

python tools/retarget_sweep.py --source data --mmhead-model FLAME2020.pkl
    --rig assets/rig_v2.npz --landmarks assets/landmark_embedding.npy --out runs/sweep.json

Uses a fixed, seeded clip sample with per-subject baselines from that sample.
The chosen weight is the smallest one whose antagonist co-activation is below
``--coactivation``; whether it also keeps the median landmark RMS rise within
``--rms-rise-m`` is reported as ``both_criteria_met``. Also compares the
active-set solver with SciPy L-BFGS-B on ``--check-frames`` at that weight.
"""

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import minimize
import torch

from face.config import ANTAGONISTS
from face.preparation import (
    MotionUnpickler,
    baseline_group,
    resample,
    settings_from_file,
    subject_baselines,
)
from face.retarget import FlameRetargeter, bounded_fit, coefficients, quality_gate


def sample(archive, settings, clips, seed):
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".pkl"))
        chosen = np.random.default_rng(seed).choice(len(names), clips, replace=False)
        sources = {}
        for i in sorted(chosen):
            s = MotionUnpickler(io.BytesIO(z.read(names[i]))).load()
            sources[Path(names[i]).stem] = np.concatenate(
                (np.asarray(s["expcodes"]), np.asarray(s["posecodes"])[:, 3:]), -1
            ).astype(np.float32)
    baselines = subject_baselines(sources, settings)
    frames = []
    for identifier, params in sources.items():
        _, p, valid = resample(
            np.arange(len(params)) / settings["mmhead_hz"],
            params,
            settings,
            nominal_hz=settings["mmhead_hz"],
        )
        frames.append((p - baselines[baseline_group(identifier)]["baseline"])[valid])
    return np.concatenate(frames)


def coactivation(controls):
    return max(
        float(((controls[:, i] > 0.3) & (controls[:, j] > 0.3)).mean())
        for i, j in ANTAGONISTS
    )


def lbfgs(retarget, rhs, settings):
    gram = retarget.gram.double().cpu().numpy()
    pairs = retarget.pairs.cpu().numpy()
    n = gram.shape[0] - len(pairs)

    def value(x, y):
        c = np.r_[x, x[pairs[:, 0]] * x[pairs[:, 1]]]
        jac = np.zeros((len(c), n))
        jac[np.arange(n), np.arange(n)] = 1
        rows = np.arange(len(pairs)) + n
        jac[rows, pairs[:, 0]] += x[pairs[:, 1]]
        jac[rows, pairs[:, 1]] += x[pairs[:, 0]]
        r = c @ gram - 2 * y
        f = c @ r + settings["ridge"] * x @ x + 2 * settings["sparsity"] * x.sum()
        g = jac.T @ (2 * (c @ gram - y)) + 2 * settings["ridge"] * x
        return f, g + 2 * settings["sparsity"]

    result = []
    for y in rhs.double().cpu().numpy():
        best = None
        for start in (np.zeros(n), np.full(n, 0.5)):
            r = minimize(
                value,
                start,
                args=(y,),
                jac=True,
                bounds=[(0, 1)] * n,
                method="L-BFGS-B",
                options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 20000},
            )
            best = r if best is None or r.fun < best.fun else best
        result.append(best.x)
    return torch.tensor(np.array(result), dtype=torch.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data")
    parser.add_argument("--mmhead-model", required=True)
    parser.add_argument("--rig", required=True)
    parser.add_argument("--landmarks", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--clips", type=int, default=400)
    parser.add_argument("--frames", type=int, default=20000)
    parser.add_argument("--check-frames", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--coactivation", type=float, default=0.01)
    parser.add_argument("--rms-rise-m", type=float, default=0.0001)
    parser.add_argument(
        "--weights", type=float, nargs="+", default=[0, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5]
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    settings = settings_from_file()
    archive = Path(args.source) / "MMHead" / "MMHead" / "facial_motion.zip"
    frames = sample(archive, settings, args.clips, args.seed)
    frames = frames[np.random.default_rng(args.seed).permutation(len(frames))]
    frames = frames[: args.frames]
    retarget = FlameRetargeter(
        args.mmhead_model, args.landmarks, args.rig, settings, args.device
    )
    sweep = []
    for weight in args.weights:
        retarget.settings = settings | {"sparsity": weight}
        controls, lm, surface, displacement = retarget.fit(frames)
        good = quality_gate(lm, surface, displacement, settings)
        sweep.append(
            {
                "sparsity": weight,
                "median_landmark_rms_m": float(np.median(lm)),
                "max_antagonist_coactivation": coactivation(controls[good]),
                "retention": float(good.mean()),
            }
        )
        print(json.dumps(sweep[-1]), flush=True)
    # The smallest weight meeting the co-activation criterion; the RMS-rise
    # criterion is reported, never relaxed silently.
    base = min(sweep, key=lambda s: s["sparsity"])["median_landmark_rms_m"]
    for s in sweep:
        s["median_landmark_rms_rise_m"] = s["median_landmark_rms_m"] - base
        s["rms_rise_within_limit"] = s["median_landmark_rms_rise_m"] <= args.rms_rise_m
    eligible = sorted(
        (s for s in sweep if s["max_antagonist_coactivation"] < args.coactivation),
        key=lambda s: s["sparsity"],
    )
    chosen = eligible[0]["sparsity"] if eligible else None
    both = [s for s in eligible if s["rms_rise_within_limit"]]
    # Solver check at the chosen weight (or zero), against L-BFGS-B objectives.
    check = settings | {"sparsity": chosen or 0.0}
    retarget.settings = check
    subset = frames[: args.check_frames]
    rhs = []
    with torch.inference_mode():
        for start in range(0, len(subset), 256):
            d = retarget.deformation(subset[start : start + 256])
            lm = retarget.source.landmarks(d).flatten(1) / 68**0.5
            sampled = d[:, retarget.sampled].flatten(1) / len(retarget.sampled) ** 0.5
            rhs.append(torch.cat((lm, sampled), -1) @ retarget.dictionary.T)
    rhs = torch.cat(rhs)
    ours = bounded_fit(
        retarget.gram,
        rhs,
        retarget.pairs,
        ridge=check["ridge"],
        sparsity=check["sparsity"],
        iterations=check["solver_iterations"],
        tolerance=check["solver_tolerance"],
    ).double()
    reference = lbfgs(retarget, rhs, check).to(ours.device)
    gram = retarget.lm_gram.double()
    lm_rhs = []
    norms = []
    with torch.inference_mode():
        for start in range(0, len(subset), 256):
            d = retarget.deformation(subset[start : start + 256])
            lm = retarget.source.landmarks(d).flatten(1) / 68**0.5
            lm_rhs.append(lm @ retarget.lm_dictionary.T)
            norms.append(lm.square().sum(-1))
    lm_rhs = torch.cat(lm_rhs).double()
    norms = torch.cat(norms).double()

    def landmark_rms(a):
        c = coefficients(a, retarget.pairs)
        return ((c * (c @ gram - 2 * lm_rhs)).sum(-1) + norms).clamp_min(0).sqrt()

    gap = (landmark_rms(ours) - landmark_rms(reference)).cpu().numpy()
    report = {
        "rig": str(Path(args.rig).resolve()),
        "settings": settings,
        "clips": args.clips,
        "frames": len(frames),
        "seed": args.seed,
        "criteria": {
            "max_antagonist_coactivation_below": args.coactivation,
            "median_landmark_rms_rise_at_most_m": args.rms_rise_m,
        },
        "sweep": sweep,
        "chosen_sparsity": chosen,
        "both_criteria_met": bool(both),
        "solver_check": {
            "frames": len(subset),
            "sparsity": check["sparsity"],
            "landmark_rms_gap_vs_lbfgsb_m_p50_p95_max": np.percentile(
                gap, [50, 95, 100]
            ).tolist(),
            "passed_p95_within_0_01_mm": bool(np.percentile(gap, 95) <= 1e-5),
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("chosen_sparsity", "both_criteria_met", "solver_check")
            }
        )
    )


if __name__ == "__main__":
    main()
