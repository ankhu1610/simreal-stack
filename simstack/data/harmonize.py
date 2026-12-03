"""Ingest multi-source robot data into the canonical schema, validate, quarantine, version and release."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

from ..arm import fk

CANON_RATE = 50.0
_TIME = {"s": 1.0, "ms": 1e-3}
_ANG = {"rad": 1.0, "deg": np.pi / 180}
_LEN = {"m": 1.0, "mm": 1e-3}


def load_registry(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- readers
def _read_npz(path, f):
    d = np.load(path)
    return {k: np.asarray(d[v], dtype=np.float64) for k, v in f.items()}


def _read_csv(path, f):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    col = lambda name: np.array([float(r[name]) for r in rows])
    out = {}
    for k, v in f.items():
        out[k] = col(v) if isinstance(v, str) else np.stack([col(c) for c in v], -1)
    return out


def to_canonical(raw: dict, src: dict, canon: dict) -> tuple[dict, list[str]]:
    """Apply unit, order, sign, offset and frame conversions, dedupe and resample to 50 Hz."""
    fixes = []
    order = [src["joint_order"].index(j) for j in canon["joints"]]
    sign = np.array(src["joint_sign"], dtype=float)
    off = np.array(src["joint_offset_rad"], dtype=float)
    a, ln = _ANG[src["angle_unit"]], _LEN[src["length_unit"]]
    t = raw["t"] * _TIME[src["time_unit"]]
    q = raw["q"][:, order] * a * sign + off
    qd = raw["qd"][:, order] * a * sign
    act = raw["action"][:, order] * a * sign + off
    g = np.asarray(raw["goal"], dtype=float)
    if g.ndim == 2:                       # per-row goal columns (CSV): must be constant within an episode
        if not np.allclose(g, g[0], equal_nan=True):
            fixes.append("WARNING goal not constant")
        g = g[0]
    goal = np.array([g[0] * ln - src["base_offset_m"][0], g[1] * ln - src["base_offset_m"][1], g[2] * a])

    # exact-duplicate timestamps (logger re-sends) are a known benign issue: drop and record
    keep = np.concatenate([[True], np.diff(t) != 0])
    if not keep.all():
        fixes.append(f"dropped {int((~keep).sum())} duplicate samples")
        t, q, qd, act = t[keep], q[keep], qd[keep], act[keep]
    ep = {"t_raw": t, "q": q, "qd": qd, "action": act, "goal": goal}
    if len(t) > 1 and np.all(np.diff(t) > 0) and np.isfinite(q).all():
        grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / CANON_RATE)
        interp = lambda x: np.stack([np.interp(grid, t, x[:, j]) for j in range(x.shape[1])], -1)
        if src["rate_hz"] != CANON_RATE or not np.allclose(np.diff(t), 1 / CANON_RATE, atol=1e-6):
            fixes.append(f"resampled {src['rate_hz']} Hz -> {CANON_RATE:.0f} Hz")
        ep.update(t=grid - grid[0], q=interp(q), qd=interp(qd), action=interp(act))
    else:
        ep["t"] = t
    return ep, fixes


# --------------------------------------------------------------------------- validators
def validate_episode(ep: dict, src: dict, canon: dict) -> dict[str, bool]:
    """Each check returns True if the episode passes it."""
    lim = np.array([canon["joint_limits_rad"][j] for j in canon["joints"]])
    t_raw, q, qd = ep["t_raw"], ep["q"], ep["qd"]
    checks = {}
    checks["finite"] = bool(all(np.isfinite(ep[k]).all() for k in ("q", "qd", "action", "goal")))
    checks["min_length_2s"] = bool(len(t_raw) > 1 and (t_raw[-1] - t_raw[0]) >= 2.0)
    checks["monotonic_time"] = bool(np.all(np.diff(t_raw) > 0))
    if len(t_raw) > 2 and checks["monotonic_time"]:
        rate = 1.0 / np.median(np.diff(t_raw))
        checks["declared_rate"] = bool(abs(rate - src["rate_hz"]) / src["rate_hz"] < 0.1)
    else:
        checks["declared_rate"] = False
    if not (checks["finite"] and checks["monotonic_time"] and checks["min_length_2s"]):
        checks.update(joint_limits=False, vel_consistency=False, goal_fk_consistency=False)
        return checks
    checks["joint_limits"] = bool(np.all((q >= lim[:, 0]) & (q <= lim[:, 1])))
    # finite-difference velocity must agree with logged velocity -> catches pos/vel unit mixing
    fd = np.gradient(q, ep["t"], axis=0)
    # least-squares slope fd = k * qd per joint. Clean data gives k ~ 0.2-1.0 (servo transients inside a
    # control period are averaged by the 50 Hz finite difference); unit mixing gives k ~ 57 or 1/57.
    k = (fd * qd).sum(0) / ((qd**2).sum(0) + 1e-12)
    # Joints with little travel have qd dominated by servo oscillation, so judge only joints that move > 0.3 rad.
    moving = (q.max(0) - q.min(0)) > 0.3
    checks["vel_consistency"] = bool(np.all((k[moving] > 1 / 8) & (k[moving] < 8.0)))
    # demos are successful reaches: final FK must land on the goal -> catches order/sign/offset/frame errors
    L = np.array(canon["link_lengths_m"])
    err = np.linalg.norm(fk(q[-1:], L)[0, :2] - ep["goal"][:2])
    checks["goal_fk_consistency"] = bool(err < 0.02)
    return checks


# --------------------------------------------------------------------------- pipeline
def harmonize(raw_root: Path, registry_path: Path, out_dir: Path, name: str,
              sources: list[str] | None = None) -> dict:
    reg = load_registry(registry_path)
    canon = reg["canonical"]
    sources = sources or list(reg["sources"])
    accepted, quarantine, file_hashes, fix_log = [], [], {}, {}
    check_counts: dict[str, list[int]] = {}
    for s in sources:
        src = reg["sources"][s]
        reader = _read_npz if src["format"] == "npz" else _read_csv
        files = sorted((raw_root / s).glob("*." + src["format"]))
        for fpath in files:
            rel = f"{s}/{fpath.name}"
            file_hashes[rel] = sha256(fpath)
            ep, fixes = to_canonical(reader(fpath, src["fields"]), src, canon)
            checks = validate_episode(ep, src, canon)
            for k, v in checks.items():
                check_counts.setdefault(k, [0, 0])[0 if v else 1] += 1
            if fixes:
                fix_log[rel] = fixes
            if all(checks.values()):
                accepted.append((rel, s, ep))
            else:
                quarantine.append({"file": rel, "failed": [k for k, v in checks.items() if not v]})

    T = min(len(e["t"]) for _, _, e in accepted)
    arrays = {
        "q": np.stack([e["q"][:T] for *_, e in accepted]).astype(np.float32),
        "qd": np.stack([e["qd"][:T] for *_, e in accepted]).astype(np.float32),
        "action": np.stack([e["action"][:T] for *_, e in accepted]).astype(np.float32),
        "goal": np.stack([e["goal"] for *_, e in accepted]).astype(np.float32),
        "t": accepted[0][2]["t"][:T].astype(np.float32),
    }
    content_hash = hashlib.sha256(b"".join(arrays[k].tobytes() for k in sorted(arrays))).hexdigest()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / f"{name}.npz"
    np.savez_compressed(data_path, **arrays, episode_file=np.array([r for r, *_ in accepted]),
                        episode_source=np.array([s for _, s, _ in accepted]))
    manifest = {
        "dataset": name,
        "version": content_hash[:12],
        "created_unix": int(time.time()),
        "schema": {"rate_hz": CANON_RATE, "joints": canon["joints"], "steps_per_episode": T,
                   "units": {"q": "rad", "qd": "rad/s", "action": "rad (joint target)", "goal": "m, m, rad"}},
        "registry_sha256": sha256(registry_path),
        "content_sha256": content_hash,
        "data_file_sha256": sha256(data_path),
        "counts": {"files": len(file_hashes), "accepted": len(accepted), "quarantined": len(quarantine),
                   "per_source": {s: sum(1 for _, ss, _ in accepted if ss == s) for s in sources}},
        "checks_pass_fail": check_counts,
        "quarantine": quarantine,
        "fixes_applied": {"episodes_with_fixes": len(fix_log),
                          "examples": dict(list(fix_log.items())[:5])},
        "quality": quality_metrics(arrays),
        "source_files_sha256": file_hashes,
    }
    (out_dir / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def quality_metrics(arr) -> dict:
    jerk = np.diff(arr["action"], n=3, axis=1)
    L = np.array([0.30, 0.25, 0.15])
    final_err = np.linalg.norm(fk(arr["q"][:, -1].astype(np.float64), L)[:, :2] - arr["goal"][:, :2], axis=1)
    return {
        "episodes": int(arr["q"].shape[0]),
        "action_jerk_rms": float(np.sqrt((jerk**2).mean())),
        "final_pos_err_mm_p50": float(np.median(final_err) * 1000),
        "final_pos_err_mm_p95": float(np.percentile(final_err, 95) * 1000),
        "goal_coverage_x_m": [float(arr["goal"][:, 0].min()), float(arr["goal"][:, 0].max())],
        "goal_coverage_y_m": [float(arr["goal"][:, 1].min()), float(arr["goal"][:, 1].max())],
    }


def validate_snapshot(out_dir: Path, name: str, registry_path: Path) -> dict:
    """Independent pre-release check: recompute hashes and re-run invariants on the stored snapshot."""
    man = json.loads((out_dir / f"{name}.manifest.json").read_text())
    data_path = out_dir / f"{name}.npz"
    d = np.load(data_path)
    arrays = {k: d[k] for k in ("q", "qd", "action", "goal", "t")}
    content = hashlib.sha256(b"".join(arrays[k].tobytes() for k in sorted(arrays))).hexdigest()
    canon = load_registry(registry_path)["canonical"]
    lim = np.array([canon["joint_limits_rad"][j] for j in canon["joints"]])
    res = {
        "data_file_hash_matches": sha256(data_path) == man["data_file_sha256"],
        "content_hash_matches": content == man["content_sha256"],
        "registry_unchanged": sha256(registry_path) == man["registry_sha256"],
        "episode_count_matches": int(arrays["q"].shape[0]) == man["counts"]["accepted"],
        "all_finite": bool(all(np.isfinite(v).all() for v in arrays.values())),
        "within_joint_limits": bool(np.all((arrays["q"] >= lim[:, 0]) & (arrays["q"] <= lim[:, 1]))),
        "uniform_50hz": bool(np.allclose(np.diff(arrays["t"]), 0.02, atol=1e-4)),
    }
    res["RELEASE_OK"] = all(res.values())
    return res
