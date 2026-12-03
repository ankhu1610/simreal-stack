"""Statistics and figures: Wilson CIs, sim-vs-real gap, checkpoint ranking, small-N -> large-N prediction."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, spearmanr

ENVS = ["nominal_sim", "calibrated_sim", "real"]
COL = {"nominal_sim": "#d1495b", "calibrated_sim": "#2e86ab", "real": "#222222"}
LBL = {"nominal_sim": "Nominal sim", "calibrated_sim": "Calibrated sim", "real": "Real (N=2000)"}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    # exact endpoints when all trials fail / succeed (float rounding otherwise leaves 0.99999... < 1)
    return np.where(k == 0, 0.0, c - h), np.where(k == n, 1.0, c + h)


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def analyze(res: Path):
    d = np.load(res / "eval_outcomes.npz")
    agents = sorted({k.split("|")[0] for k in d.files})
    bc = [a for a in agents if a.startswith("bc_") and not a.endswith("+I")]
    rate = {(a, e): float(d[f"{a}|{e}"].mean()) for a in agents for e in ENVS}
    n = {e: len(d[f"{agents[0]}|{e}"]) for e in ENVS}

    # ---------------------------------------------------------------- table
    rows = []
    for a in agents:
        r = {"agent": a}
        for e in ENVS:
            k = d[f"{a}|{e}"].sum()
            lo, hi = wilson(k, n[e])
            r[e] = rate[(a, e)]
            r[e + "_ci"] = [float(lo), float(hi)]
            r[e + "_pos_err_mm_p50"] = float(np.median(d[f"{a}|{e}|pos_err"]) * 1000)
        rows.append(r)

    # ---------------------------------------------------------------- sim-to-real gap over BC checkpoints
    real = np.array([rate[(a, "real")] for a in bc])
    gap = {}
    for e in ("nominal_sim", "calibrated_sim"):
        s = np.array([rate[(a, e)] for a in bc])
        gap[e] = {"mean_abs_error_vs_real": float(np.mean(np.abs(s - real))),
                  "mean_signed_bias": float(np.mean(s - real)),
                  "spearman_rank_vs_real": float(spearmanr(s, real).statistic),
                  # tie-aware: the sim's pick is within 1 pct. pt of the best real checkpoint
                  "picks_best_real_checkpoint": bool(real[int(np.argmax(s))] >= real.max() - 0.01),
                  "sim_pick": bc[int(np.argmax(s))], "sim_pick_real_success": float(real[int(np.argmax(s))])}

    # ---------------------------------------------------------------- small-N real budget -> predict N=2000 real
    rng = np.random.default_rng(0)
    budgets = [5, 10, 20, 50, 100, 200]
    draws = 300
    pred = {"real_only": {}, "calibrated_sim_only": {}, "calibrated_sim+small_real": {}, "nominal_sim+small_real": {}}
    coverage = {}
    sim_cal = np.array([rate[(a, "calibrated_sim")] for a in bc])
    sim_nom = np.array([rate[(a, "nominal_sim")] for a in bc])
    outs = np.stack([d[f"{a}|real"] for a in bc])            # (C, 2000)
    for B in budgets:
        err = {k: [] for k in pred}
        cov = []
        for _ in range(draws):
            idx = rng.choice(outs.shape[1], B, replace=False)
            k = outs[:, idx].sum(1)
            p_small = k / B
            lo, hi = wilson(k, B)
            cov.append(np.mean((real >= lo) & (real <= hi)))
            # pool ALL small real trials across checkpoints to estimate one logit-space sim bias
            def corrected(sim):
                delta = np.mean(logit((k + 0.5) / (B + 1))) - np.mean(logit(sim))
                return sigmoid(logit(sim) + delta)
            err["real_only"].append(np.mean(np.abs(p_small - real)))
            err["calibrated_sim_only"].append(np.mean(np.abs(sim_cal - real)))
            err["calibrated_sim+small_real"].append(np.mean(np.abs(corrected(sim_cal) - real)))
            err["nominal_sim+small_real"].append(np.mean(np.abs(corrected(sim_nom) - real)))
        for kk in pred:
            pred[kk][B] = float(np.mean(err[kk]))
        coverage[B] = float(np.mean(cov))
    # real trials needed (real-only) to match the combined estimator at N=20, via MAE ~ c/sqrt(N)
    c_real = np.mean([pred["real_only"][B] * np.sqrt(B) for B in budgets])
    equiv_n = float((c_real / pred["calibrated_sim+small_real"][20]) ** 2)

    integral = {a: {"without_I": rate[(a, "real")], "with_I": rate[(a + "+I", "real")],
                    "calibrated_sim_with_I": rate[(a + "+I", "calibrated_sim")]}
                for a in agents if not a.endswith("+I") and a + "+I" in agents}
    summary = {"n_trials": n, "table": rows, "integral_action_real_success": integral, "sim_to_real_gap_over_checkpoints": gap,
               "small_to_large_prediction_MAE": pred, "wilson95_coverage_real_only": coverage,
               "real_only_trials_needed_to_match_combined_at_20": equiv_n,
               "best_real_checkpoint": bc[int(np.argmax(real))]}
    (res / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    figures(res, d, bc, rate, n, pred, budgets)
    print_summary(summary, bc, rate)
    return summary


def figures(res, d, bc, rate, n, pred, budgets):
    figdir = res / "figs"
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # 1. checkpoint curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, pol in zip(axes, ("nominal", "calibrated")):
        names = [a for a in bc if a.startswith(f"bc_{pol}_")]
        ep = [int(a.split("ep")[-1]) for a in names]
        for e in ENVS:
            y = np.array([rate[(a, e)] for a in names])
            lo, hi = wilson(y * n[e], n[e])
            ax.plot(ep, y, "o-", color=COL[e], label=LBL[e], lw=2 if e == "real" else 1.5)
            ax.fill_between(ep, lo, hi, color=COL[e], alpha=0.15)
        ax.set_xscale("log"); ax.set_xlabel("training epoch (checkpoint)")
        ax.set_xticks(ep); ax.set_xticklabels([str(x) for x in ep]); ax.minorticks_off()
        ax.set_title(f"BC trained on {pol}-sim demos")
    axes[0].set_ylabel("success rate (Wilson 95% CI)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(figdir / "checkpoint_curves.png", dpi=150); plt.close(fig)

    # 2. sim vs real scatter
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    real = np.array([rate[(a, "real")] for a in bc])
    for e in ("nominal_sim", "calibrated_sim"):
        ax.scatter([rate[(a, e)] for a in bc], real, color=COL[e], label=LBL[e], s=28)
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1)
    ax.set_xlabel("predicted success (simulation)"); ax.set_ylabel("real success (N=2000)")
    ax.set_title("Does sim predict real?"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(figdir / "sim_vs_real.png", dpi=150); plt.close(fig)

    # 3. real-trial budget
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    sty = {"real_only": ("#222", "Real trials only"), "calibrated_sim+small_real": ("#2e86ab", "Calibrated sim + N real"),
           "nominal_sim+small_real": ("#d1495b", "Nominal sim + N real"), "calibrated_sim_only": ("#2e86ab", "Calibrated sim only")}
    for k, (c, l) in sty.items():
        ax.plot(budgets, [100 * pred[k][B] for B in budgets], "o-" if "only" not in k or k == "real_only" else "--",
                color=c, label=l, alpha=1 if k != "calibrated_sim_only" else 0.5)
    ax.set_xscale("log"); ax.set_xlabel("real trials per checkpoint (N)")
    ax.set_ylabel("error vs N=2000 truth (pct. pts, MAE)")
    ax.set_title("Small real test + sim -> large-scale estimate"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(figdir / "real_trial_budget.png", dpi=150); plt.close(fig)

    # 4. sysid traces
    tr = np.load(res / "sysid_traces.npz")
    t = np.arange(tr["real"].shape[1]) * 0.002
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, j, nm in zip(axes, (0, 2), ("shoulder", "wrist")):
        ax.plot(t, np.degrees(tr["real"][0, :, j]), color="#222", lw=2, label="real (measured)")
        ax.plot(t, np.degrees(tr["nominal"][0, :, j]), color=COL["nominal_sim"], lw=1.2, label="nominal sim")
        ax.plot(t, np.degrees(tr["calibrated"][0, :, j]), "--", color=COL["calibrated_sim"], lw=1.2, label="calibrated sim")
        ax.set_title(f"held-out trajectory: {nm} joint"); ax.set_xlabel("time [s]"); ax.set_ylabel("angle [deg]")
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(figdir / "sysid_heldout.png", dpi=150); plt.close(fig)


def print_summary(s, bc, rate):
    print(f"{'agent':28s} {'nomSim':>7s} {'calSim':>7s} {'real':>7s}")
    for r in s["table"]:
        print(f"{r['agent']:28s} {r['nominal_sim']:7.3f} {r['calibrated_sim']:7.3f} {r['real']:7.3f}")
    print(json.dumps({k: s[k] for k in ("integral_action_real_success", "sim_to_real_gap_over_checkpoints", "small_to_large_prediction_MAE",
                                        "wilson95_coverage_real_only", "real_only_trials_needed_to_match_combined_at_20",
                                        "best_real_checkpoint")}, indent=1))
