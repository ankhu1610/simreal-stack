"""Offline behaviour cloning on real public robot data (SO-100 + ALOHA), single- and cross-embodiment.

Task: predict the operator's command (action) from the robot's state history. The datasets have no robot or scene
for closed-loop evaluation, so evaluation is OFFLINE on held-out episodes, against honest baselines:
  hold        action = current state
  const-vel   action = state + lag * (state - previous state), lag from the measured action->state latency
  ridge       linear regression on the same features
Models:
  per-robot   one MLP per embodiment
  shared      one MLP for both embodiments: per-embodiment normalisation, zero-padding to 14 dims, embodiment
              one-hot, masked loss (possible only because the registry maps both into one canonical schema)
  shared-raw  ABLATION: same shared MLP but WITHOUT harmonisation (SO-100 stays in degrees and raw gripper units,
              one global normalisation), i.e. what naive concatenation of datasets gives
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EMBS = ("so100", "aloha")
D = 14                 # padded dimension (ALOHA: 12 joints + 2 grippers)


def load(path: Path, manifest: dict):
    d = np.load(path)
    out = {}
    for e in EMBS:
        m = manifest["embodiments"][e]
        out[e] = {"state": d[f"{e}_state"].astype(np.float64), "action": d[f"{e}_action"].astype(np.float64),
                  "t": d[f"{e}_t"].astype(np.float64), "ep": d[f"{e}_episode"], "n_j": m["dims"]["joints"],
                  "dim": m["dims"]["total"], "fps": m["fps"],
                  "lag": int(round(m["findings"]["action_to_state_lag_frames_median"]))}
    return out


def split_episodes(eps, seed, n_test=10, n_val=5):
    u = np.unique(eps)
    r = np.random.default_rng(seed).permutation(u)
    return set(r[n_test + n_val:].tolist()), set(r[n_test:n_test + n_val].tolist()), set(r[:n_test].tolist())


def features(x):
    """State, per-frame state change (previous frame; zero at episode start), time since start."""
    s, ep = x["state"], x["ep"]
    prev = np.vstack([s[:1], s[:-1]])
    first = np.concatenate([[True], ep[1:] != ep[:-1]])
    prev[first] = s[first]
    return np.concatenate([s, (s - prev) * x["fps"], x["t"][:, None]], 1), s - prev


def select(x, eps):
    return np.isin(x["ep"], list(eps))


class MLP(nn.Module):
    def __init__(self, d_in, d_out, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, d_out))

    def forward(self, x):
        return self.net(x)


def metrics(pred, true, n_j):
    err = pred - true
    return {"joint_rmse_deg": float(np.degrees(np.sqrt(np.mean(err[:, :n_j] ** 2)))),
            "gripper_rmse": float(np.sqrt(np.mean(err[:, n_j:] ** 2)))}


def fit_mlp(X, Y, W, Xv, Yv, Wv, epochs=150, lr=1e-3, batch=1024, seed=0):
    """Masked MSE (W = 1 on valid output dims), early stopping on validation loss."""
    torch.manual_seed(seed)
    X, Y, W, Xv, Yv, Wv = (torch.tensor(a, dtype=torch.float32, device=DEV) for a in (X, Y, W, Xv, Yv, Wv))
    model = MLP(X.shape[1], Y.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            loss = (((model(X[b]) - Y[b]) ** 2) * W[b]).sum() / W[b].sum()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float((((model(Xv) - Yv) ** 2) * Wv).sum() / Wv.sum())
        if vl < best - 1e-5:
            best, best_state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 15:
                break
    model.load_state_dict(best_state)
    return model


def predict(model, X):
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32, device=DEV)).cpu().numpy()


def run(data: dict, seed: int, so100_train_eps: int | None = None) -> dict:
    """One seed: train all models, return test metrics per embodiment (canonical units)."""
    res = {e: {} for e in EMBS}
    parts = {}
    for e in EMBS:
        x = data[e]
        tr, va, te = split_episodes(x["ep"], seed)
        if e == "so100" and so100_train_eps is not None:
            tr = set(sorted(tr)[:so100_train_eps])
        F, dS = features(x)
        Y = x["action"] - x["state"]                       # predict command offset from current state
        idx = {k: select(x, s) for k, s in (("tr", tr), ("va", va), ("te", te))}
        parts[e] = (F, Y, idx, x)
        s_te, a_te = x["state"][idx["te"]], x["action"][idx["te"]]
        res[e]["hold"] = metrics(s_te, a_te, x["n_j"])
        res[e]["const_vel"] = metrics(s_te + x["lag"] * dS[idx["te"]], a_te, x["n_j"])
        Xtr = np.c_[F[idx["tr"]], np.ones(idx["tr"].sum())]
        Wr = np.linalg.solve(Xtr.T @ Xtr + 1e-3 * np.eye(Xtr.shape[1]), Xtr.T @ Y[idx["tr"]])
        res[e]["ridge"] = metrics(s_te + np.c_[F[idx["te"]], np.ones(idx["te"].sum())] @ Wr, a_te, x["n_j"])
        # per-robot MLP (per-embodiment normalisation)
        fm, fs = F[idx["tr"]].mean(0), F[idx["tr"]].std(0) + 1e-6
        ym, ys = Y[idx["tr"]].mean(0), Y[idx["tr"]].std(0) + 1e-6
        nz = lambda a, m, s: (a - m) / s
        model = fit_mlp(nz(F[idx["tr"]], fm, fs), nz(Y[idx["tr"]], ym, ys), np.ones_like(Y[idx["tr"]]),
                        nz(F[idx["va"]], fm, fs), nz(Y[idx["va"]], ym, ys), np.ones_like(Y[idx["va"]]), seed=seed)
        res[e]["mlp_per_robot"] = metrics(s_te + predict(model, nz(F[idx["te"]], fm, fs)) * ys + ym, a_te, x["n_j"])
        res[e]["train_episodes"] = len(tr)

    def shared(harmonised: bool):
        """Shared model over both embodiments. harmonised=False reproduces naive concatenation."""
        packs = {}
        for e in EMBS:
            F, Y, idx, x = parts[e]
            n, dim = len(F), x["dim"]
            if not harmonised and e == "so100":          # undo the harmonisation: degrees + raw gripper units
                scale = np.r_[np.full(x["n_j"], 180 / np.pi), np.full(dim - x["n_j"], 35.0)]
                F = np.c_[F[:, :dim] * scale, F[:, dim:2 * dim] * scale, F[:, -1:]]
                Y = Y * scale
            else:
                scale = np.ones(dim)
            pad = lambda a: np.c_[a, np.zeros((len(a), D - a.shape[1]))]
            Fp = np.c_[pad(F[:, :dim]), pad(F[:, dim:2 * dim]), F[:, -1:], np.tile(np.eye(2)[EMBS.index(e)], (n, 1))]
            packs[e] = (Fp, pad(Y), pad(np.ones((n, dim))), idx, scale)
        if harmonised:                                  # per-embodiment normalisation (part of the registry contract)
            stats = {}
            for e, (Fp, Yp, Wp, idx, _) in packs.items():
                tr = idx["tr"]
                fm, fs = Fp[tr].mean(0), Fp[tr].std(0) + 1e-6
                fm[-2:], fs[-2:] = 0, 1
                ym, ys = Yp[tr].mean(0), Yp[tr].std(0) + 1e-6
                stats[e] = (fm, fs, ym, ys)
        else:                                           # one global normalisation over the naive concatenation
            allF = np.vstack([p[0][p[3]["tr"]] for p in packs.values()])
            allY = np.vstack([p[1][p[3]["tr"]] for p in packs.values()])
            fm, fs, ym, ys = allF.mean(0), allF.std(0) + 1e-6, allY.mean(0), allY.std(0) + 1e-6
            fm[-2:], fs[-2:] = 0, 1
            stats = {e: (fm, fs, ym, ys) for e in EMBS}
        cat = lambda k, part: np.vstack([((packs[e][0] - stats[e][0]) / stats[e][1])[packs[e][3][part]] if k == "F" else
                                         ((packs[e][1] - stats[e][2]) / stats[e][3])[packs[e][3][part]] if k == "Y" else
                                         packs[e][2][packs[e][3][part]] for e in EMBS])
        model = fit_mlp(cat("F", "tr"), cat("Y", "tr"), cat("W", "tr"), cat("F", "va"), cat("Y", "va"), cat("W", "va"),
                        seed=seed)
        out = {}
        for e in EMBS:
            Fp, _, _, idx, scale = packs[e]
            x = parts[e][3]
            fm, fs, ym, ys = stats[e]
            y = (predict(model, (Fp[idx["te"]] - fm) / fs) * ys + ym)[:, :x["dim"]] / scale   # back to canonical units
            out[e] = metrics(x["state"][idx["te"]] + y, x["action"][idx["te"]], x["n_j"])
        return out

    for name, h in (("mlp_shared", True), ("mlp_shared_no_harmonisation", False)):
        for e, m in shared(h).items():
            res[e][name] = m
    return res


def aggregate(runs: list[dict]) -> dict:
    out = {}
    for e in EMBS:
        out[e] = {}
        for model in runs[0][e]:
            if model == "train_episodes":
                out[e][model] = runs[0][e][model]
                continue
            out[e][model] = {k: [float(np.mean([r[e][model][k] for r in runs])), float(np.std([r[e][model][k] for r in runs]))]
                             for k in runs[0][e][model]}
    return out


def main(root: Path, seeds=(0, 1, 2)):
    man = json.loads((root / "data/datasets/public_real.manifest.json").read_text())
    data = load(root / "data/datasets/public_real.npz", man)
    full = aggregate([run(data, s) for s in seeds])
    low = {}
    for n in (3, 8, 15, 35):          # few SO-100 episodes: does sharing with ALOHA help?
        low[n] = aggregate([run(data, s, so100_train_eps=n) for s in seeds])["so100"]
    out = {"dataset_version": man["version"], "seeds": list(seeds), "split": "per robot: 10 test / 5 val / rest train episodes",
           "full_data": full, "so100_low_data": {n: {k: low[n][k] for k in ("hold", "const_vel", "mlp_per_robot", "mlp_shared")}
                                                 for n in low}}
    res = root / "results_public"
    res.mkdir(exist_ok=True)
    (res / "public_train_report.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import sys
    r = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
    for e in EMBS:
        print(f"\n{e} (test episodes, mean over seeds)")
        for k, v in r["full_data"][e].items():
            if k != "train_episodes":
                print(f"  {k:30s} joint RMSE {v['joint_rmse_deg'][0]:6.3f} ± {v['joint_rmse_deg'][1]:.3f} deg | "
                      f"gripper RMSE {v['gripper_rmse'][0]:.4f}")
    print("\nSO-100 low-data (joint RMSE deg):")
    for n, v in r["so100_low_data"].items():
        print(f"  {n:>2} train eps: " + " | ".join(f"{k} {v[k]['joint_rmse_deg'][0]:.3f}" for k in v))
