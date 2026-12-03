"""Behaviour-cloning policy (MLP) trained on harmonized demonstrations, with checkpoint sweep."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .arm import CTRL_DT, fk, wrap
from .task import EP_STEPS

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def features(q, qd, goal, t):
    """Observation features (all numpy, batched)."""
    ee = fk(q)
    err = np.concatenate([goal[:, :2] - ee[:, :2], wrap(goal[:, 2:3] - ee[:, 2:3])], 1)
    return np.concatenate([np.sin(q), np.cos(q), qd, goal[:, :2], np.sin(goal[:, 2:3]), np.cos(goal[:, 2:3]),
                           err * 10.0, (t / (EP_STEPS * CTRL_DT))[:, None]], 1).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, d_in, d_out=3, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d_out))

    def forward(self, x):
        return self.net(x)


def load_dataset(path: Path):
    d = np.load(path)
    q, qd, act, goal, t = d["q"], d["qd"], d["action"], d["goal"], d["t"]
    E, T = q.shape[:2]
    X = features(q.reshape(-1, 3).astype(np.float64), qd.reshape(-1, 3), np.repeat(goal, T, 0),
                 np.tile(t, E).astype(np.float64))
    Y = (act - q).reshape(-1, 3).astype(np.float32)         # predict target offset from current position
    return X, Y, E


class BCPolicy:
    """Callable policy for rollouts: (q, qd, goal, t) -> joint targets."""

    def __init__(self, model, stats):
        self.model, self.stats = model.eval(), stats

    @torch.no_grad()
    def __call__(self, q, qd, goal, t):
        x = (features(q, qd, goal, t) - self.stats["xm"]) / self.stats["xs"]
        y = self.model(torch.from_numpy(x).to(DEV)).cpu().numpy()
        return q + y * self.stats["ys"] + self.stats["ym"]


def train_bc(dataset: Path, out_dir: Path, ckpt_epochs=(1, 2, 3, 5, 8, 12, 20, 35, 60), seed=0,
             batch=2048, lr=1e-3) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    X, Y, E = load_dataset(dataset)
    stats = {"xm": X.mean(0), "xs": X.std(0) + 1e-6, "ym": Y.mean(0), "ys": Y.std(0) + 1e-6}
    Xn = torch.from_numpy((X - stats["xm"]) / stats["xs"]).to(DEV)
    Yn = torch.from_numpy((Y - stats["ym"]) / stats["ys"]).to(DEV)
    # hold out 10% of EPISODES (not samples) for validation loss
    T = len(X) // E
    ep_perm = np.random.permutation(E)
    val_eps = ep_perm[: E // 10]
    is_val = np.zeros(len(X), bool)
    for e in val_eps:
        is_val[e * T:(e + 1) * T] = True
    tr_idx = torch.from_numpy(np.where(~is_val)[0]).to(DEV)
    va_idx = torch.from_numpy(np.where(is_val)[0]).to(DEV)
    model = MLP(X.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(ckpt_epochs))
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for ep in range(1, max(ckpt_epochs) + 1):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=DEV)]
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = ((model(Xn[b]) - Yn[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if ep in ckpt_epochs:
            model.eval()
            with torch.no_grad():
                vl = float(((model(Xn[va_idx]) - Yn[va_idx]) ** 2).mean())
            torch.save({"model": model.state_dict(), "stats": stats, "d_in": X.shape[1], "epoch": ep},
                       out_dir / f"ckpt_ep{ep:03d}.pt")
            log.append({"epoch": ep, "train_loss": loss.item(), "val_loss": vl})
    return {"samples": len(X), "episodes": E, "log": log}


def load_policy(path: Path) -> BCPolicy:
    ck = torch.load(path, map_location=DEV, weights_only=False)
    m = MLP(ck["d_in"]).to(DEV)
    m.load_state_dict(ck["model"])
    return BCPolicy(m, ck["stats"])
