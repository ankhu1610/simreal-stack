# simreal-stack: a trustworthy data → sim → eval pipeline for robot manipulation policies

**Question:** can a few real-robot trials plus a hardware-calibrated simulator predict a policy's
large-scale real-world success? And what data, simulation and evaluation infrastructure do you need
before you can trust that number? Full problem statement: [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md).

> **Read this first: what "real" means here.** No physical arm was available on day 1, so "real" is a
> *hardware twin*: the same arm with **hidden** parameters (cable/payload mass, worn-gearbox friction,
> heavier rotors, 15% weaker motors, 20 ms bus latency, 0.002 rad encoder noise). Every module treats it
> as a black box (commands in, noisy encoders out). Swapping in a real SO-101 arm means replacing one
> class (`RealArm`). See [Limitations](#limitations) for what this does and does not prove.

## Headline results

| Module | Result |
|---|---|
| **Data pipeline** | 450 episodes from 3 sources with different conventions → 445 accepted. **4/4 injected corruptions quarantined**, 1 false positive (0.2%). The released snapshot passes independent hash + invariant checks |
| **System identification** | Latency recovered **exactly** (20 ms). All 10 effective parameters within **2%**. Held-out joint-tracking RMSE **4.90° → 0.115° (−97.7%)**, at the 0.114° sensor-noise floor |
| **Sim-to-real gap** (18 BC checkpoints) | Nominal sim: **19.4 pt** mean abs. error vs real, Spearman 0.59. Calibrated sim: **0.5 pt** error, Spearman **0.997** |
| **Checkpoint selection** | Nominal sim picks a checkpoint that reaches **87.8%** real. Calibrated sim picks one that reaches **99.9%** real |
| **Training on calibrated sim** | Best real success **91.4% → 100%** (N=2000) |
| **MuJoCo parity** | Same arm generated as MJCF from the same parameters. Mass matrix equal to **machine precision** (2e-16) and bias forces within 5e-10 Nm. Trajectories agree to **0.008°** RMSE (0.033° with Coulomb friction). Task outcome agrees on **99.5%** of episodes |
| **Stress test (MuJoCo-real, unmodelled dynamics)** | Calibration still cuts tracking error **81%** and ranks checkpoints far better (Spearman 0.83 vs 0.38), but absolute success is over-predicted by 31 pt. Honest limits are [below](#stress-test-mujoco-as-real-with-dynamics-the-model-cannot-represent) |
| **Small → large prediction** | With **20 real trials** per checkpoint, calibrated sim + real gives **1.8 pt** error vs the N=2000 truth. Real trials alone need **~74 trials** to match that. Wilson 95% CIs reach **96–97%** empirical coverage |

![checkpoint curves](results/figs/checkpoint_curves.png)

*Left: a policy trained on nominal-sim data looks perfect in nominal sim (red) but reaches only ~90%
on real (black). Calibrated sim (blue) tracks real almost exactly at every checkpoint. Right: training on
calibrated-sim data closes the gap, and the nominal sim now **under**-predicts real by up to 33 pt
(epoch 12).*

<p float="left">
<img src="results/figs/sim_vs_real.png" width="38%"/>
<img src="results/figs/real_trial_budget.png" width="46%"/>
</p>

![sysid](results/figs/sysid_heldout.png)

## Stress test: MuJoCo as "real", with dynamics the model cannot represent

The twin above shares the custom engine's equations, so calibration can be near perfect. To test the
pipeline under **model-class mismatch** (the real sim-to-real situation), "real" becomes a MuJoCo arm
([simstack/mj_real.py](simstack/mj_real.py)) with effects the custom engine has no terms for:

| Unmodelled effect | Value |
|---|---|
| Flexible gearboxes (motor rotor → torsional spring → link), servo on output encoder | k = 450 / 300 / 80 Nm/rad |
| Cable bundle spring on the shoulder | 1.2 Nm/rad |
| Off-centre gripper payload at the tip | 150 g, offset (20, −25) mm |
| Hard-constraint Coulomb friction, implicit-fast integrator | MuJoCo `frictionloss` |

The pipeline runs unchanged (`SIMSTACK_REAL=mujoco .venv\Scripts\python run_all.py sysid data_cal train eval analyze`).
Results are in [results_mujoco_real/](results_mujoco_real/).

| Metric | Twin (same model class) | MuJoCo-real (mismatch) |
|---|---|---|
| Held-out tracking RMSE, nominal → calibrated | 4.90° → 0.115° (−98%) | 5.87° → 1.14° (**−81%**) |
| Latency recovered | 10 / 10 steps | 10 / 10 steps |
| Fitted parameters | within 2% of truth | **physically distorted** (wrist mass ×3.0, damping ×2.5–6.2) |
| Sim vs real error over checkpoints: nominal / calibrated | 19.4 / 0.5 pt | 44.5 / **31.8 pt** |
| Checkpoint rank correlation: nominal / calibrated | 0.59 / 0.997 | 0.38 / **0.83** |
| Calibrated sim picks the best real checkpoint | yes | **yes** (ep008: 14.6% real) |
| Best real success | 100% | **27.7%** (calibrated expert) |

![MuJoCo-real sysid](results_mujoco_real/figs/sysid_heldout.png)

**What this shows:**
1. **Calibration still helps, but cannot close an unmodelled gap.** Tracking error drops 81%, yet the real
   wrist shows a gear-flex oscillation (black trace) that no parameter of the custom engine can produce.
2. **Distorted parameters are a diagnostic.** When a fit needs a ×3 wrist mass and ×6 damping to match, the
   model class is wrong. Here they absorb the payload and the gear dynamics.
3. **The calibrated sim is still the better ranking tool** (Spearman 0.83 vs 0.38, and it picks the best real
   checkpoint), even though its absolute success rates are 31 pt too optimistic.
4. **A single global bias correction fails.** The sim's bias varies by checkpoint, so "calibrated sim + 20 real
   trials" (27 pt error) is far worse than **20 real trials alone (2.6 pt)**. With a mismatched model, small
   real tests are the trustworthy number, and the sim is best used for ranking.
5. **The 5 mm task needs disturbance rejection.** The payload and cable add static torques. P-only feedback
   leaves 2.5–7 mm errors, which an integral term or a richer model would remove.

**Next fix (not yet done):** extend the identified model with the terms the residuals point to (tip payload
mass + offset, a linear shoulder spring, a gear-flex mode), and add integral action to the policy.

## Pipeline

```
 3 labs, 3 conventions          embodiment registry            validated, versioned dataset
 (rad/deg, m/mm, s/ms,   ──►   (units, joint order, sign,  ──►  + manifest (sha256, quarantine,
  25/50 Hz, reversed            zero offset, base frame)          fixes, quality metrics)
  joints, riser frame)                                            + independent snapshot check
                                                                          │
 real arm ── multisine excitation ──► SysID (latency profile          ▼
 (black box)                           + batched least squares) ──► calibrated sim ──► BC policy (MLP, GPU)
      │                                                                                │ 9 checkpoints
      └──────────────── paired evaluation: same seeds/goals in nominal sim / calibrated sim / real ◄──┘
                         Wilson CIs, rank correlation, small-N → large-N prediction study
```

### 0. MuJoCo backend + asset parity ([simstack/mj_backend.py](simstack/mj_backend.py), [parity.py](parity.py))
- `build_mjcf(params)` generates the MuJoCo model from the same `ArmParams` the custom engine uses, so the
  parameters live in one place. Generated models: [assets/arm3_nominal.xml](assets/arm3_nominal.xml) and `arm3_real_twin.xml`.
- `MjArmSim` has the same interface as `ArmSim` (latency, motor gain, encoder noise), so task, sysID and eval
  code runs on either backend.
- The parity check works at three levels, each isolating one source of difference:

| Level | Result | What the remaining gap is |
|---|---|---|
| Dynamics terms, 300 random states | M(q) error 2e-16. Bias force error 5e-10 Nm (scale 7.8 Nm) | Finite-difference Coriolis in the custom engine |
| Trajectories, no Coulomb friction | 0.008° RMSE, 0.09° max | MuJoCo integrates joint damping implicitly |
| + Coulomb friction | 0.033° RMSE | `tanh` friction model vs MuJoCo's `frictionloss` constraint |
| Twin params (3× friction, 20 ms latency) | 0.106° RMSE | Friction difference amplified by higher friction |
| Task success, 200 episodes on the twin | 98.5% vs 99.0%, 99.5% episode agreement | |

![parity](results/figs/parity_mujoco.png)

### 1. Data harmonization ([simstack/data](simstack/data), [registry/embodiments.yaml](registry/embodiments.yaml))
- **Canonical schema:** 50 Hz, rad, m, s, joints (shoulder, elbow, wrist), robot base frame.
- **Three sources:** `lab_a` (canonical npz), `lab_b` (CSV, deg/mm/ms, 25 Hz), and `lab_c` (reversed joint order, flipped
  elbow sign, shoulder zero at vertical, goals in a world frame on a 10 cm riser, timestamp jitter,
  duplicated samples).
- **Validators:** finite values, length ≥ 2 s, monotonic time, declared rate, joint limits,
  **velocity consistency** (least-squares slope of finite-diff vs logged velocity; flags ×57 deg/rad errors),
  and **FK-vs-goal kinematic consistency** (flags order/sign/offset/frame errors).
- **Defence in depth, shown in the data:** the unit-mixed episode slipped past the velocity check
  (positions in rad-as-deg look like near-zero travel) and was caught by the kinematic check.
  `tests/test_stack.py` also proves that a registry with lab_c's sign flip missing rejects the whole source.
- **Release:** content hash = dataset version (`3e1ec2bcf161`), sha256 for every source file, and a quarantine list with
  reasons. `validate_snapshot()` re-checks hashes and invariants before release, and a tampered file fails.

### 2. System identification ([simstack/sysid.py](simstack/sysid.py))
- 24 s of multisine joint commands (0.3–3.1 Hz), with encoders logged at 500 Hz.
- **Identifiability finding:** with position-controlled servos, the motor gain is not identifiable separately from
  mass, friction and armature (τ = gain·PD, so only ratios appear in the data). Gain is fixed to 1 and
  *effective* parameters are identified. Fitting the gain freely gave plausible-looking but wrong values.
- **Latency/inertia trade-off:** fixing latency first and then fitting gave latency 16 (true 10) and 0.70°
  held-out error. A **profile-likelihood scan** (refit the continuous params at every latency) recovers
  10 exactly. The fit residual equals the sensor noise (0.00199 vs 0.002 rad), which is a self-consistency check.
- All finite-difference Jacobian columns are simulated in **one batched rollout**.

### 3. Policy training ([simstack/policy.py](simstack/policy.py))
- 3×256 MLP that predicts the joint-target offset. DART-style data: the executed actions are noisy, the labels are
  clean expert actions. ~55k samples, 60 epochs, about 10 s on an RTX 5070 Ti. 10% of *episodes* held out for validation.

### 4. Evaluation ([run_all.py](run_all.py) `eval`, [analysis.py](analysis.py))
- Paired design: every agent sees identical goals/starts in all three environments.
  N = 500 per sim env and N = 2000 on "real" (the large-scale ground truth).
- Small-N study: draw 300 random subsets of N real trials from the 2000. Compare real-only estimates
  with calibrated or nominal sim plus a logit-space bias correction pooled across checkpoints.

## Task
Precision placement with a 3-DOF arm in the vertical plane: reach a goal pose and hold it with
**< 5 mm / < 0.03 rad** error for the final 0.3 s of a 2.5 s episode (roughly the tolerance for placing a
chess piece). A 1.5 cm tolerance was tried first. It hid the sim-to-real gap completely (every agent
scored 100%), so the tolerance was tightened.

## Limitations
- **On the twin, the calibrated sim matches "real" almost perfectly because both share one model class.**
  The MuJoCo stress test above shows what happens when they don't. A
  physical arm adds unmodelled effects (gear backlash, cable forces, contact, temperature drift), so the
  calibrated-sim error would not reach 0.5 pt. This is also why the combined "sim + 20 real" estimator
  (1.8 pt) is worse here than calibrated sim alone (0.5 pt): when the sim is unbiased, the bias
  correction only adds sampling noise. On real hardware the bias term is what protects you.
- **The main experiments ran on the custom NumPy engine** (batched, so 2000 episodes run at once). It was then
  verified against MuJoCo (table above). The friction model is the one known difference.
- No vision, no contact-rich grasping, single arm.

## Next steps
1. Isaac Sim, using the same asset-parity check as MuJoCo. Rerun the eval matrix on the MuJoCo backend.
2. A physical SO-101 arm: replace `RealArm`, rerun `sysid` and `eval` unchanged.
3. Add unmodelled effects to the twin (backlash, cable spring) to stress the sim + small-real estimator.
4. Run the harmonizer on public LeRobot / Open X-Embodiment datasets.
5. Bimanual mounting study: sweep base distance and angle, plot the dual-reachable workspace.

## Reproduce
```powershell
pip install -r requirements.txt
python run_all.py            # data → sysid → data_cal → train → eval → analyze (~30 min; sysid & eval dominate)
python -m pytest -q tests

# MuJoCo parity (Python 3.12 venv)
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install mujoco==3.17.0 numpy scipy pyyaml matplotlib pytest
.venv\Scripts\python parity.py
```
> **Windows note:** with Smart App Control on, MuJoCo's DLLs were blocked on Python 3.14 and for MuJoCo
> 4.1.0 / 3.8.0 on Python 3.12. MuJoCo **3.17.0** (and 3.3.7) on Python 3.12 is allowed, so the version is pinned.
Outputs: `results/*.json` (all numbers above), `results/figs/*.png`, `data/datasets/*.manifest.json`.
