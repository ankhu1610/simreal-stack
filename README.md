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
| **Stress test (MuJoCo-real, unmodelled dynamics)** | Extending the model (payload, cable, gear flex) cuts held-out error to **0.123°** and sim-vs-real prediction error to **0.9 pt**, and recovers the hidden cable/gear parameters within ~8%. Integral action lifts a nominal-model policy from **40% → 100%**. Details [below](#stress-test-mujoco-as-real-with-dynamics-the-rigid-model-cannot-represent) |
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

## Stress test: MuJoCo as "real", with dynamics the rigid model cannot represent

The twin above shares the custom engine's equations, so calibration can be near perfect. To test the
pipeline under **model-class mismatch**, "real" becomes a MuJoCo arm ([simstack/mj_real.py](simstack/mj_real.py))
with effects the original rigid model has no terms for:

| Unmodelled effect | Value |
|---|---|
| Flexible gearboxes (motor rotor → torsional spring → link), servo on the output encoder | k = 450 / 300 / 80 Nm/rad |
| Cable bundle spring on the shoulder | 1.2 Nm/rad, relaxed at 1.0 rad |
| Off-centre gripper payload at the tip | 150 g, offset (20, −25) mm |
| Hard-constraint Coulomb friction, implicit-fast integrator | MuJoCo `frictionloss` |

### v1: a robot nobody would ship (kept as a diagnostic lesson)
The first version used light gearbox damping. Every metric looked bad (best real success 28%, calibrated sim
31 pt too optimistic; see [results_mujoco_v1/](results_mujoco_v1/)). Debugging showed why: a **hold-still test**
found the wrist wobbling 1.8° peak-to-peak with a constant command. Reading the encoder on the far side of a
springy, barely damped gear makes a **non-collocated servo limit cycle**. No model was going to fix a robot
that oscillates on its own. A real team would retune it, so **v2 uses realistic gear damping** (4.0 / 2.5 / 0.5
Nm·s/rad, wobble < 0.003°) with the same stiffness, payload and cable. Lesson: check that the hardware is
healthy before blaming the sim.

### v2: rigid model vs extended model, with and without integral action
Two fixes, run through the unchanged pipeline (`SIMSTACK_REAL=mujoco SIMSTACK_MODEL=rigid|ext`):
1. **Model expansion** ([simstack/arm.py](simstack/arm.py), [simstack/sysid.py](simstack/sysid.py)): the custom engine
   gains a tip payload (mass + offset), a shoulder cable spring and a two-mass gearbox model. System ID grows from
   10 to 21 parameters, warm-started from the rigid fit. The priors deliberately differ from the truth (stiff gears, 50 g payload, no cable).
2. **Integral action** ([simstack/task.py](simstack/task.py) `IntegralAction`): a wrapper for *any* policy that integrates
   the joint error near the goal (gated, clipped) to reject static loads the model does not know.

| Metric (MuJoCo-real v2) | Rigid model | **Extended model** |
|---|---|---|
| Held-out tracking RMSE (nominal: 5.53°) | 0.395° | **0.123°** (noise floor 0.114°) |
| Calibrated sim vs real, mean abs. error over checkpoints | 3.1 pt (optimistic by 3.1) | **0.9 pt** (bias −0.8) |
| Checkpoint rank correlation (nominal sim: −0.13) | 1.000 | 0.998 |
| Picks the best real checkpoint | yes (100% real) | yes (100% real) |
| Calibrated expert / best BC, real success | 100% / 100% | 100% / 100% |
| Noise estimate from residual differences | 0.0020 rad | 0.0020 rad (true 0.002) |

**The extended fit recovers the hidden physics** (effective values = true / motor gain 0.85, because gain is not identifiable):

| Parameter | Identified | True (effective) |
|---|---|---|
| Cable spring k / rest angle | 1.40 Nm/rad / 1.007 rad | 1.41 / 1.000 |
| Gear stiffness sh / el / wr | 500 / 326 / 90 Nm/rad | 529 / 353 / 94 |
| Gear damping sh / el / wr | 5.5 / 3.3 / 0.60 | 4.7 / 2.9 / 0.59 |
| Payload mass / offset | 151 g / (26, −29) mm | 176 g / (20, −25) mm |

The payload trades off against the wrist link's mass (both sit on the last link), so they are identified less
precisely than the rest.

**Integral action** (real success, N = 2000):

| Agent | Without | With integral |
|---|---|---|
| Expert using the *nominal* model | 70.9% | **100%** |
| BC trained on nominal-sim demos, epoch 20 | 40.3% | **100%** |
| BC trained on nominal-sim demos, epoch 8 | 7.0% | **89.3%** |
| BC trained on calibrated demos, epoch 12 | 100% | 100% |
| BC trained on calibrated demos, epoch 3 (undertrained) | 25.4% | **0.0%** ⚠ |

![v2 extended checkpoint curves](results_mujoco_v2_ext/figs/checkpoint_curves.png)

**What this shows:**
1. **Calibration or integral action each fix this task on a healthy robot.** Calibration fixes the model;
   integral action makes the controller robust to the model being wrong. Together they are belt and braces.
2. **A richer model buys prediction accuracy, not task success here.** With the extended model the sim
   predicts real success to 0.9 pt instead of 3.1 pt, which is what an evaluation team cares about. The policies were
   already at 100% with the rigid model.
3. **Residuals guide model expansion.** The terms added were exactly the ones the rigid fit's distortions pointed to
   (an inflated wrist mass suggested a payload; inflated damping suggested gear dynamics), and the expanded
   fit recovers them physically.
4. **Integral action is not free.** It turns a weak, undertrained policy (epoch 3) from 25% into 0%, because
   integrating toward the goal from a bad state pushes it the wrong way. Gate it on policy quality.
5. **Trajectory RMSE has a floor for flexible joints.** With the true structure, the custom engine and MuJoCo
   still differ by ~1° on v1's wrist. Each engine also disagrees with *itself* by a similar amount when only
   the time step changes: stick-slip plus resonance amplifies tiny numerical differences. Task-level metrics
   are more trustworthy than raw trajectory error.

## Real public data: harmonisation + offline training on two real robots
The simulated labs above have known, injected defects. To check that the pipeline survives real data, it was run on
two public LeRobot datasets recorded on **real hardware** with different embodiments, units and rates:

| | SO-100 (`lerobot/svla_so100_pickplace`) | ALOHA (`lerobot/aloha_static_coffee`) |
|---|---|---|
| Arms / joints / grippers | 1 / 5 / 1 | 2 / 12 / 2 |
| Raw units | joints in **degrees**, gripper 0-35 | joints in rad, gripper ~0-1 |
| Rate | 30 Hz | 50 Hz |
| Episodes accepted | 50 / 50 | 50 / 50 |
| Leader-to-follower lag (measured) | **3 frames = 100 ms** | **4 frames = 80 ms** |
| Tracking error at that lag | 0.57 deg | 0.45 deg |
| Idle frames (head + tail, median) | **20.8 %** of each episode | 0.2 % |
| Gripper frames outside [0, 1] | 8 (4 episodes) | **2729** (5 episodes): calibration offset |
| Timestamps | idealised (`frame / fps`), not measured | idealised |

[registry/public_embodiments.yaml](registry/public_embodiments.yaml) maps both into one schema (joints rad, grippers
[0, 1]) and marks each value as *spec* or *data-derived*. [simstack/data/public.py](simstack/data/public.py) runs the
checks and writes a content-hashed snapshot (`public_real` version `cadb9935032d`) with source-file hashes.
Real data has no ground-truth defect list, so checks report **findings** and quarantine only unusable episodes.

**Offline BC** ([simstack/public_train.py](simstack/public_train.py)): predict the operator command from the robot
state (current state, velocity, time). Each robot has 10 test, 5 validation and 35 train episodes (split by episode),
3 seeds. Joint RMSE vs the recorded command on held-out episodes:

| Model | SO-100 joint RMSE | ALOHA joint RMSE | SO-100 gripper | ALOHA gripper |
|---|---|---|---|---|
| hold (`action = state`) | 2.46 deg | 1.24 deg | 0.107 | 0.059 |
| constant velocity x measured lag | 1.13 deg | 0.70 deg | 0.098 | 0.059 |
| ridge regression | 0.83 deg | 0.34 deg | 0.054 | 0.020 |
| **MLP per robot** | **0.68 deg** (-72 % vs hold) | **0.29 deg** (-77 %) | **0.027** | 0.015 |
| MLP shared, harmonised (padded to 14 dims + mask + embodiment id) | 0.73 deg | 0.29 deg | 0.040 | 0.015 |
| MLP shared, **no harmonisation** (SO-100 left in degrees, one global normaliser) | 0.68 deg | **2.38 deg** (8x worse) | 0.027 | 0.013 |

What this shows, and what it doesn't:
- **The measured lag is useful on its own.** Extrapolating velocity over the 3-4 frame lag found by the validator
  halves the error of "hold". The learned models then remove most of what's left.
- **Skipping harmonisation silently breaks the other robot.** Naive concatenation looks fine on SO-100, whose degree
  values dominate the normaliser, while ALOHA's joint error gets 8x worse. Nothing crashes or warns.
- **Sharing data across embodiments did not help here**, not even with only 3 SO-100 training episodes
  (per-robot 0.98 deg vs shared 1.01 deg). Two very different robots doing different tasks don't share enough
  structure for a small MLP. I report this as a negative result rather than tuning until it flips.
- **This is offline evaluation only.** Without the robots or scenes there is no closed-loop task success, and
  predicting a teleoperator's next command from proprioception alone is easier than the real task (no vision).
  The sim stack above is where closed-loop, sim-vs-real evaluation is done.

Numbers: `results_public/public_train_report.json`. Reproduce: `python run_public.py` (downloads ~2 files per
dataset, then harmonises and trains, ~3 min on GPU).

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
- No vision, no contact-rich grasping, single arm in sim. Public real data is evaluated offline only.

## Next steps
1. Isaac Sim, using the same asset-parity check as MuJoCo. Rerun the eval matrix on the MuJoCo backend.
2. A physical SO-101 arm: replace `RealArm`, rerun `sysid` and `eval` unchanged.
3. Gear backlash and contact in the MuJoCo-real arm. Gate integral action on policy confidence.
4. Extend the public-data run to Open X-Embodiment and add images (offline BC with vision).
5. Bimanual mounting study: sweep base distance and angle, plot the dual-reachable workspace.

## Reproduce
```powershell
pip install -r requirements.txt
python run_all.py            # data → sysid → data_cal → train → eval → analyze (~30 min; sysid & eval dominate)
python run_public.py        # real public data: fetch -> harmonise -> train
python -m pytest -q tests

# MuJoCo parity (Python 3.12 venv)
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install mujoco==3.17.0 numpy scipy pyyaml matplotlib pytest
.venv\Scripts\python parity.py
```
> **Windows note:** with Smart App Control on, MuJoCo's DLLs were blocked on Python 3.14 and for MuJoCo
> 4.1.0 / 3.8.0 on Python 3.12. MuJoCo **3.17.0** (and 3.3.7) on Python 3.12 is allowed, so the version is pinned.
Outputs: `results/*.json` (all numbers above), `results/figs/*.png`, `data/datasets/*.manifest.json`.
