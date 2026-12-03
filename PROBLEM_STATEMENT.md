# Problem Statement

## One line
**Can a small number of real-robot trials, combined with a hardware-calibrated simulator, predict a
manipulation policy's large-scale real-world performance — and how do we build the data, simulation
and evaluation pipeline we can trust to do it?**

## Why this matters
Evaluating policies on physical hardware is slow and expensive: one trial takes ~30 s plus a human
reset, so 1,000 trials per checkpoint is not practical. Teams therefore evaluate in simulation, but
uncalibrated simulation is biased (wrong friction, masses, motor gains and latency), and multi-source
datasets silently disagree on units, frames, joint order and sampling rates. The result: checkpoint
rankings and success rates that do not transfer to the real robot.

## Setup
| Component | What it is |
|---|---|
| Robot | 3-DOF arm in the vertical plane (shoulder, elbow, wrist) with position-controlled servos (PD + torque limit), Coulomb + viscous friction, rotor armature, actuator latency, encoder noise |
| Task | Precision placement: reach a goal pose (x, y, wrist angle) and hold it. Success = position error < 5 mm and angle error < 0.03 rad for the final 0.3 s of a 2.5 s episode |
| "Nominal sim" | The robot model as specified on the datasheet / CAD |
| "Real" (hardware twin) | The same robot with **hidden** true parameters: payload and cable mass, higher friction, weaker motors, 20 ms latency, sensor noise. Stands in for the physical arm; it is treated as a black box (only commands in, noisy encoders out) |
| "Calibrated sim" | Nominal sim with parameters identified from real excitation data |

> Honesty note: the hardware twin is simulated because no physical arm was available on day 1.
> Every module treats it as a black box, so swapping in a real SO-101 arm means replacing one class.

## Objectives and success criteria
1. **Data pipeline.** Ingest demonstrations from 3 sources with different conventions (rad/deg,
   m/mm, s/ms, 50/25 Hz, joint order and sign flips, timestamp jitter, corrupted episodes) into one
   canonical schema using an embodiment registry. *Pass:* 100% of injected corruptions quarantined,
   and harmonized data passes kinematic and velocity consistency checks.
2. **System identification.** Recover friction, mass, armature, motor-gain and latency parameters
   from excitation data. *Pass:* joint-tracking RMSE on **held-out** trajectories (sim vs real)
   reduced by more than 50%.
3. **Policy training.** Train behaviour-cloning policies on nominal-sim and calibrated-sim
   demonstrations, saving several checkpoints.
4. **Evaluation benchmark.** Evaluate every checkpoint in nominal sim, calibrated sim and real with
   fixed seeds and Wilson 95% confidence intervals. *Pass:* calibrated sim predicts real success with
   lower error than nominal sim.
5. **Small-to-large extrapolation.** Use a small real-trial budget (N = 20) plus calibrated sim to
   predict large-N (N = 2,000) real success. *Pass:* the 95% intervals reach their stated coverage,
   and the prediction error is reported.

## Out of scope (day 1)
MuJoCo / Isaac Sim backends (blocked on this machine; the physics backend is behind an interface),
vision, contact-rich grasping, bimanual workspace study. These are next steps.
