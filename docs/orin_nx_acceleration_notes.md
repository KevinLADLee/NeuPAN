# NeuPAN Orin NX Acceleration Notes

Date: 2026-05-13

## Core Diagnosis

The Orin NX speed issue is structural. The online bottleneck is `NRMP.forward()` calling `CvxpyLayer` for every PAN iteration. Worker/thread tuning, point downsampling, and solver swaps inside cvxpylayers are only constant-factor mitigations.

Keep two execution paths:

```text
training / research:
    cvxpylayers NRMP
    differentiable
    supports LON / parameter learning

deployment:
    FastNRMP
    non-differentiable
    fixed-structure sparse QP
    warm-started OSQP / C++ QP / codegen solver
```

## NRMP Deployment QP

NRMP is a model-dependent MPC tracking problem with DUNE-derived obstacle regularization.

Current online variables:

```text
s: state trajectory
u: control trajectory
d: distance variables
```

Current obstacle term:

```text
0.5 * ro_obs * ||neg(gamma_c * s_xy - zeta_a - d)||^2
```

Deployment QP rewrite:

```text
r >= 0
r >= d + zeta_a - gamma_c * s_xy
cost += 0.5 * ro_obs * ||r||^2
x = [s, u, d, r]
```

For fixed horizon, robot model, and `nrmp_max_num`, the sparsity pattern is fixed. Each frame updates only numeric parameters:

```text
A_t, B_t, C_t
reference state and speed
DUNE coefficients gamma_c, zeta_a
state/control/distance bounds
```

Recommended implementation phases:

1. Python `FastNRMP` with OSQP to prove equivalence. Initial prototype exists behind `adjust.solver: OSQP_FAST`.
2. Golden tests against current `NRMP` using identical inputs.
3. Benchmark on x86 and Orin NX.
4. If Python overhead remains high, move the same QP to OSQP codegen or C++.

## SplineTrajectory / MINCO Role

SplineTrajectory / MINCO should not replace NRMP first. It is best used as a low-frequency reference generator or warm start provider.

Recommended architecture:

```text
global waypoints / A* path
    -> SplineTrajectory or MINCO smoothing and time allocation
    -> sample to NeuPAN path format [x, y, theta, gear]
    -> NeuPAN / FastNRMP handles local model-aware tracking and point-cloud avoidance
```

Why not replace NRMP directly:

- NRMP outputs robot control commands, not just geometry.
- NRMP encodes the robot motion model and input bounds.
- Spline trajectories need an additional tracking controller.
- Spline obstacle costs would need new dense collision validation and dynamic-obstacle handling.

Minimum useful prototype:

1. Generate a 2D cubic or quintic spline from NeuPAN waypoints.
2. Segment durations from distance and `ref_speed`.
3. Sample at spacing no larger than `ref_speed * step_time`.
4. Convert to `[x, y, theta, gear]`.
5. Inject with `neupan.set_initial_path(path)`.
6. Check whether smoother references allow `iter_num=1` or reduce action jitter.

Expected value: better reference quality and warm starts. It is not the root fix for Orin NX latency unless paired with FastNRMP.

## Unitree GO2 Model Recommendation

Do not model full quadruped dynamics inside NRMP. GO2 exposes a high-level body-frame velocity interface:

```text
Move(vx, vy, vyaw)
vx   in [-0.6, 0.6] m/s
vy   in [-0.4, 0.4] m/s
vyaw in [-0.8, 0.8] rad/s
```

The right abstraction for NeuPAN is a planar command-response model:

```text
velocity command
    -> first-order response / delay / limits
    -> SE(2) pose prediction
```

Short-term deployment:

```text
use diff surrogate
Move(v_cmd, 0, w_cmd)
set conservative max_speed, max_acce, d_min, and ref_speed
```

Long-term model:

```text
state = [x, y, theta, vx, vy, wz]
cmd   = [vx_cmd, vy_cmd, wz_cmd]

v_next = alpha * v + (1 - alpha) * cmd
pose_next = pose + SE(2) integration of v_next
```

Because current perception is forward 120 degrees, do not freely optimize side/back motion at first:

```text
vx_cmd >= 0
vy_cmd = 0
or |vy_cmd| <= side_ratio * max(vx_cmd, eps)
```

## C++ Direction

C++ migration should focus on the deployment path, not the training path.

Good C++ candidates:

- FastNRMP fixed sparse QP assembly and solve.
- Robot linearization for deployment models.
- DUNE-to-NRMP coefficient packing: `gamma_c = lam.T`, `zeta_a = lam.T @ point + mu.T @ h`.
- GO2 command-response model.
- PAN point-flow expansion and frame transforms, after NRMP is solved.
- Optional DUNE inference, only after NRMP is no longer dominant.

Keep in Python/Torch initially:

- Training and LON workflows.
- DUNE training.
- Existing cvxpylayers implementation for correctness reference.
- InitialPath/YAML/configuration code.
- DUNE online inference for the first prototype.

Target interface:

```text
Python PAN / DUNE
    -> pass numeric arrays: nom_s, nom_u, ref_s, ref_us, gamma_c, zeta_a
    -> C++ FastNRMP solve
    -> return opt_s, opt_u, d
```

Concrete first C++ prototype:

```text
scope:
    diff model only
    fixed T = 10
    fixed nrmp_max_num = M
    obstacle and no-obstacle cases
    OSQP C/C++ API with warm start

inputs:
    nom_s      [3, T+1]
    nom_u      [2, T]
    ref_s      [3, T+1]
    ref_us     [T]
    gamma_c    [T, M, 2]
    zeta_a     [T, M]
    weights and bounds

outputs:
    opt_s      [3, T+1]
    opt_u      [2, T]
    d          [T]
    status, iteration count, objective
```

Validation:

1. Capture golden `NRMP.forward()` inputs from the current Python implementation.
2. Compare C++ FastNRMP against cvxpylayers on:
   - first command `opt_u[:, 0]`
   - full `opt_s`, `opt_u`, and `d`
   - objective value
   - dynamics residual
   - bound and slack violations
3. Cover no-obstacle, sparse-obstacle, saturated-control, and dynamic-obstacle cases.
4. Benchmark p50/p90/max latency with `scripts/benchmark_neupan.py`.

If moving more into C++ later, the natural boundary is:

```text
point cloud + current state + reference
    -> C++ local planner
    -> first command
```

but that should wait until the QP replacement has been validated.

## References

- NeuPAN: https://arxiv.org/abs/2403.06828
- SplineTrajectory: https://github.com/Bziyue/SplineTrajectory
- MINCO + MPC mobile robot example: https://www.mdpi.com/2076-3417/13/17/9789
- Unitree Go2 high-level API summary: https://deepwiki.com/unitreerobotics/unitree_sdk2_python/6.2-go2-robot
- Unitree ROS `cmd_vel` interface: https://docs.ros.org/en/iron/p/unitree_ros/
- Legged MPC model abstraction survey: https://www.tandfonline.com/doi/full/10.1080/01691864.2023.2168134
- OSQP: https://osqp.org/docs/
- OSQP code generation: https://osqp.org/docs/codegen/index.html
- acados: https://docs.acados.org/
- CVXPYLayers: https://cvxpylayers.org/
