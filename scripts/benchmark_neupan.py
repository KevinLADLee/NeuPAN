#!/usr/bin/env python3
"""
Small synthetic benchmark for NeuPAN planner latency.

This does not require ROS or IR-SIM. It initializes a planner from a YAML file,
feeds deterministic synthetic obstacle points, and reports per-frame timing plus
the main internal components. Use the same command on x86 and Orin NX to compare
trends; do not treat x86/QEMU numbers as an exact Orin prediction.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import yaml

from neupan import neupan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="example/non_obs/diff/planner.yaml",
        help="Planner YAML path.",
    )
    parser.add_argument("--steps", type=int, default=100, help="Measured planner calls.")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup calls before timing.")
    parser.add_argument("--points", type=int, default=360, help="Synthetic obstacle point count.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for synthetic points.")
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="torch.set_num_threads value. Try 1, 2, 4 on Orin NX.",
    )
    parser.add_argument(
        "--state",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "THETA"),
        help="Initial robot state. Defaults to first YAML waypoint when available.",
    )
    parser.add_argument(
        "--jitter",
        type=float,
        default=0.02,
        help="Per-frame obstacle point Gaussian jitter in meters.",
    )
    parser.add_argument("--iter-num", type=int, default=None, help="Override pan.iter_num.")
    parser.add_argument("--dune-max-num", type=int, default=None, help="Override pan.dune_max_num.")
    parser.add_argument("--nrmp-max-num", type=int, default=None, help="Override pan.nrmp_max_num.")
    parser.add_argument("--solver", default=None, help="Override adjust.solver, for example ECOS or CLARABEL.")
    parser.add_argument("--fast-eps-abs", type=float, default=None, help="Override adjust.fast_eps_abs.")
    parser.add_argument("--fast-eps-rel", type=float, default=None, help="Override adjust.fast_eps_rel.")
    parser.add_argument("--fast-max-iter", type=int, default=None, help="Override adjust.fast_max_iter.")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def default_state(config: dict) -> np.ndarray:

    waypoints = config.get("ipath", {}).get("waypoints") or []
    if waypoints:
        return np.array(waypoints[0], dtype=np.float32).reshape(3, 1)
    return np.array([0.0, 0.0, 0.0], dtype=np.float32).reshape(3, 1)


def overridden_config_path(config_path: str, args: argparse.Namespace) -> str:
    config = load_config(config_path)
    pan = config.setdefault("pan", {})
    adjust = config.setdefault("adjust", {})

    overrides = {
        "iter_num": args.iter_num,
        "dune_max_num": args.dune_max_num,
        "nrmp_max_num": args.nrmp_max_num,
    }
    for key, value in overrides.items():
        if value is not None:
            pan[key] = value
    if args.solver is not None:
        adjust["solver"] = args.solver
    fast_overrides = {
        "fast_eps_abs": args.fast_eps_abs,
        "fast_eps_rel": args.fast_eps_rel,
        "fast_max_iter": args.fast_max_iter,
    }
    for key, value in fast_overrides.items():
        if value is not None:
            adjust[key] = value

    if (
        all(value is None for value in overrides.values())
        and args.solver is None
        and all(value is None for value in fast_overrides.values())
    ):
        return config_path

    tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="neupan-bench-", delete=False)
    with tmp:
        yaml.safe_dump(config, tmp)
    return tmp.name


def synthetic_points(state: np.ndarray, num_points: int, rng: np.random.Generator) -> np.ndarray:
    angles = rng.uniform(-math.pi, math.pi, size=num_points)
    radii = rng.uniform(1.5, 8.0, size=num_points)
    local = np.vstack((radii * np.cos(angles), radii * np.sin(angles)))

    theta = float(state[2, 0])
    rot = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=np.float32,
    )
    return rot @ local + state[:2]


def patch_timer(stats: dict[str, list[float]], name: str, obj: object, attr: str) -> None:
    original = getattr(obj, attr, None)
    if original is None:
        return

    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            stats[name].append((time.perf_counter() - start) * 1000.0)

    setattr(obj, attr, timed)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def summarize(name: str, values: list[float], frames: int | None = None) -> str:
    if not values:
        return f"{name:20s} no samples"
    per_frame = ""
    if frames:
        per_frame = f"  frame_sum={sum(values) / frames:8.3f} ms  calls/frame={len(values) / frames:5.2f}"
    return (
        f"{name:20s} mean={statistics.fmean(values):8.3f} ms  "
        f"p50={statistics.median(values):8.3f} ms  "
        f"p90={percentile(values, 90):8.3f} ms  "
        f"max={max(values):8.3f} ms"
        f"{per_frame}"
    )


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    torch.set_num_threads(args.torch_threads)

    source_config_path = str(Path(args.config))
    source_config = load_config(source_config_path)
    config_path = overridden_config_path(source_config_path, args)
    state = (
        np.array(args.state, dtype=np.float32).reshape(3, 1)
        if args.state is not None
        else default_state(source_config)
    )

    planner = neupan.init_from_yaml(config_path, time_print=False)
    rng = np.random.default_rng(args.seed)
    base_points = synthetic_points(state, args.points, rng).astype(np.float32)

    stats: dict[str, list[float]] = defaultdict(list)
    patch_timer(stats, "pan.forward", planner.pan, "forward")
    patch_timer(stats, "pan.generate_point_flow", planner.pan, "generate_point_flow")
    if planner.pan.dune_layer is not None:
        patch_timer(stats, "dune.forward", planner.pan.dune_layer, "forward")
    patch_timer(stats, "nrmp.forward", planner.pan.nrmp_layer, "forward")

    def run_once() -> tuple[np.ndarray, dict]:
        points = base_points
        if args.jitter > 0:
            points = points + rng.normal(0.0, args.jitter, size=points.shape).astype(np.float32)
        action, info = planner(state, points)
        if info.get("arrive"):
            planner.reset()
        if not np.all(np.isfinite(action)):
            raise RuntimeError(f"Planner returned non-finite action: {action!r}")
        return action, info

    for _ in range(args.warmup):
        run_once()
    stats.clear()

    total_ms: list[float] = []
    for _ in range(args.steps):
        start = time.perf_counter()
        run_once()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        total_ms.append(elapsed_ms)

    print(f"config={config_path}")
    print(f"steps={args.steps} warmup={args.warmup} points={args.points} torch_threads={args.torch_threads}")
    print(summarize("total planner", total_ms))
    for name in ("pan.forward", "pan.generate_point_flow", "dune.forward", "nrmp.forward"):
        print(summarize(name, stats.get(name, []), frames=args.steps))


if __name__ == "__main__":
    main()
