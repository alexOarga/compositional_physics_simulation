"""Shared helpers for bouncing-ball evaluation scripts."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def parse_num_balls_spec(spec: Any) -> Tuple[int, int]:
    """Parse ``num_balls`` config into inclusive ``(lo, hi)``.

    Accepts:
      - int: ``12`` → (12, 12)
      - str range: ``"8-12"`` → (8, 12)
      - list/tuple of length 2: ``[8, 12]`` → (8, 12)
    """
    if isinstance(spec, bool):
        raise ValueError(f"Invalid num_balls spec: {spec!r}")

    if isinstance(spec, (int, np.integer)):
        n = int(spec)
        return n, n

    if isinstance(spec, str):
        s = spec.strip()
        if "-" in s:
            lo_s, hi_s = s.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
        else:
            lo = hi = int(s)
        if lo > hi:
            lo, hi = hi, lo
        return lo, hi

    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        if len(spec) == 1:
            n = int(spec[0])
            return n, n
        if len(spec) == 2:
            lo, hi = int(spec[0]), int(spec[1])
            if lo > hi:
                lo, hi = hi, lo
            return lo, hi
        raise ValueError(
            f"num_balls list must have length 1 or 2, got {list(spec)!r}"
        )

    raise ValueError(
        f"Unsupported num_balls spec {spec!r}; use an int, 'lo-hi', or [lo, hi]"
    )


def sample_num_balls(spec: Any, rng: Optional[np.random.RandomState] = None) -> int:
    """Sample an integer num_balls from a fixed value or inclusive range."""
    lo, hi = parse_num_balls_spec(spec)
    if lo == hi:
        return lo
    if rng is None:
        return int(np.random.randint(lo, hi + 1))
    return int(rng.randint(lo, hi + 1))


def model_num_balls(spec: Any) -> int:
    """Num balls to pass into model constructors (uses range upper bound)."""
    _, hi = parse_num_balls_spec(spec)
    return hi


def sample_num_balls_per_eval(
    spec: Any,
    num_eval: int,
    rng: Optional[np.random.RandomState] = None,
) -> List[int]:
    """Sample one num_balls for each of ``num_eval`` rollouts."""
    return [sample_num_balls(spec, rng=rng) for _ in range(num_eval)]


def group_indices_by_num_balls(n_balls_list: Sequence[int]) -> Dict[int, List[int]]:
    """Map num_balls → list of eval indices (stable order within each group)."""
    by_n = defaultdict(list)
    for i, n in enumerate(n_balls_list):
        by_n[int(n)].append(i)
    return dict(sorted(by_n.items(), key=lambda kv: kv[0]))


def momentum_eval(vel_pred, vel_true, masses, eps=1e-12):
    """
    Compute momentum conservation metrics.

    vel_pred, vel_true: arrays with shape (B, T, N, D)
    masses: shape (N,) or (B, N) or (B, T, N)  (broadcastable)
    """
    vel_pred = np.asarray(vel_pred, dtype=np.float64)
    vel_true = np.asarray(vel_true, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)

    B, T, N, D = vel_pred.shape

    m = masses.reshape((1, 1) + masses.shape[-2:]) if masses.ndim > 1 else masses.reshape((1, 1, N))
    m = np.broadcast_to(m, (B, T, N))
    m = m[..., np.newaxis]
    mom_pred = m * vel_pred
    mom_true = m * vel_true

    P_pred = mom_pred.sum(axis=2)
    P_true = mom_true.sum(axis=2)

    r_t = P_pred - P_true
    R2_t = np.linalg.norm(r_t, axis=-1)

    P0_mag = np.linalg.norm(P_true[:, 0, :], axis=-1)
    denom = np.maximum(P0_mag[:, None], eps)
    rel_t = R2_t / denom

    deltaP = np.diff(P_pred, axis=1)
    deltaP_norm = np.linalg.norm(deltaP, axis=-1)

    metrics = {
        "R2_mean": np.mean(R2_t),
        "R2_median": np.median(R2_t),
        "R2_std": np.std(R2_t),
        "R2_90pct": np.percentile(R2_t, 90),
        "R2_max": np.max(R2_t),
        "rel_mean": np.mean(rel_t),
        "rel_median": np.median(rel_t),
        "rel_90pct": np.percentile(rel_t, 90),
        "deltaP_mean": np.mean(deltaP_norm),
        "deltaP_90pct": np.percentile(deltaP_norm, 90),
        "deltaP_max": np.max(deltaP_norm),
        "per_axis_mean_abs": np.mean(np.abs(r_t), axis=(0, 1)),
    }

    t = np.arange(T)
    t_mean = t.mean()
    denom_slope = np.sum((t - t_mean) ** 2)
    slopes = np.zeros((B, D))
    for b in range(B):
        for d in range(D):
            y = P_pred[b, :, d]
            slopes[b, d] = np.sum((t - t_mean) * (y - y.mean())) / (denom_slope + eps)
    metrics["slope_mean_norm"] = np.mean(np.linalg.norm(slopes, axis=-1))
    metrics["slopes_per_traj"] = slopes

    return {
        "metrics": [metrics],
        "P_pred": [P_pred],
        "P_true": [P_true],
        "R2_t": [R2_t],
        "rel_t": [rel_t],
        "deltaP_norm": [deltaP_norm],
    }


def sph_density_pressure(simulator, positions, velocities):
    """Recompute SPH density/pressure for (N, 2) position and velocity arrays."""
    balls = [
        {
            "x": float(positions[i, 0]),
            "y": float(positions[i, 1]),
            "vx": float(velocities[i, 0]),
            "vy": float(velocities[i, 1]),
        }
        for i in range(positions.shape[0])
    ]
    _, density, pressure = simulator._sph_state(balls)
    return density, pressure


def normalize_sph_trajectory(trajectory: torch.Tensor, params) -> torch.Tensor:
    """Normalize SPH state [x, y, vx, vy, density, pressure]."""
    trajectory = trajectory.clone()
    trajectory[..., 2:4] /= params.simulation.max_velocity * 2
    trajectory[..., 0] /= params.simulation.width
    trajectory[..., 1] /= params.simulation.height
    trajectory[..., 4] /= params.simulation.density_scale
    trajectory[..., 5] /= params.simulation.pressure_scale
    return trajectory


def denormalize_sph_trajectory(trajectory: torch.Tensor, params) -> torch.Tensor:
    """Inverse of normalize_sph_trajectory."""
    trajectory = trajectory.clone()
    trajectory[..., 0] *= params.simulation.width
    trajectory[..., 1] *= params.simulation.height
    trajectory[..., 2:4] *= params.simulation.max_velocity * 2
    trajectory[..., 4] *= params.simulation.density_scale
    trajectory[..., 5] *= params.simulation.pressure_scale
    return trajectory


def normalize_bb_trajectory(trajectory: torch.Tensor, params) -> torch.Tensor:
    """Normalize plain BB state [x, y, vx, vy]."""
    trajectory = trajectory.clone()
    trajectory[..., 2:4] /= params.simulation.max_velocity * 2
    trajectory[..., 0] /= params.simulation.width
    trajectory[..., 1] /= params.simulation.height
    return trajectory


def denormalize_bb_trajectory(trajectory: torch.Tensor, params) -> torch.Tensor:
    """Inverse of normalize_bb_trajectory."""
    trajectory = trajectory.clone()
    trajectory[..., 0] *= params.simulation.width
    trajectory[..., 1] *= params.simulation.height
    trajectory[..., 2:4] *= params.simulation.max_velocity * 2
    return trajectory


def normalize_mag_trajectory(trajectory: torch.Tensor, params) -> torch.Tensor:
    """Normalize mag state [x, y, vx, vy, θ, ω]."""
    trajectory = trajectory.clone()
    max_omega = float(params.simulation.max_omega)
    trajectory[..., 0] /= params.simulation.width
    trajectory[..., 1] /= params.simulation.height
    trajectory[..., 2:4] /= params.simulation.max_velocity * 2
    trajectory[..., 4] /= (2 * np.pi)
    trajectory[..., 5] /= max(max_omega, 1e-8)
    return trajectory


def denormalize_mag_trajectory(trajectory: torch.Tensor, params) -> torch.Tensor:
    """Inverse of normalize_mag_trajectory."""
    trajectory = trajectory.clone()
    max_omega = float(params.simulation.max_omega)
    trajectory[..., 0] *= params.simulation.width
    trajectory[..., 1] *= params.simulation.height
    trajectory[..., 2:4] *= params.simulation.max_velocity * 2
    trajectory[..., 4] *= (2 * np.pi)
    trajectory[..., 5] *= max(max_omega, 1e-8)
    return trajectory


def circular_mse(pred, target, period: float = 2 * np.pi) -> float:
    """MSE on angular difference wrapped to ``[-period/2, period/2]``."""
    d = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    half = period / 2.0
    d = (d + half) % period - half
    return float(np.mean(d ** 2))


def circular_mse_unit(pred, target) -> float:
    """Circular MSE for θ normalized to period 1 (i.e. θ / 2π)."""
    return circular_mse(pred, target, period=1.0)


def plot_enabled(params) -> bool:
    """True if plotting is on (supports nested ``plot.enabled`` or legacy ``plot: bool``)."""
    plot_cfg = params.get("plot", False)
    if hasattr(plot_cfg, "get"):
        return bool(plot_cfg.get("enabled", False))
    return bool(plot_cfg)


def resolve_plot_root(params) -> str:
    """Root folder for eval figures: ``{output_folder}/{model.type}_{sampling}``."""
    plot_cfg = params.get("plot", {})
    base = "comp_physics/out/bb_sph_eval"
    if hasattr(plot_cfg, "get"):
        base = plot_cfg.get("output_folder", base)
    return os.path.join(str(base), f"{params.model.type}_{params.sampling}")


def visualize_kwargs_from_config(params) -> dict:
    """Kwargs for ``BouncingBallsSPHSimulator.visualize_trajectory`` from plot config."""
    defaults = {
        "frame_stride": 1,
        "progress": True,
        "fmt": "png",
        "dpi": 150,
        "figsize": (6, 6),
        "cmap": "viridis",
        "dot_size": 18,
    }
    plot_cfg = params.get("plot", {})
    if not hasattr(plot_cfg, "get"):
        return defaults
    figsize = plot_cfg.get("figsize", defaults["figsize"])
    if figsize is not None:
        figsize = tuple(figsize)
    out = {
        "frame_stride": int(plot_cfg.get("frame_stride", defaults["frame_stride"])),
        "progress": bool(plot_cfg.get("progress", defaults["progress"])),
        "fmt": str(plot_cfg.get("format", defaults["fmt"])),
        "dpi": int(plot_cfg.get("dpi", defaults["dpi"])),
        "figsize": figsize,
        "cmap": str(plot_cfg.get("cmap", defaults["cmap"])),
        "dot_size": float(plot_cfg.get("dot_size", defaults["dot_size"])),
    }
    # Mag-only overlays (ignored by other visualize_trajectory APIs if absent).
    if "show_omega" in plot_cfg:
        out["show_omega"] = bool(plot_cfg.get("show_omega"))
    if "show_magnetic" in plot_cfg:
        out["show_magnetic"] = bool(plot_cfg.get("show_magnetic"))
    if "magnetic_rel_threshold" in plot_cfg:
        out["magnetic_rel_threshold"] = float(plot_cfg.get("magnetic_rel_threshold"))
    if "omega_scale" in plot_cfg and plot_cfg.get("omega_scale") is not None:
        out["omega_scale"] = float(plot_cfg.get("omega_scale"))
    elif out.get("show_omega") and hasattr(params, "simulation"):
        sim = params.simulation
        if hasattr(sim, "get") and sim.get("max_omega") is not None:
            out["omega_scale"] = float(sim.get("max_omega"))
        elif hasattr(sim, "max_omega"):
            out["omega_scale"] = float(sim.max_omega)
    return out
