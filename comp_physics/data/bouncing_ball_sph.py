"""
Bouncing balls driven by SPH density / pressure forces.

Keeps the bouncing-ball setup (domain, random init, wall bounces, optional
elastic hard contacts) and adds the SPH force model from
generate_sph_dataset.py so local density/pressure actually push the balls:

    density_i  = sum_j m_j * W(r_ij)
    pressure_i = k * (density_i ** gamma - rho0 ** gamma)
    F_i        = -sum_j m_j * (P_i/rho_i^2 + P_j/rho_j^2) * grad_W(r_ij)

Trajectory state per particle: [x, y, vx, vy, density, pressure].
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional
from torch.utils.data import Dataset

from torch_geometric.data import Data, Batch, InMemoryDataset


# ---------------------------------------------------------------------------
# SPH density / pressure / forces (from generate_sph_dataset.py)
# ---------------------------------------------------------------------------

def cubic_spline_kernel(r: np.ndarray, h: float):
    """Standard 2D cubic spline SPH kernel and its radial gradient magnitude."""
    q = r / h
    sigma = 10.0 / (7.0 * np.pi * h ** 2)
    w = np.zeros_like(r)
    dw = np.zeros_like(r)

    m1 = q <= 1.0
    m2 = (q > 1.0) & (q <= 2.0)

    w[m1] = sigma * (1 - 1.5 * q[m1] ** 2 + 0.75 * q[m1] ** 3)
    dw[m1] = sigma * (-3 * q[m1] + 2.25 * q[m1] ** 2) / h

    w[m2] = sigma * 0.25 * (2 - q[m2]) ** 3
    dw[m2] = -sigma * 0.75 * (2 - q[m2]) ** 2 / h

    return w, dw


def compute_density(x: np.ndarray, h: float, mass: float) -> np.ndarray:
    diff = x[:, None, :] - x[None, :, :]
    r = np.sqrt(np.sum(diff ** 2, axis=-1) + 1e-9)
    w, _ = cubic_spline_kernel(r, h)
    density = mass * np.sum(w, axis=1)
    return np.maximum(density, 1e-3)


def compute_pressure(density: np.ndarray, k: float, gamma: float, rho0: float) -> np.ndarray:
    """Nonlinear equation of state (non-additive in neighborhood density)."""
    return k * (density ** gamma - rho0 ** gamma)


def sph_accelerations(
    x: np.ndarray,
    v: np.ndarray,
    h: float,
    mass: float,
    k: float,
    gamma: float,
    rho0: float,
    mu: float,
    gravity: float = 0.0,
):
    """
    SPH pressure + viscosity accelerations (and density, pressure).

    SPH kernels are evaluated in units of h (positions scaled by 1/h) so
    forces stay O(1) on pixel-scale domains; accelerations are converted
    back to pixel / s^2.
    """
    # Work in units of the smoothing length (effective h = 1).
    xs = x / h
    h_s = 1.0
    # Mass in scaled space so an isolated particle has density ≈ rho0.
    w0 = 10.0 / (7.0 * np.pi * h_s ** 2)
    mass_s = rho0 / w0

    density = compute_density(xs, h_s, mass_s)
    pressure = compute_pressure(density, k, gamma, rho0)

    diff = xs[:, None, :] - xs[None, :, :]
    r = np.sqrt(np.sum(diff ** 2, axis=-1) + 1e-9)
    _, dw = cubic_spline_kernel(r, h_s)
    grad_dir = diff / r[..., None]

    p_term = (
        pressure[:, None] / density[:, None] ** 2
        + pressure[None, :] / density[None, :] ** 2
    )
    np.fill_diagonal(p_term, 0.0)

    # a_s = F/m in scaled coordinates (mass cancels as in generate_sph_dataset).
    acc_s = -np.einsum("ij,ij,ijd->id", p_term, dw, grad_dir)

    dvs = (v[:, None, :] - v[None, :, :]) / h
    acc_s += -mu * np.einsum(
        "ij,ijd->id", dw / (density[None, :] + 1e-3), dvs
    )

    # Convert scaled acceleration back to pixel / s^2.
    acc = acc_s * h
    acc[:, 1] += gravity

    return acc, density, pressure


# ---------------------------------------------------------------------------
# Simulator: bouncing-ball world + SPH pressure forces
# ---------------------------------------------------------------------------

class BouncingBallsSPHSimulator:
    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        min_velocity: float = 10.0,
        max_velocity: float = 60.0,
        dt: float = 0.1,
        ball_radius: float = 60.0,
        # SPH force params
        h: Optional[float] = None,
        mass: Optional[float] = None,
        rho0: float = 1.0,
        k_pressure: float = 5.0,
        gamma: float = 4.0,
        viscosity: float = 0.3,
        gravity: float = 0.0,
        elastic_collisions: bool = True,
    ):
        """
        Bouncing-ball simulator where SPH density/pressure forces push balls.

        Args:
            width, height, min_velocity, max_velocity, dt, ball_radius:
                same role as BouncingBallsSimulator
            h: SPH smoothing length (defaults to 2 * ball_radius)
            mass: unused for forces (kept for API compatibility); density uses
                a scaled mass so isolated particles sit near rho0
            rho0, k_pressure, gamma: SPH equation-of-state params
            viscosity: artificial viscosity coefficient
            gravity: constant downward acceleration (pixel / s^2); 0 = none
            elastic_collisions: also resolve hard elastic overlaps
        """
        self.width = width
        self.height = height
        self.min_velocity = min_velocity
        self.max_velocity = max_velocity
        self.dt = dt
        self.ball_radius = ball_radius

        self.h = 2.0 * ball_radius if h is None else h
        self.rho0 = rho0
        self.k_pressure = k_pressure
        self.gamma = gamma
        self.viscosity = viscosity
        self.gravity = gravity
        self.elastic_collisions = elastic_collisions
        # Kept for compatibility / logging; forces use h-normalized mass.
        w0 = 10.0 / (7.0 * np.pi * self.h ** 2)
        self.mass = mass if mass is not None else (rho0 / w0)

    def generate_random_ball(self, existing_balls: List[Dict] = None) -> Dict:
        """Generate a ball with random initial position and velocity, avoiding intersections."""
        if existing_balls is None:
            existing_balls = []

        max_attempts = 100
        for attempt in range(max_attempts):
            x = np.random.uniform(self.ball_radius, self.width - self.ball_radius)
            y = np.random.uniform(self.ball_radius, self.height - self.ball_radius)

            valid_position = True
            for existing_ball in existing_balls:
                dx = x - existing_ball['x']
                dy = y - existing_ball['y']
                distance = np.sqrt(dx**2 + dy**2)
                min_distance = 2 * self.ball_radius + 5
                if distance < min_distance:
                    valid_position = False
                    break

            if valid_position:
                angle = np.random.uniform(0, 2 * np.pi)
                speed = np.random.uniform(self.min_velocity, self.max_velocity)
                speed = max(speed, 0.0)
                vx = speed * np.cos(angle)
                vy = speed * np.sin(angle)

                return {
                    'x': x,
                    'y': y,
                    'vx': vx,
                    'vy': vy,
                }

        print(
            f"Warning: Could not find non-intersecting random position after "
            f"{max_attempts} attempts. Using grid placement."
        )
        return self._generate_grid_ball(len(existing_balls))

    def _generate_grid_ball(self, ball_index: int) -> Dict:
        """Generate a ball in a grid pattern as fallback when random placement fails."""
        cols = int(np.ceil(np.sqrt(ball_index + 1)))
        rows = int(np.ceil((ball_index + 1) / cols))

        col = ball_index % cols
        row = ball_index // cols

        x_spacing = (self.width - 2 * self.ball_radius) / max(1, cols - 1) if cols > 1 else 0
        y_spacing = (self.height - 2 * self.ball_radius) / max(1, rows - 1) if rows > 1 else 0

        x = self.ball_radius + col * x_spacing
        y = self.ball_radius + row * y_spacing

        angle = np.random.uniform(0, 2 * np.pi)
        speed = np.random.uniform(10, self.max_velocity)
        vx = speed * np.cos(angle)
        vy = speed * np.sin(angle)

        return {
            'x': x,
            'y': y,
            'vx': vx,
            'vy': vy,
        }

    def _sph_state(self, balls: List[Dict]):
        """SPH accelerations, density, and pressure for current ball state."""
        x = np.array([[b['x'], b['y']] for b in balls], dtype=np.float64)
        v = np.array([[b['vx'], b['vy']] for b in balls], dtype=np.float64)
        acc, density, pressure = sph_accelerations(
            x,
            v,
            h=self.h,
            mass=self.mass,
            k=self.k_pressure,
            gamma=self.gamma,
            rho0=self.rho0,
            mu=self.viscosity,
            gravity=self.gravity,
        )
        return acc, density, pressure

    def simulate_trajectory(
        self,
        num_balls: int = 2,
        num_timesteps: int = 60,
        initial_balls=None,
    ) -> np.ndarray:
        """
        Simulate bouncing balls pushed by SPH pressure forces.

        Returns:
            trajectory: Array of shape (num_timesteps, num_balls, 6)
                        where last dimension is [x, y, vx, vy, density, pressure]
        """
        if initial_balls is None:
            balls = []
            for i in range(num_balls):
                ball = self.generate_random_ball(balls)
                balls.append(ball)
        else:
            print("using initial")
            # Copy so we don't mutate the caller's dicts in place.
            balls = [{k: v for k, v in b.items()} for b in initial_balls]

        trajectory = np.zeros((num_timesteps, num_balls, 6))

        for t in range(num_timesteps):
            acc, density, pressure = self._sph_state(balls)

            # Record state, then apply SPH accelerations to velocities.
            for i, ball in enumerate(balls):
                trajectory[t, i] = [
                    ball['x'], ball['y'], ball['vx'], ball['vy'],
                    density[i], pressure[i],
                ]
                ball['vx'] += acc[i, 0] * self.dt
                ball['vy'] += acc[i, 1] * self.dt

            for i, ball in enumerate(balls):
                # Update position
                ball['x'] += ball['vx'] * self.dt
                ball['y'] += ball['vy'] * self.dt

                # Handle wall collisions
                if ball['x'] - self.ball_radius <= 0 or ball['x'] + self.ball_radius >= self.width:
                    ball['vx'] = -ball['vx']
                    ball['x'] = max(self.ball_radius, min(self.width - self.ball_radius, ball['x']))

                if ball['y'] - self.ball_radius <= 0 or ball['y'] + self.ball_radius >= self.height:
                    ball['vy'] = -ball['vy']
                    ball['y'] = max(self.ball_radius, min(self.height - self.ball_radius, ball['y']))

                # Optional hard elastic contacts (on top of soft SPH repulsion)
                if self.elastic_collisions:
                    for j, other_ball in enumerate(balls):
                        if i != j:
                            dx = ball['x'] - other_ball['x']
                            dy = ball['y'] - other_ball['y']
                            distance = np.sqrt(dx**2 + dy**2)

                            if distance < 2 * self.ball_radius and distance > 0:
                                nx = dx / distance
                                ny = dy / distance

                                dvx = ball['vx'] - other_ball['vx']
                                dvy = ball['vy'] - other_ball['vy']
                                dvn = dvx * nx + dvy * ny

                                if dvn > 0:
                                    continue

                                impulse = 2 * dvn / 2

                                ball['vx'] -= impulse * nx
                                ball['vy'] -= impulse * ny
                                other_ball['vx'] += impulse * nx
                                other_ball['vy'] += impulse * ny

                                overlap = 2 * self.ball_radius - distance
                                ball['x'] += overlap * 0.5 * nx
                                ball['y'] += overlap * 0.5 * ny
                                other_ball['x'] -= overlap * 0.5 * nx
                                other_ball['y'] -= overlap * 0.5 * ny

        return trajectory

    def generate_windows(self, trajectory: np.ndarray, window_size: int = 3) -> List[np.ndarray]:
        windows = []
        num_timesteps = trajectory.shape[0]
        for i in range(num_timesteps - window_size + 1):
            windows.append(trajectory[i : i + window_size])
        return windows

    def generate_dataset(
        self,
        num_trajectories: int = 1000,
        num_balls: int = 2,
        num_timesteps: int = 60,
        window_size: int = 3,
    ) -> List[np.ndarray]:
        all_windows = []
        for i in range(num_trajectories):
            if i % 100 == 0:
                print(f"Generating trajectory {i}/{num_trajectories}")
            trajectory = self.simulate_trajectory(num_balls, num_timesteps)
            all_windows.extend(self.generate_windows(trajectory, window_size))
        return all_windows

    def save_dataset(self, windows: List[np.ndarray], filename: str):
        dataset = np.array(windows)
        np.save(filename, dataset)
        print(f"Dataset saved to {filename}")
        print(f"Dataset shape: {dataset.shape}")
        print(f"Total windows: {len(windows)}")

    def visualize_trajectory(
        self,
        trajectory: np.ndarray,
        save_path: str = None,
        radius=None,
        out_dir: str = None,
        progress: bool = False,
        frame_stride: int = 1,
        fmt: str = "png",
        dpi: int = 150,
        figsize=(6, 6),
        cmap: str = "viridis",
        dot_size: float = 18,
        show_colorbar: bool = True,
        show_frame: bool = True,
        crop_ball_idx: int = None,
        crop_margin: float = None,
        crop_margin_y: float = None,  # alias for crop_margin (backward compatible)
        crop_follow: bool = True,
        ball_labels=None,
        label_offset: float = None,
    ):
        """
        Trail visualization colored by SPH density.

        Saving modes:
          - ``out_dir``: write ``{out_dir}/frame_{t:03d}.{fmt}`` (preferred for eval)
          - ``save_path``: legacy flat path ``comp_physics/out/{save_path}_{t}.{fmt}``

        Optional square crop:
          - ``crop_ball_idx`` + ``crop_margin``: square window
            ``[x±margin] × [y±margin]`` on that ball (clipped to the domain).
            Frameless mode writes exact ``(2*margin) × (2*margin)`` pixel images
            so circles stay circular (e.g. margin=300 → 600×600).
          - ``crop_follow``: if True (default), re-center the window on the ball
            each frame; if False, keep the frame-0 crop fixed.

        ``ball_labels``: optional sequence of matplotlib mathtext labels, one per
        ball (e.g. ``(r"$p_1$", r"$p_2$", r"$p_3$")``). Drawn near each ball.

        Drawing is vectorized (one scatter per frame) and reuses a single figure
        so batched eval plotting stays tractable.
        """
        import os
        import matplotlib
        matplotlib.use("Agg", force=False)
        from matplotlib.patches import Circle
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        densities = trajectory[:, :, 4]
        vmin, vmax = float(densities.min()), float(densities.max())
        if vmax <= vmin:
            vmax = vmin + 1e-6
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap_obj = plt.get_cmap(cmap)
        fmt = str(fmt).lstrip(".").lower()
        if isinstance(figsize, (list, tuple)):
            figsize = tuple(figsize)

        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)

        T = int(trajectory.shape[0])
        N = int(trajectory.shape[1])
        xs = trajectory[:, :, 0]
        ys = trajectory[:, :, 1]
        dens = trajectory[:, :, 4]

        timesteps = list(range(0, T, max(1, int(frame_stride))))
        if T > 0 and (not timesteps or timesteps[-1] != T - 1):
            timesteps.append(T - 1)
        n_frames = len(timesteps)

        if crop_margin is None and crop_margin_y is not None:
            crop_margin = crop_margin_y
        do_crop = crop_ball_idx is not None and crop_margin is not None
        # Frameless square crop → fixed S×S pixel output (balls stay circular).
        fixed_pixel_size = None
        side = None
        x_lo0, x_hi0 = 0.0, float(self.width)
        y_lo0, y_hi0 = 0.0, float(self.height)
        if do_crop:
            crop_ball_idx = int(crop_ball_idx)
            if crop_ball_idx < 0 or crop_ball_idx >= N:
                raise ValueError(
                    f"crop_ball_idx={crop_ball_idx} out of range for N={N}"
                )
            crop_margin = float(crop_margin)
            side = 2.0 * crop_margin
            x0 = float(xs[0, crop_ball_idx])
            y0 = float(ys[0, crop_ball_idx])
            x_lo0 = x0 - crop_margin
            x_hi0 = x0 + crop_margin
            y_lo0 = y0 - crop_margin
            y_hi0 = y0 + crop_margin
            # Frameless square crop: keep the ball exactly centered (no domain
            # shift). Domain-clipping would move the window and leave ball 0
            # off-center whenever ±margin hits a wall.
            center_crop = not show_colorbar and not show_frame
            if not center_crop:
                if x_lo0 < 0:
                    x_hi0 -= x_lo0
                    x_lo0 = 0.0
                if x_hi0 > self.width:
                    x_lo0 -= (x_hi0 - self.width)
                    x_hi0 = float(self.width)
                if y_lo0 < 0:
                    y_hi0 -= y_lo0
                    y_lo0 = 0.0
                if y_hi0 > self.height:
                    y_lo0 -= (y_hi0 - self.height)
                    y_hi0 = float(self.height)
            if center_crop:
                out_s = int(round(side))
                fixed_pixel_size = (out_s, out_s)
                dpi = float(dpi)
                figsize = (out_s / dpi, out_s / dpi)

        # Stroke / marker sizes are in points; keep their *pixel* weight stable across dpi
        # so square crops (often dpi=100) match the default framed look (dpi≈150).
        ref_dpi = 150.0
        dpi_f = float(dpi)
        lw_scale = ref_dpi / dpi_f
        circle_lw = 2.0 * lw_scale
        trail_size = float(dot_size) * (lw_scale ** 2)
        center_size = 30.0 * (lw_scale ** 2)

        # Reuse one figure for all frames (creating fig/axes dominates when N*T is large).
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        ax.set_xlim(x_lo0, x_hi0)
        ax.set_ylim(y_lo0, y_hi0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor("white")
        fig.patch.set_facecolor("white")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            if show_frame:
                spine.set_linewidth(1.0)
            else:
                spine.set_visible(False)

        cbar = None
        if show_colorbar:
            sm = ScalarMappable(norm=norm, cmap=cmap_obj)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, label="density")
        if show_colorbar or show_frame:
            fig.tight_layout()
        else:
            # Fill the entire figure — no margins — so saved size == figsize*dpi.
            ax.set_position([0, 0, 1, 1])

        def _square_window(xc, yc):
            """Axis-aligned square of side ``side`` centered on (xc, yc).

            Frameless crops stay centered (may extend past the domain). Framed
            crops are domain-clipped while keeping side length.
            """
            half = 0.5 * side
            x_lo, x_hi = xc - half, xc + half
            y_lo, y_hi = yc - half, yc + half
            if not center_crop:
                if x_lo < 0:
                    x_hi -= x_lo
                    x_lo = 0.0
                if x_hi > self.width:
                    x_lo -= (x_hi - self.width)
                    x_hi = float(self.width)
                if y_lo < 0:
                    y_hi -= y_lo
                    y_lo = 0.0
                if y_hi > self.height:
                    y_lo -= (y_hi - self.height)
                    y_hi = float(self.height)
            return x_lo, x_hi, y_lo, y_hi

        # Freeze label offset directions from the initial configuration.
        label_dirs = None
        label_dist = None
        if ball_labels is not None:
            pad = (
                float(label_offset)
                if label_offset is not None
                else 0.55 * float(self.ball_radius)
            )
            label_dist = float(self.ball_radius) + pad
            x0 = xs[0]
            y0 = ys[0]
            cx0 = float(np.mean(x0))
            cy0 = float(np.mean(y0))
            label_dirs = []
            for i in range(N):
                dx = float(x0[i]) - cx0
                dy = float(y0[i]) - cy0
                norm_xy = (dx * dx + dy * dy) ** 0.5
                if norm_xy < 1e-6:
                    ux, uy = 1.0, 0.0
                else:
                    ux, uy = dx / norm_xy, dy / norm_xy
                label_dirs.append((ux, uy))

        for fi, t_end in enumerate(timesteps):
            t_end_clamped = min(t_end + 1, T)  # inclusive length of trail
            # Drop previous artists (keep colorbar).
            for coll in list(ax.collections):
                coll.remove()
            for patch in list(ax.patches):
                patch.remove()
            for txt in list(ax.texts):
                txt.remove()

            if do_crop and crop_follow:
                xc = float(xs[t_end_clamped - 1, crop_ball_idx])
                yc = float(ys[t_end_clamped - 1, crop_ball_idx])
                x_lo, x_hi, y_lo, y_hi = _square_window(xc, yc)
                ax.set_xlim(x_lo, x_hi)
                ax.set_ylim(y_lo, y_hi)

            # Vectorized trail: all balls × past positions in one scatter.
            # reshape(-1) is time-major: [t0b0..t0bN, t1b0..], so age repeats per time.
            x_trail = xs[:t_end_clamped].reshape(-1)
            y_trail = ys[:t_end_clamped].reshape(-1)
            d_trail = dens[:t_end_clamped].reshape(-1)
            ages = np.repeat(np.arange(t_end_clamped - 1, -1, -1), N)
            alphas = np.exp(-ages / max(t_end_clamped / 3.0, 1e-6)) * 0.8
            rgba = cmap_obj(norm(d_trail))
            rgba[:, 3] = alphas

            ax.scatter(
                x_trail,
                y_trail,
                s=trail_size,
                c=rgba,
                linewidths=0,
                zorder=1,
            )

            # Current ball positions + outline circles.
            final_x = xs[t_end_clamped - 1]
            final_y = ys[t_end_clamped - 1]
            final_d = dens[t_end_clamped - 1]
            final_rgba = cmap_obj(norm(final_d))
            ax.scatter(
                final_x,
                final_y,
                s=center_size,
                c=final_rgba,
                linewidths=0,
                zorder=4,
            )
            # Prefer individual patches over PatchCollection: collections can
            # ignore axes aspect and draw ellipses in frameless square crops.
            for i in range(N):
                ax.add_patch(
                    Circle(
                        (final_x[i], final_y[i]),
                        self.ball_radius,
                        facecolor="none",
                        edgecolor=final_rgba[i],
                        linewidth=circle_lw,
                        zorder=3,
                    )
                )

            if ball_labels is not None:
                # Offset directions are frozen from frame 0 so labels keep the
                # same side of each ball as the scene evolves (avoids labels
                # drifting into trails / neighbors when the centroid moves).
                for i in range(min(N, len(ball_labels))):
                    ux, uy = label_dirs[i]
                    ax.text(
                        float(final_x[i]) + label_dist * ux,
                        float(final_y[i]) + label_dist * uy,
                        ball_labels[i],
                        fontsize=16,
                        color="black",
                        ha="center",
                        va="center",
                        zorder=5,
                        usetex=False,
                        math_fontfamily="cm",
                    )

            if fixed_pixel_size is not None:
                # Exact WxH pixels (e.g. 800x600); no tight bbox reshaping.
                save_kwargs = {"dpi": dpi, "bbox_inches": None, "pad_inches": 0}
            elif show_colorbar or show_frame:
                save_kwargs = {"dpi": dpi, "bbox_inches": "tight"}
            else:
                save_kwargs = {"dpi": dpi, "bbox_inches": "tight", "pad_inches": 0}

            if out_dir is not None:
                fig.savefig(
                    os.path.join(out_dir, f"frame_{t_end:03d}.{fmt}"),
                    **save_kwargs,
                )
            elif save_path:
                fig.savefig(
                    f"comp_physics/out/{save_path}_{t_end}.{fmt}",
                    **save_kwargs,
                )

            if progress and ((fi + 1) % max(1, n_frames // 10) == 0 or fi + 1 == n_frames):
                print(
                    f"    saved frame {fi + 1}/{n_frames} "
                    f"({100.0 * (fi + 1) / n_frames:.0f}%)",
                    flush=True,
                )

        if cbar is not None:
            cbar.remove()
        plt.close(fig)
        return []


# ---------------------------------------------------------------------------
# Dataset wrappers
# ---------------------------------------------------------------------------

class BouncingBallSPHDatasetWrapper(Dataset):
    def __init__(
        self,
        data_array,
        max_velocity,
        width,
        height,
        density_scale: float = 1.0,
        pressure_scale: float = 1.0,
    ):
        # data: (B, T, N, 6) with [x, y, vx, vy, density, pressure]
        self.data = torch.from_numpy(data_array).float()
        self.data[:, :, :, 0] /= width
        self.data[:, :, :, 1] /= height
        self.data[:, :, :, 2:4] /= (max_velocity * 2)
        self.data[:, :, :, 4] /= density_scale
        self.data[:, :, :, 5] /= pressure_scale

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


class InMemoryBouncingBallSPHPyGDatasetWrapper(Dataset):
    def __init__(
        self,
        dataset,
        distance_threshold,
        include_density_pressure: bool = False,
    ):
        """
        Args:
            include_density_pressure: if False (default), node features are
                [x, y, vx, vy] so existing 4D models work unchanged.
        """
        super().__init__()
        self.dataset = dataset
        self.distance_threshold = distance_threshold
        self.include_density_pressure = include_density_pressure
        self.data_list = []
        print("Processing SPH dataset...")
        for data in self.dataset:
            # Always predict velocity delta (same target as bouncing_ball).
            target = data[1, :, 2:4] - data[0, :, 2:4]
            if include_density_pressure:
                initial = data[0, :, :]
            else:
                initial = data[0, :, :4]
            data_pyg = create_data_objects(
                initial.unsqueeze(0), self.distance_threshold, target.unsqueeze(0)
            )
            self.data_list.append(data_pyg[0])

    def __len__(self):
        return len(self.data_list)

    def generate_negative(self, data, std=1e-3):
        a = data.y
        a_neg = a.clone()
        choices = ['gaussian']
        choice = np.random.choice(choices)

        if choice == 'gaussian':
            noise = np.random.normal(0, std, size=a.shape)
            a_neg = a_neg + noise

        data.neg_y = a_neg
        return data

    def __getitem__(self, idx):
        data = self.data_list[idx]
        data = self.generate_negative(data)
        return data


class BouncingBallSPHPyGDatasetWrapper(InMemoryDataset):
    def __init__(
        self,
        dataset,
        root,
        split,
        distance_threshold,
        transform=None,
        pre_transform=None,
        force_reprocess=True,
        include_density_pressure: bool = False,
    ):
        self.dataset = dataset
        self.split = split
        self.distance_threshold = distance_threshold
        self.force_reprocess = force_reprocess
        self.include_density_pressure = include_density_pressure
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return [f'raw_{self.split}.pt']

    @property
    def processed_file_names(self):
        return [f'{self.split}_processed.pt']

    def process(self):
        data_list = []
        print("Processing SPH dataset...")
        for data in self.dataset:
            target = data[1, :, 2:4] - data[0, :, 2:4]
            if self.include_density_pressure:
                initial = data[0, :, :]
            else:
                initial = data[0, :, :4]
            data_pyg = create_data_objects(
                initial.unsqueeze(0), self.distance_threshold, target.unsqueeze(0)
            )
            data_list.append(data_pyg[0])

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
        print("Done")


def create_data_objects(
    node_features: torch.Tensor,
    distance_threshold: Optional[float],
    y: Optional[torch.Tensor] = None,
) -> List[Data]:
    B, N, D = node_features.size()

    if distance_threshold is None:
        sources = torch.arange(N, device=node_features.device).repeat(N)
        targets = torch.arange(N, device=node_features.device).repeat_interleave(N)
        mask = sources != targets
        edge_index = torch.stack([sources[mask], targets[mask]], dim=0)

        data_list = []
        for i in range(B):
            data = Data(x=node_features[i], edge_index=edge_index.clone())
            if y is not None:
                data.y = y[i]
            data_list.append(data)
        return data_list

    positions = node_features[:, :, :2]
    dist_matrices = torch.cdist(positions, positions)
    adj_matrices = dist_matrices < distance_threshold

    data_list = []
    for i in range(B):
        sources, targets = torch.where(adj_matrices[i])
        edge_index = torch.stack([sources, targets], dim=0)
        data = Data(x=node_features[i], edge_index=edge_index)
        if y is not None:
            data.y = y[i]
        data_list.append(data)
    return data_list


def batch_data_objects(data_list: List[Data]) -> Batch:
    return Batch.from_data_list(data_list)
