"""
Bouncing balls with magnetic dipoles (N/S).

Keeps the bouncing-ball setup (domain, random init, wall bounces, elastic
hard contacts) and adds a 2D magnetic-dipole model:

    m_i = m_i * (cos θ_i, sin θ_i)          # dipole moment (N → S axis)
    B_i = B_ext + sum_{j≠i} B_dipole_j(r_i) # field at particle i
    τ_i = m_i × B_i                         # out-of-plane torque (scalar)
    F_i = force from ∇(m · B)               # optional translational forces
    I * α_i = τ_i                           # angular acceleration

Trajectory state per particle: [x, y, vx, vy, θ, ω].
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple
from torch.utils.data import Dataset

from torch_geometric.data import Data, Batch, InMemoryDataset


# ---------------------------------------------------------------------------
# Magnetic dipole field / force / torque
# ---------------------------------------------------------------------------

def magnetic_moments(theta: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Dipole moment vectors from orientation angles and magnitudes."""
    return np.stack([m * np.cos(theta), m * np.sin(theta)], axis=-1)


def dipole_fields(
    positions: np.ndarray,
    moments: np.ndarray,
    kappa: float,
    soft_core: float,
) -> np.ndarray:
    """
    Magnetic field at each particle due to every other dipole.

    Uses the point-dipole formula (μ0/4π absorbed into kappa):
        B(r) = kappa * (3 (m · r̂) r̂ - m) / r^3

    Args:
        positions: (N, 2)
        moments: (N, 2)
        kappa: coupling strength
        soft_core: minimum distance used in 1/r^3 to avoid singularities

    Returns:
        B_pair: (N, N, 2) field at i due to j (diagonal zeroed)
    """
    # r_ij = r_i - r_j  (from source j to observer i)
    r = positions[:, None, :] - positions[None, :, :]  # (N, N, 2)
    r2 = np.sum(r ** 2, axis=-1)
    r_safe = np.sqrt(np.maximum(r2, soft_core ** 2))
    r3 = r_safe ** 3
    r5 = r_safe ** 5

    m_dot_r = np.sum(moments[None, :, :] * r, axis=-1)  # (N, N): m_j · r_ij
    B = kappa * (
        3.0 * m_dot_r[..., None] * r / r5[..., None]
        - moments[None, :, :] / r3[..., None]
    )
    # No self-field
    n = positions.shape[0]
    B[np.arange(n), np.arange(n)] = 0.0
    return B


def dipole_force_pairs(
    positions: np.ndarray,
    moments: np.ndarray,
    kappa: float,
    soft_core: float,
) -> np.ndarray:
    """
    Pairwise translational forces between dipoles.

    Force on dipole 1 due to dipole 2 (r = r1 - r2):
        F = (3 kappa / r^4) [
            (m1·r̂) m2 + (m2·r̂) m1 + (m1·m2) r̂ - 5 (m1·r̂)(m2·r̂) r̂
        ]

    Returns:
        F_pair: (N, N, 2) force on i due to j (diagonal zeroed)
    """
    r = positions[:, None, :] - positions[None, :, :]  # (N, N, 2)
    r2 = np.sum(r ** 2, axis=-1)
    r_safe = np.sqrt(np.maximum(r2, soft_core ** 2))
    r_hat = r / r_safe[..., None]

    m1 = moments[:, None, :]   # (N, 1, 2) observer
    m2 = moments[None, :, :]   # (1, N, 2) source

    m1_dot = np.sum(m1 * r_hat, axis=-1)  # (N, N)
    m2_dot = np.sum(m2 * r_hat, axis=-1)
    m1_dot_m2 = np.sum(m1 * m2, axis=-1)

    pref = 3.0 * kappa / (r_safe ** 4)
    F_pair = pref[..., None] * (
        m1_dot[..., None] * m2
        + m2_dot[..., None] * m1
        + m1_dot_m2[..., None] * r_hat
        - 5.0 * (m1_dot * m2_dot)[..., None] * r_hat
    )
    n = positions.shape[0]
    F_pair[np.arange(n), np.arange(n)] = 0.0
    return F_pair


def dipole_forces(
    positions: np.ndarray,
    moments: np.ndarray,
    kappa: float,
    soft_core: float,
) -> np.ndarray:
    """Net translational force on each dipole from every other dipole."""
    return np.sum(
        dipole_force_pairs(positions, moments, kappa, soft_core),
        axis=1,
    )  # (N, 2)


def magnetic_accelerations(
    positions: np.ndarray,
    theta: np.ndarray,
    m: np.ndarray,
    kappa: float,
    B_ext: np.ndarray,
    mass: float,
    inertia: float,
    soft_core: float,
    apply_forces: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Magnetic linear accelerations, angular accelerations, and total B at each particle.

    Returns:
        acc: (N, 2) linear acceleration F/mass
        alpha: (N,) angular acceleration τ / I
        B_total: (N, 2) magnetic field at each particle
    """
    moments = magnetic_moments(theta, m)
    B_pair = dipole_fields(positions, moments, kappa, soft_core)
    B_total = B_ext[None, :] + np.sum(B_pair, axis=1)

    # τ = m × B  →  τ_z = mx By - my Bx
    torque = moments[:, 0] * B_total[:, 1] - moments[:, 1] * B_total[:, 0]
    alpha = torque / max(inertia, 1e-12)

    if apply_forces:
        force = dipole_forces(positions, moments, kappa, soft_core)
        # External uniform field contributes no net force
        acc = force / max(mass, 1e-12)
    else:
        acc = np.zeros_like(positions)

    return acc, alpha, B_total


# ---------------------------------------------------------------------------
# Simulator: bouncing-ball world + magnetic dipoles
# ---------------------------------------------------------------------------

class BouncingBallsMagSimulator:
    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        min_velocity: float = 10.0,
        max_velocity: float = 60.0,
        dt: float = 0.1,
        ball_radius: float = 60.0,
        # Magnetic params (scaled so dipole forces/torques visibly matter
        # on the pixel-sized bouncing-ball domain; I << 0.5 m R^2).
        kappa: float = 1e8,
        B_ext: Tuple[float, float] = (0.5, 0.0),
        moment_min: float = 1.0,
        moment_max: float = 1.0,
        mass: float = 1.0,
        inertia: Optional[float] = 50.0,
        soft_core: Optional[float] = None,
        apply_magnetic_forces: bool = True,
        angular_damping: float = 0.1,
        elastic_collisions: bool = True,
    ):
        """
        Bouncing-ball simulator with magnetic dipoles (orientation + torque).

        Args:
            width, height, min_velocity, max_velocity, dt, ball_radius:
                same role as BouncingBallsSimulator
            kappa: dipole coupling (μ0/4π scale); larger → stronger interactions
            B_ext: uniform external field (Bx, By); produces aligning torque
            moment_min, moment_max: range for random |m| per ball
            mass: particle mass (for F = ma)
            inertia: moment of inertia (default 50; pass None for 0.5 * mass * R^2)
            soft_core: min distance in dipole 1/r^3 (defaults to ball_radius)
            apply_magnetic_forces: if False, only torques (no translational F)
            angular_damping: linear drag on ω each step (0 = none)
            elastic_collisions: resolve hard elastic overlaps
        """
        self.width = width
        self.height = height
        self.min_velocity = min_velocity
        self.max_velocity = max_velocity
        self.dt = dt
        self.ball_radius = ball_radius

        self.kappa = kappa
        self.B_ext = np.asarray(B_ext, dtype=np.float64)
        self.moment_min = moment_min
        self.moment_max = moment_max
        self.mass = mass
        self.inertia = (
            0.5 * mass * ball_radius ** 2 if inertia is None else inertia
        )
        self.soft_core = ball_radius if soft_core is None else soft_core
        self.apply_magnetic_forces = apply_magnetic_forces
        self.angular_damping = angular_damping
        self.elastic_collisions = elastic_collisions

    def _random_moment(self) -> float:
        if self.moment_min == self.moment_max:
            return float(self.moment_min)
        return float(np.random.uniform(self.moment_min, self.moment_max))

    def generate_random_ball(self, existing_balls: List[Dict] = None) -> Dict:
        """Generate a ball with random pose, velocity, and dipole orientation."""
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
                distance = np.sqrt(dx ** 2 + dy ** 2)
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
                theta = np.random.uniform(0, 2 * np.pi)
                omega = 0.0

                return {
                    'x': x,
                    'y': y,
                    'vx': vx,
                    'vy': vy,
                    'theta': theta,
                    'omega': omega,
                    'm': self._random_moment(),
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
            'theta': np.random.uniform(0, 2 * np.pi),
            'omega': 0.0,
            'm': self._random_moment(),
        }

    def _magnetic_state(self, balls: List[Dict]):
        """Magnetic accelerations and field for current ball state."""
        positions = np.array([[b['x'], b['y']] for b in balls], dtype=np.float64)
        theta = np.array([b['theta'] for b in balls], dtype=np.float64)
        m = np.array([b['m'] for b in balls], dtype=np.float64)
        acc, alpha, B_total = magnetic_accelerations(
            positions,
            theta,
            m,
            kappa=self.kappa,
            B_ext=self.B_ext,
            mass=self.mass,
            inertia=self.inertia,
            soft_core=self.soft_core,
            apply_forces=self.apply_magnetic_forces,
        )
        return acc, alpha, B_total

    def simulate_trajectory(
        self,
        num_balls: int = 2,
        num_timesteps: int = 60,
        initial_balls=None,
    ) -> np.ndarray:
        """
        Simulate bouncing balls with magnetic dipoles.

        Returns:
            trajectory: Array of shape (num_timesteps, num_balls, 6)
                        where last dimension is [x, y, vx, vy, θ, ω]
        """
        if initial_balls is None:
            balls = []
            for i in range(num_balls):
                ball = self.generate_random_ball(balls)
                balls.append(ball)
        else:
            print("using initial")
            balls = initial_balls

        trajectory = np.zeros((num_timesteps, num_balls, 6))

        for t in range(num_timesteps):
            acc, alpha, _B = self._magnetic_state(balls)

            # Record state, then apply magnetic linear / angular accelerations.
            for i, ball in enumerate(balls):
                trajectory[t, i] = [
                    ball['x'], ball['y'], ball['vx'], ball['vy'],
                    ball['theta'], ball['omega'],
                ]
                ball['vx'] += acc[i, 0] * self.dt
                ball['vy'] += acc[i, 1] * self.dt
                ball['omega'] += alpha[i] * self.dt
                if self.angular_damping > 0.0:
                    ball['omega'] *= max(0.0, 1.0 - self.angular_damping * self.dt)

            for i, ball in enumerate(balls):
                # Update position and orientation
                ball['x'] += ball['vx'] * self.dt
                ball['y'] += ball['vy'] * self.dt
                ball['theta'] = (ball['theta'] + ball['omega'] * self.dt) % (2 * np.pi)

                # Handle wall collisions
                if ball['x'] - self.ball_radius <= 0 or ball['x'] + self.ball_radius >= self.width:
                    ball['vx'] = -ball['vx']
                    ball['x'] = max(self.ball_radius, min(self.width - self.ball_radius, ball['x']))

                if ball['y'] - self.ball_radius <= 0 or ball['y'] + self.ball_radius >= self.height:
                    ball['vy'] = -ball['vy']
                    ball['y'] = max(self.ball_radius, min(self.height - self.ball_radius, ball['y']))

                # Optional hard elastic contacts
                if self.elastic_collisions:
                    for j, other_ball in enumerate(balls):
                        if i != j:
                            dx = ball['x'] - other_ball['x']
                            dy = ball['y'] - other_ball['y']
                            distance = np.sqrt(dx ** 2 + dy ** 2)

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
        show_omega: bool = False,
        show_magnetic: bool = False,
        magnetic_rel_threshold: float = 0.15,
        omega_scale: float = None,
    ):
        """
        Trail visualization with N/S dipole orientation drawn on each ball.
        Red half / tip = North, white = South.

        Optional overlays:
          - ``show_omega``: curved arrows around each ball for angular velocity
          - ``show_magnetic``: pair lines for attract (teal) / repel (orange)

        Saving modes:
          - ``out_dir``: write ``{out_dir}/frame_{t:03d}.{fmt}`` (preferred for eval)
          - ``save_path``: legacy flat path ``comp_physics/out/{save_path}_{t}.{fmt}``
        """
        import os
        import matplotlib
        matplotlib.use("Agg", force=False)
        from matplotlib.patches import Arc, Circle, FancyArrowPatch, Wedge
        from matplotlib.collections import LineCollection, PatchCollection

        _ = cmap  # unused; mag trails use a fixed ball color
        _ = radius
        ball_color = "#3A3A3A"
        trail_color = "#8A8A8A"
        attract_color = "#2A9D8F"
        repel_color = "#E76F51"
        omega_color = "#555555"
        fmt = str(fmt).lstrip(".").lower()
        if isinstance(figsize, (list, tuple)):
            figsize = tuple(figsize)

        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)

        T = int(trajectory.shape[0])
        N = int(trajectory.shape[1])
        xs = trajectory[:, :, 0]
        ys = trajectory[:, :, 1]
        thetas = trajectory[:, :, 4]
        omegas = trajectory[:, :, 5] if trajectory.shape[-1] > 5 else np.zeros((T, N))
        ball_colors = np.array([ball_color] * N)
        trail_colors = np.array([trail_color] * N)

        if omega_scale is None:
            omega_peak = float(np.max(np.abs(omegas))) if T > 0 else 0.0
            omega_scale = omega_peak if omega_peak > 1e-8 else 1.0
        else:
            omega_scale = float(omega_scale)

        # Fixed |m| for interaction viz (matches typical moment_min == moment_max).
        m_mag = 0.5 * (float(self.moment_min) + float(self.moment_max))

        timesteps = list(range(0, T, max(1, int(frame_stride))))
        if T > 0 and (not timesteps or timesteps[-1] != T - 1):
            timesteps.append(T - 1)
        n_frames = len(timesteps)

        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect("equal")
        ax.set_facecolor("white")
        fig.patch.set_facecolor("white")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
        fig.tight_layout()

        for fi, t_end in enumerate(timesteps):
            t_end_clamped = min(t_end + 1, T)
            for coll in list(ax.collections):
                coll.remove()
            for patch in list(ax.patches):
                patch.remove()

            x_trail = xs[:t_end_clamped].reshape(-1)
            y_trail = ys[:t_end_clamped].reshape(-1)
            ages = np.repeat(np.arange(t_end_clamped - 1, -1, -1), N)
            alphas = np.exp(-ages / max(t_end_clamped / 3.0, 1e-6)) * 0.8
            c_trail = np.tile(trail_colors, t_end_clamped)

            ax.scatter(
                x_trail,
                y_trail,
                s=dot_size,
                c=c_trail,
                alpha=alphas,
                linewidths=0,
                zorder=1,
            )

            final_x = xs[t_end_clamped - 1]
            final_y = ys[t_end_clamped - 1]
            final_theta = thetas[t_end_clamped - 1]
            final_omega = omegas[t_end_clamped - 1]

            if show_magnetic and N >= 2:
                positions = np.stack([final_x, final_y], axis=-1).astype(np.float64)
                moments = magnetic_moments(
                    final_theta.astype(np.float64),
                    np.full(N, m_mag, dtype=np.float64),
                )
                F_pair = dipole_force_pairs(
                    positions, moments, self.kappa, self.soft_core,
                )
                r = positions[:, None, :] - positions[None, :, :]
                r2 = np.sum(r ** 2, axis=-1)
                r_safe = np.sqrt(np.maximum(r2, self.soft_core ** 2))
                r_hat = r / r_safe[..., None]
                # Positive radial force on i due to j => repulsion.
                F_rad = np.sum(F_pair * r_hat, axis=-1)

                pair_vals = []
                for i in range(N):
                    for j in range(i + 1, N):
                        pair_vals.append(abs(float(F_rad[i, j])))
                f_max = max(pair_vals) if pair_vals else 0.0
                thresh = float(magnetic_rel_threshold) * f_max

                segs, line_colors, line_widths = [], [], []
                if f_max > 0.0:
                    for i in range(N):
                        for j in range(i + 1, N):
                            fr = float(F_rad[i, j])
                            strength = abs(fr)
                            if strength < thresh:
                                continue
                            frac = min(strength / f_max, 1.0)
                            segs.append(
                                [
                                    (float(final_x[i]), float(final_y[i])),
                                    (float(final_x[j]), float(final_y[j])),
                                ]
                            )
                            line_colors.append(
                                attract_color if fr < 0.0 else repel_color
                            )
                            line_widths.append(0.8 + 2.4 * frac)

                if segs:
                    lc = LineCollection(
                        segs,
                        colors=line_colors,
                        linewidths=line_widths,
                        alpha=0.75,
                        zorder=0,
                    )
                    ax.add_collection(lc)

            wedges = []
            circles = []
            for i in range(N):
                color = ball_colors[i]
                theta = float(final_theta[i])
                omega = float(final_omega[i])
                fx, fy = float(final_x[i]), float(final_y[i])
                wedges.append(
                    Wedge(
                        (fx, fy),
                        self.ball_radius,
                        np.degrees(theta) - 90.0,
                        np.degrees(theta) + 90.0,
                        facecolor="#C23B22",
                        alpha=0.25,
                        zorder=2,
                    )
                )
                wedges.append(
                    Wedge(
                        (fx, fy),
                        self.ball_radius,
                        np.degrees(theta) + 90.0,
                        np.degrees(theta) + 270.0,
                        facecolor="#FFFFFF",
                        alpha=0.25,
                        zorder=2,
                    )
                )
                circles.append(
                    Circle(
                        (fx, fy),
                        self.ball_radius,
                        facecolor="none",
                        edgecolor=color,
                        linewidth=2.0,
                        zorder=3,
                    )
                )
                arrow_len = self.ball_radius * 0.85
                dx = arrow_len * np.cos(theta)
                dy = arrow_len * np.sin(theta)
                ax.add_patch(
                    FancyArrowPatch(
                        (fx - dx, fy - dy),
                        (fx + dx, fy + dy),
                        arrowstyle="->",
                        mutation_scale=12,
                        linewidth=1.5,
                        color="black",
                        zorder=5,
                    )
                )

                if show_omega and omega_scale > 0.0:
                    frac = min(abs(omega) / omega_scale, 1.0)
                    if frac >= 0.05:
                        span = 35.0 + 110.0 * frac
                        sign = 1.0 if omega >= 0.0 else -1.0
                        # Sweep on the side opposite the N tip to reduce clutter.
                        start = np.degrees(theta) + 180.0 - 0.5 * sign * span
                        end = start + sign * span
                        r_arc = self.ball_radius * 1.25
                        theta1, theta2 = (start, end) if sign > 0 else (end, start)
                        ax.add_patch(
                            Arc(
                                (fx, fy),
                                2.0 * r_arc,
                                2.0 * r_arc,
                                angle=0.0,
                                theta1=theta1,
                                theta2=theta2,
                                linewidth=1.2 + 1.5 * frac,
                                color=omega_color,
                                zorder=6,
                            )
                        )
                        tip = np.radians(end)
                        tx = fx + r_arc * np.cos(tip)
                        ty = fy + r_arc * np.sin(tip)
                        # Arrowhead tangent to the arc at the tip.
                        tang = tip + (0.5 * np.pi if sign > 0 else -0.5 * np.pi)
                        head = 0.22 * self.ball_radius
                        ax.add_patch(
                            FancyArrowPatch(
                                (tx - head * np.cos(tang), ty - head * np.sin(tang)),
                                (tx + 0.15 * head * np.cos(tang), ty + 0.15 * head * np.sin(tang)),
                                arrowstyle="->",
                                mutation_scale=8 + 6 * frac,
                                linewidth=1.0,
                                color=omega_color,
                                zorder=7,
                            )
                        )

            ax.add_collection(PatchCollection(wedges, match_original=True))
            ax.add_collection(PatchCollection(circles, match_original=True))

            if out_dir is not None:
                fig.savefig(
                    os.path.join(out_dir, f"frame_{t_end:03d}.{fmt}"),
                    bbox_inches="tight",
                    dpi=dpi,
                )
            elif save_path:
                fig.savefig(
                    f"comp_physics/out/{save_path}_{t_end}.{fmt}",
                    bbox_inches="tight",
                    dpi=dpi,
                )

            if progress and ((fi + 1) % max(1, n_frames // 10) == 0 or fi + 1 == n_frames):
                print(
                    f"    saved frame {fi + 1}/{n_frames} "
                    f"({100.0 * (fi + 1) / n_frames:.0f}%)",
                    flush=True,
                )

        plt.close(fig)
        return []


# ---------------------------------------------------------------------------
# Dataset wrappers
# ---------------------------------------------------------------------------

class BouncingBallMagDatasetWrapper(Dataset):
    def __init__(
        self,
        data_array,
        max_velocity,
        width,
        height,
        max_omega: float = 1.0,
    ):
        # data: (B, T, N, 6) with [x, y, vx, vy, θ, ω]
        self.data = torch.from_numpy(data_array).float()
        self.data[:, :, :, 0] /= width
        self.data[:, :, :, 1] /= height
        self.data[:, :, :, 2:4] /= (max_velocity * 2)
        # Map θ to [0, 1); keep ω scaled by a characteristic angular speed
        self.data[:, :, :, 4] /= (2 * np.pi)
        self.data[:, :, :, 5] /= max(max_omega, 1e-8)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


def _magnetic_targets(data, predict_orientation: bool):
    """
    Build regression targets from a (T, N, 6) window.

    predict_orientation=False → [Δvx, Δvy]
    predict_orientation=True  → [Δvx, Δvy, Δθ, Δω]
        (Δθ wrapped to [-0.5, 0.5] in normalized θ units)
    """
    dvx = data[1, :, 2] - data[0, :, 2]
    dvy = data[1, :, 3] - data[0, :, 3]
    if not predict_orientation:
        return torch.stack([dvx, dvy], dim=-1)

    dtheta = data[1, :, 4] - data[0, :, 4]
    # Wrap normalized angle delta into [-0.5, 0.5]
    dtheta = ((dtheta + 0.5) % 1.0) - 0.5
    domega = data[1, :, 5] - data[0, :, 5]
    return torch.stack([dvx, dvy, dtheta, domega], dim=-1)


class InMemoryBouncingBallMagPyGDatasetWrapper(Dataset):
    def __init__(
        self,
        dataset,
        distance_threshold,
        include_orientation: bool = True,
        predict_orientation: bool = True,
    ):
        """
        Args:
            include_orientation: if True, node features are [x, y, vx, vy, θ, ω];
                if False, only [x, y, vx, vy] for compatibility with 4D models.
            predict_orientation: if True, target is [Δvx, Δvy, Δθ, Δω];
                else [Δvx, Δvy].
        """
        super().__init__()
        self.dataset = dataset
        self.distance_threshold = distance_threshold
        self.include_orientation = include_orientation
        self.predict_orientation = predict_orientation
        self.data_list = []
        print("Processing magnetic bouncing-ball dataset...")
        for data in self.dataset:
            target = _magnetic_targets(data, predict_orientation)

            if include_orientation:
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
        noise = np.random.normal(0, std, size=a.shape)
        a_neg = a_neg + noise
        data.neg_y = a_neg
        return data

    def __getitem__(self, idx):
        data = self.data_list[idx]
        data = self.generate_negative(data)
        return data


class BouncingBallMagPyGDatasetWrapper(InMemoryDataset):
    def __init__(
        self,
        dataset,
        root,
        split,
        distance_threshold,
        transform=None,
        pre_transform=None,
        force_reprocess=True,
        include_orientation: bool = True,
        predict_orientation: bool = True,
    ):
        self.dataset = dataset
        self.split = split
        self.distance_threshold = distance_threshold
        self.force_reprocess = force_reprocess
        self.include_orientation = include_orientation
        self.predict_orientation = predict_orientation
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
        print("Processing magnetic bouncing-ball dataset...")
        for data in self.dataset:
            target = _magnetic_targets(data, self.predict_orientation)

            if self.include_orientation:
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
