"""Batched SPH bouncing-ball evaluation (multiple rollouts per forward pass)."""

import os
import random
import time
from collections import defaultdict

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from comp_physics.data.bouncing_ball_sph import (
    BouncingBallsSPHSimulator,
    batch_data_objects,
    create_data_objects,
)
from comp_physics.diffusion.anneal_samplers import (
    AnnealedCHASampler,
    AnnealedMALASampler,
    AnnealedUHASampler,
    AnnealedULASampler,
)
from comp_physics.diffusion.composable_diffusion.model_creation import (
    Sampler_create_gaussian_diffusion,
)
from comp_physics.eval_bouncing_ball_utils import (
    denormalize_sph_trajectory,
    model_num_balls,
    momentum_eval,
    normalize_sph_trajectory,
    parse_num_balls_spec,
    plot_enabled,
    resolve_plot_root,
    sample_num_balls,
    sph_density_pressure,
    visualize_kwargs_from_config,
)
from comp_physics.models_sph import CPM_TYPES, GNN_TYPES, build_sph_model
from comp_physics.sampling import batched_pyg_particle_sampling, p_sample_loop

options = {
    "learn_sigma": False,
    "noise_schedule": "linear",
}


def _set_model_num_balls(model, num_balls):
    if hasattr(model, "num_balls"):
        model.num_balls = num_balls
    if hasattr(model, "net") and hasattr(model.net, "num_balls"):
        model.net.num_balls = num_balls


def _recompute_sph_batch(simulator, positions, velocities, params, device):
    """positions/velocities: (B, N, 2) in physical units → normalized dens/press (B, N, 1)."""
    dens_list, press_list = [], []
    for b in range(positions.shape[0]):
        dens_np, press_np = sph_density_pressure(
            simulator,
            positions[b].detach().cpu().numpy(),
            velocities[b].detach().cpu().numpy(),
        )
        dens_list.append(torch.tensor(dens_np, device=device, dtype=torch.float32))
        press_list.append(torch.tensor(press_np, device=device, dtype=torch.float32))
    dens = torch.stack(dens_list, dim=0).unsqueeze(-1) / params.simulation.density_scale
    press = torch.stack(press_list, dim=0).unsqueeze(-1) / params.simulation.pressure_scale
    return dens, press


@hydra.main(version_base=None, config_path="./configs", config_name="bouncing_ball_sph_eval")
def experiment(params: DictConfig):
    device = params.device

    if not params.get("pk_path"):
        raise ValueError(
            "Set pk_path to a trained checkpoint, e.g. "
            "pk_path=comp_physics/pk/bouncing_sph__diffusion_CPM-pressure_sum.pk"
        )

    diffusion = Sampler_create_gaussian_diffusion(
        steps=params.num_steps,
        learn_sigma=options["learn_sigma"],
        noise_schedule=options["noise_schedule"],
        timestep_respacing=str(params.num_steps),
    )

    random.seed(params.seed)
    np.random.seed(params.seed)
    torch.manual_seed(params.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(params.seed)

    simulator = BouncingBallsSPHSimulator(
        width=params.simulation.width,
        height=params.simulation.height,
        min_velocity=params.simulation.min_velocity,
        max_velocity=params.simulation.max_velocity,
        dt=0.2,
        ball_radius=params.simulation.ball_radius,
        h=params.simulation.h,
        mass=params.simulation.mass,
        rho0=params.simulation.rho0,
        k_pressure=params.simulation.k_pressure,
        gamma=params.simulation.gamma,
        viscosity=params.simulation.viscosity,
        gravity=params.simulation.gravity,
        elastic_collisions=params.simulation.elastic_collisions,
    )

    num_balls_spec = params.simulation.num_balls
    num_balls_lo, num_balls_hi = parse_num_balls_spec(num_balls_spec)
    ctor_num_balls = model_num_balls(num_balls_spec)
    eval_batch_size = int(params.get("eval_batch_size", 8))
    num_eval = int(params.get("num_eval", 30))
    num_timesteps = int(params.get("num_timesteps", 60))

    model = build_sph_model(params, diffusion, ctor_num_balls)
    model.load_state_dict(torch.load(params.pk_path, map_location=device))
    model.to(device)
    model.eval()

    la_steps = 20
    la_step_sizes = diffusion.betas * 2
    ha_steps = 10
    num_leapfrog_steps = 3
    damping_coeff = 0.9
    mass_diag_sqrt = diffusion.betas
    ha_step_sizes = diffusion.betas * 0.1

    def gradient_function(x, t, **kwargs):
        return -1 * model.p_gradient(x, t, **kwargs).detach()

    def energy_function(x, t, **kwargs):
        energy = -1 * model.p_energy(x, t, **kwargs).detach()
        grad = -1 * model.p_gradient(x, t, **kwargs).detach()
        return energy, grad

    sampler_type = params.sampling
    sampler = None
    if sampler_type == "ULA":
        sampler = AnnealedULASampler(100, la_steps, la_step_sizes, gradient_function)
    elif sampler_type == "MALA":
        sampler = AnnealedMALASampler(100, la_steps, la_step_sizes, energy_function)
    elif sampler_type == "UHMC":
        sampler = AnnealedUHASampler(
            100, ha_steps, ha_step_sizes, damping_coeff,
            mass_diag_sqrt, num_leapfrog_steps, gradient_function,
        )
    elif sampler_type == "HMC":
        sampler = AnnealedCHASampler(
            100, ha_steps, ha_step_sizes, damping_coeff,
            mass_diag_sqrt, num_leapfrog_steps, energy_function,
        )

    list_loss_position = []
    list_loss_velocity = []
    list_loss_density = []
    list_loss_pressure = []
    norm_list_loss_position = []
    norm_list_loss_velocity = []
    norm_list_loss_density = []
    norm_list_loss_pressure = []
    list_wall_clock = []
    momentum_metrics = defaultdict(list)
    loss_fn = torch.nn.MSELoss()

    os.makedirs("comp_physics/out", exist_ok=True)
    do_plot = plot_enabled(params)
    plot_kwargs = visualize_kwargs_from_config(params)
    save_gt = bool(params.plot.get("save_gt", True)) if do_plot else False
    save_pred = bool(params.plot.get("save_pred", True)) if do_plot else False
    plot_root = None
    if do_plot:
        plot_root = resolve_plot_root(params)
        os.makedirs(plot_root, exist_ok=True)
        print(
            f"Plotting enabled → {plot_root} "
            f"(format={plot_kwargs['fmt']}, dpi={plot_kwargs['dpi']}, "
            f"frame_stride={plot_kwargs['frame_stride']}, "
            f"save_gt={save_gt}, save_pred={save_pred})"
        )
    print(
        f"Batched SPH eval: num_eval={num_eval}, eval_batch_size={eval_batch_size}, "
        f"num_balls=[{num_balls_lo}, {num_balls_hi}], sampling={params.sampling}"
    )

    for batch_start in range(0, num_eval, eval_batch_size):
        B = min(eval_batch_size, num_eval - batch_start)
        print("-" * 50, f"batch {batch_start}:{batch_start + B}")

        # Fixed num_balls within a batch (required by batched_pyg_particle_sampling shapes)
        batch_num_balls = sample_num_balls(num_balls_spec)
        _set_model_num_balls(model, batch_num_balls)

        trajectories = []
        for _ in range(B):
            traj = simulator.simulate_trajectory(
                num_balls=batch_num_balls, num_timesteps=num_timesteps
            )
            traj = torch.tensor(traj, device=device, dtype=torch.float32)
            trajectories.append(normalize_sph_trajectory(traj, params))
        trajectories = torch.stack(trajectories, dim=0)  # (B, T, N, 6)

        initial_state = trajectories[:, 0, :, :4].clone()  # (B, N, 4)
        predicted_trajectory = [trajectories[:, 0].clone()]
        t_annealed = torch.zeros(B, device=device, dtype=torch.long)

        for tt in range(trajectories.shape[1] - 1):
            t_start = time.perf_counter()
            data_list = create_data_objects(
                initial_state, params.model.distance_threshold, None
            )

            if params.model.type in CPM_TYPES:
                if params.sampling in ["reverse_diffusion", "ULA", "MALA", "UHMC", "HMC"]:
                    batch = batch_data_objects(data_list)
                    predicted_acc = p_sample_loop(
                        diffusion,
                        sampler=sampler,
                        model=model,
                        shape=(B, batch_num_balls * 2),
                        annealed_timestep=t_annealed,
                        model_kwargs={"x_initial": batch},
                        device=torch.device(device),
                    )
                elif params.sampling == "gd":
                    predicted_acc = batched_pyg_particle_sampling(
                        data_list,
                        diffusion,
                        sampler=None,
                        clip_denoised=True,
                        model=model,
                        shape=(1, batch_num_balls * 2),
                        annealed_timestep=t_annealed,
                        gd_num_particles=params.gd_num_particles,
                        model_kwargs=None,
                        device=torch.device(device),
                        steps=params.gd_steps,
                    )
                else:
                    raise ValueError(f"Unknown sampling method: {params.sampling}")

            elif params.model.type in GNN_TYPES:
                batch = batch_data_objects(data_list)
                predicted_acc = model(batch)
                predicted_acc = predicted_acc.reshape(B, batch_num_balls * 2)
            else:
                raise ValueError(f"Unknown model type: {params.model.type}")

            predicted_acc = predicted_acc.reshape(B, batch_num_balls, 2)
            current_position = initial_state[:, :, 0:2]
            current_velocity = initial_state[:, :, 2:4]
            predicted_velocity = current_velocity + predicted_acc

            pos = current_position.clone()
            vel = predicted_velocity.clone()
            pos[:, :, 0] *= params.simulation.width
            pos[:, :, 1] *= params.simulation.height
            vel *= params.simulation.max_velocity * 2
            next_pos = pos + (vel * 0.2)

            dens, press = _recompute_sph_batch(simulator, next_pos, vel, params, device)

            next_pos[:, :, 0] /= params.simulation.width
            next_pos[:, :, 1] /= params.simulation.height
            vel /= params.simulation.max_velocity * 2

            predicted_state = torch.cat((next_pos, vel, dens, press), dim=-1)  # (B, N, 6)
            predicted_trajectory.append(predicted_state)
            initial_state = predicted_state[:, :, :4].clone()

            wall_clock = time.perf_counter() - t_start
            list_wall_clock.append(wall_clock)
            if tt % 10 == 0:
                print(
                    f"  t={tt} | wall {wall_clock:.4f}s | "
                    f"mean {np.mean(list_wall_clock):.4f}s ± {np.std(list_wall_clock):.4f}s"
                )

        predicted_trajectory = torch.stack(predicted_trajectory, dim=1)  # (B, T, N, 6)

        for b in range(B):
            traj = trajectories[b]
            pred = predicted_trajectory[b]

            norm_target_position = traj[:, :, 0:2].reshape(traj.shape[0], -1)
            norm_target_velocity = traj[:, :, 2:4].reshape(traj.shape[0], -1)
            norm_target_density = traj[:, :, 4:5].reshape(traj.shape[0], -1)
            norm_target_pressure = traj[:, :, 5:6].reshape(traj.shape[0], -1)
            norm_predicted_position = pred[:, :, 0:2].reshape(pred.shape[0], -1)
            norm_predicted_velocity = pred[:, :, 2:4].reshape(pred.shape[0], -1)
            norm_predicted_density = pred[:, :, 4:5].reshape(pred.shape[0], -1)
            norm_predicted_pressure = pred[:, :, 5:6].reshape(pred.shape[0], -1)

            norm_list_loss_position.append(
                loss_fn(norm_predicted_position, norm_target_position).item()
            )
            norm_list_loss_velocity.append(
                loss_fn(norm_predicted_velocity, norm_target_velocity).item()
            )
            norm_list_loss_density.append(
                loss_fn(norm_predicted_density, norm_target_density).item()
            )
            norm_list_loss_pressure.append(
                loss_fn(norm_predicted_pressure, norm_target_pressure).item()
            )

            traj_dn = denormalize_sph_trajectory(traj, params)
            pred_dn = denormalize_sph_trajectory(pred, params)

            list_loss_position.append(
                loss_fn(pred_dn[:, :, 0:2], traj_dn[:, :, 0:2]).item()
            )
            list_loss_velocity.append(
                loss_fn(pred_dn[:, :, 2:4], traj_dn[:, :, 2:4]).item()
            )
            list_loss_density.append(
                loss_fn(pred_dn[:, :, 4:5], traj_dn[:, :, 4:5]).item()
            )
            list_loss_pressure.append(
                loss_fn(pred_dn[:, :, 5:6], traj_dn[:, :, 5:6]).item()
            )

            with open("comp_physics/out/bb_sph_position.csv", "a") as f:
                for iii in range(norm_predicted_position.shape[0]):
                    item = loss_fn(
                        norm_predicted_position[iii, :], norm_target_position[iii, :]
                    ).item()
                    f.write("%s," % item)
                f.write("\n")
            with open("comp_physics/out/bb_sph_velocity.csv", "a") as f:
                for iii in range(norm_predicted_velocity.shape[0]):
                    item = loss_fn(
                        norm_predicted_velocity[iii, :], norm_target_velocity[iii, :]
                    ).item()
                    f.write("%s," % item)
                f.write("\n")
            with open("comp_physics/out/bb_sph_density.csv", "a") as f:
                for iii in range(norm_predicted_density.shape[0]):
                    item = loss_fn(
                        norm_predicted_density[iii, :], norm_target_density[iii, :]
                    ).item()
                    f.write("%s," % item)
                f.write("\n")
            with open("comp_physics/out/bb_sph_pressure.csv", "a") as f:
                for iii in range(norm_predicted_pressure.shape[0]):
                    item = loss_fn(
                        norm_predicted_pressure[iii, :], norm_target_pressure[iii, :]
                    ).item()
                    f.write("%s," % item)
                f.write("\n")

            momentum_dict = momentum_eval(
                vel_pred=pred_dn[:, :, 2:4].detach().cpu().numpy()[None],
                vel_true=traj_dn[:, :, 2:4].detach().cpu().numpy()[None],
                masses=np.full((batch_num_balls,), simulator.mass, dtype=np.float64),
            )
            for k, v in momentum_dict["metrics"][0].items():
                if k == "slopes_per_traj":
                    v = v.mean(axis=0)
                if type(v) in [float, np.float64]:
                    momentum_metrics[k].append(v)
                elif type(v) == np.ndarray:
                    momentum_metrics[k].append(v.tolist())

            if do_plot:
                eval_idx = batch_start + b
                traj_dir = os.path.join(
                    plot_root,
                    f"eval_{eval_idx:04d}_n{batch_num_balls}",
                )
                parts = []
                if save_gt:
                    parts.append("gt")
                if save_pred:
                    parts.append("pred")
                print(
                    f"  plotting eval {eval_idx + 1}/{num_eval} "
                    f"→ {traj_dir} ({' + '.join(parts)})",
                    flush=True,
                )
                if save_gt:
                    simulator.visualize_trajectory(
                        traj_dn.detach().cpu().numpy(),
                        out_dir=os.path.join(traj_dir, "gt"),
                        **plot_kwargs,
                    )
                if save_pred:
                    simulator.visualize_trajectory(
                        pred_dn.detach().cpu().numpy(),
                        out_dir=os.path.join(traj_dir, "pred"),
                        **plot_kwargs,
                    )

        print(
            "Average MSE position",
            np.mean(list_loss_position), "±", np.std(list_loss_position),
        )
        print(
            "Average MSE velocity",
            np.mean(list_loss_velocity), "±", np.std(list_loss_velocity),
        )
        print(
            "Average MSE density",
            np.mean(list_loss_density), "±", np.std(list_loss_density),
        )
        print(
            "Average MSE pressure",
            np.mean(list_loss_pressure), "±", np.std(list_loss_pressure),
        )
        print(
            "Average Normalized MSE position",
            np.mean(norm_list_loss_position), "±", np.std(norm_list_loss_position),
        )
        print(
            "Average Normalized MSE velocity",
            np.mean(norm_list_loss_velocity), "±", np.std(norm_list_loss_velocity),
        )
        print(
            "Average Normalized MSE density",
            np.mean(norm_list_loss_density), "±", np.std(norm_list_loss_density),
        )
        print(
            "Average Normalized MSE pressure",
            np.mean(norm_list_loss_pressure), "±", np.std(norm_list_loss_pressure),
        )
        print(
            "Average wall clock per timestep",
            len(list_wall_clock),
            np.mean(list_wall_clock), "±", np.std(list_wall_clock),
        )

        for k, v in momentum_metrics.items():
            if type(v[0]) in [float, np.float64]:
                print(f"{k}: {np.mean(v)} ± {np.std(v)}")
            elif type(v[0]) == list:
                for i in range(len(v[0])):
                    vi = [vv[i] for vv in v]
                    print(f"    {k}_{i}: {np.mean(vi)} ± {np.std(vi)}")


if __name__ == "__main__":
    experiment()
