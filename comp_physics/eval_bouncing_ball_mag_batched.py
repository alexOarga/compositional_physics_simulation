"""Batched magnetic bouncing-ball evaluation (multiple rollouts per forward pass)."""

import os
import random
import time
from collections import defaultdict

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from comp_physics.data.bouncing_ball_mag import (
    BouncingBallsMagSimulator,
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
    circular_mse,
    circular_mse_unit,
    denormalize_mag_trajectory,
    model_num_balls,
    momentum_eval,
    normalize_mag_trajectory,
    parse_num_balls_spec,
    plot_enabled,
    resolve_plot_root,
    sample_num_balls,
    visualize_kwargs_from_config,
)
from comp_physics.models_mag import CPM_TYPES, GNN_TYPES, OUT_DIM, STATE_DIM, build_mag_model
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


@hydra.main(version_base=None, config_path="./configs", config_name="bouncing_ball_mag_eval")
def experiment(params: DictConfig):
    device = params.device

    if not params.get("pk_path"):
        raise ValueError(
            "Set pk_path to a trained checkpoint, e.g. "
            "pk_path=comp_physics/pk/bouncing_mag__diffusion_CPM-magnetic_sum.pk"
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

    sim_cfg = params.simulation
    simulator = BouncingBallsMagSimulator(
        width=sim_cfg.width,
        height=sim_cfg.height,
        min_velocity=sim_cfg.min_velocity,
        max_velocity=sim_cfg.max_velocity,
        dt=0.2,
        ball_radius=sim_cfg.ball_radius,
        kappa=sim_cfg.kappa,
        B_ext=tuple(sim_cfg.B_ext),
        moment_min=sim_cfg.moment_min,
        moment_max=sim_cfg.moment_max,
        mass=sim_cfg.mass,
        inertia=sim_cfg.inertia,
        soft_core=sim_cfg.soft_core,
        apply_magnetic_forces=sim_cfg.apply_magnetic_forces,
        angular_damping=sim_cfg.angular_damping,
        elastic_collisions=sim_cfg.elastic_collisions,
    )

    num_balls_spec = sim_cfg.num_balls
    num_balls_lo, num_balls_hi = parse_num_balls_spec(num_balls_spec)
    ctor_num_balls = model_num_balls(num_balls_spec)
    eval_batch_size = int(params.get("eval_batch_size", 8))
    num_eval = int(params.get("num_eval", 30))
    num_timesteps = int(params.get("num_timesteps", 60))
    width = sim_cfg.width
    height = sim_cfg.height
    vel_scale = sim_cfg.max_velocity * 2
    dt = 0.2

    model = build_mag_model(params, diffusion, ctor_num_balls)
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
    list_loss_theta = []
    list_loss_omega = []
    norm_list_loss_position = []
    norm_list_loss_velocity = []
    norm_list_loss_theta = []
    norm_list_loss_omega = []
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
        f"Batched mag eval: num_eval={num_eval}, eval_batch_size={eval_batch_size}, "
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
            trajectories.append(normalize_mag_trajectory(traj, params))
        trajectories = torch.stack(trajectories, dim=0)  # (B, T, N, 6)

        initial_state = trajectories[:, 0].clone()  # (B, N, 6)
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
                    predicted_delta = p_sample_loop(
                        diffusion,
                        sampler=sampler,
                        model=model,
                        shape=(B, batch_num_balls * OUT_DIM),
                        annealed_timestep=t_annealed,
                        model_kwargs={"x_initial": batch},
                        device=torch.device(device),
                    )
                elif params.sampling == "gd":
                    predicted_delta = batched_pyg_particle_sampling(
                        data_list,
                        diffusion,
                        sampler=None,
                        clip_denoised=True,
                        model=model,
                        shape=(1, batch_num_balls * OUT_DIM),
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
                predicted_delta = model(batch)
                predicted_delta = predicted_delta.reshape(B, batch_num_balls * OUT_DIM)
            else:
                raise ValueError(f"Unknown model type: {params.model.type}")

            predicted_delta = predicted_delta.reshape(B, batch_num_balls, OUT_DIM)
            current_position = initial_state[:, :, 0:2]
            current_velocity = initial_state[:, :, 2:4]
            current_theta = initial_state[:, :, 4:5]
            current_omega = initial_state[:, :, 5:6]

            predicted_velocity = current_velocity + predicted_delta[:, :, 0:2]
            predicted_theta = (current_theta + predicted_delta[:, :, 2:3]) % 1.0
            predicted_omega = current_omega + predicted_delta[:, :, 3:4]

            pos = current_position.clone()
            vel = predicted_velocity.clone()
            pos[:, :, 0] *= width
            pos[:, :, 1] *= height
            vel *= vel_scale
            next_pos = pos + (vel * dt)

            next_pos[:, :, 0] /= width
            next_pos[:, :, 1] /= height

            predicted_state = torch.cat(
                (next_pos, predicted_velocity, predicted_theta, predicted_omega),
                dim=-1,
            )  # (B, N, 6)
            predicted_trajectory.append(predicted_state)
            initial_state = predicted_state.clone()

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
            norm_target_theta = traj[:, :, 4:5].reshape(traj.shape[0], -1)
            norm_target_omega = traj[:, :, 5:6].reshape(traj.shape[0], -1)
            norm_predicted_position = pred[:, :, 0:2].reshape(pred.shape[0], -1)
            norm_predicted_velocity = pred[:, :, 2:4].reshape(pred.shape[0], -1)
            norm_predicted_theta = pred[:, :, 4:5].reshape(pred.shape[0], -1)
            norm_predicted_omega = pred[:, :, 5:6].reshape(pred.shape[0], -1)

            norm_list_loss_position.append(
                loss_fn(norm_predicted_position, norm_target_position).item()
            )
            norm_list_loss_velocity.append(
                loss_fn(norm_predicted_velocity, norm_target_velocity).item()
            )
            norm_list_loss_theta.append(circular_mse_unit(
                norm_predicted_theta.detach().cpu().numpy(),
                norm_target_theta.detach().cpu().numpy(),
            ))
            norm_list_loss_omega.append(
                loss_fn(norm_predicted_omega, norm_target_omega).item()
            )

            traj_dn = denormalize_mag_trajectory(traj, params)
            pred_dn = denormalize_mag_trajectory(pred, params)

            list_loss_position.append(
                loss_fn(pred_dn[:, :, 0:2], traj_dn[:, :, 0:2]).item()
            )
            list_loss_velocity.append(
                loss_fn(pred_dn[:, :, 2:4], traj_dn[:, :, 2:4]).item()
            )
            list_loss_theta.append(circular_mse(
                pred_dn[:, :, 4:5].detach().cpu().numpy(),
                traj_dn[:, :, 4:5].detach().cpu().numpy(),
            ))
            list_loss_omega.append(
                loss_fn(pred_dn[:, :, 5:6], traj_dn[:, :, 5:6]).item()
            )

            with open("comp_physics/out/bb_mag_position.csv", "a") as f:
                for iii in range(norm_predicted_position.shape[0]):
                    item = loss_fn(
                        norm_predicted_position[iii, :], norm_target_position[iii, :]
                    ).item()
                    f.write("%s," % item)
                f.write("\n")
            with open("comp_physics/out/bb_mag_velocity.csv", "a") as f:
                for iii in range(norm_predicted_velocity.shape[0]):
                    item = loss_fn(
                        norm_predicted_velocity[iii, :], norm_target_velocity[iii, :]
                    ).item()
                    f.write("%s," % item)
                f.write("\n")
            with open("comp_physics/out/bb_mag_theta.csv", "a") as f:
                for iii in range(norm_predicted_theta.shape[0]):
                    item = circular_mse_unit(
                        norm_predicted_theta[iii].detach().cpu().numpy(),
                        norm_target_theta[iii].detach().cpu().numpy(),
                    )
                    f.write("%s," % item)
                f.write("\n")
            with open("comp_physics/out/bb_mag_omega.csv", "a") as f:
                for iii in range(norm_predicted_omega.shape[0]):
                    item = loss_fn(
                        norm_predicted_omega[iii, :], norm_target_omega[iii, :]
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
            "Average MSE theta (circular)",
            np.mean(list_loss_theta), "±", np.std(list_loss_theta),
        )
        print(
            "Average MSE omega",
            np.mean(list_loss_omega), "±", np.std(list_loss_omega),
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
            "Average Normalized MSE theta",
            np.mean(norm_list_loss_theta), "±", np.std(norm_list_loss_theta),
        )
        print(
            "Average Normalized MSE omega",
            np.mean(norm_list_loss_omega), "±", np.std(norm_list_loss_omega),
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
