import os
import random
import time
from collections import defaultdict

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from comp_physics.data.bouncing_ball import (
    BouncingBallsSimulator,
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
    model_num_balls,
    momentum_eval,
    parse_num_balls_spec,
    plot_enabled,
    resolve_plot_root,
    sample_num_balls,
    visualize_kwargs_from_config,
)
from comp_physics.sampling import p_sample_loop, pyg_particle_sampling
from comp_physics.models_bb import CPM_TYPES, GNN_TYPES, build_bb_model

options = {
    "learn_sigma": False,
    "noise_schedule": "linear",
}


@hydra.main(version_base=None, config_path="./configs", config_name="bouncing_ball_eval")
def experiment(params: DictConfig):
    device = params.device

    if not params.get("pk_path"):
        raise ValueError(
            "Set pk_path to a trained checkpoint, e.g. "
            "pk_path=comp_physics/pk/bouncing__diffusion_CPM_sum.pk"
        )

    diffusion = Sampler_create_gaussian_diffusion(
        steps=params.num_steps,
        learn_sigma=options['learn_sigma'],
        noise_schedule=options['noise_schedule'],
        timestep_respacing=str(params.num_steps),
    )

    random.seed(params.seed)
    np.random.seed(params.seed)
    torch.manual_seed(params.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(params.seed)

    simulator = BouncingBallsSimulator(
        width=params.simulation.width,
        height=params.simulation.height,
        min_velocity=params.simulation.min_velocity,
        max_velocity=params.simulation.max_velocity,
        dt=0.2,
        ball_radius=params.simulation.ball_radius,
    )

    print("Generating bouncing-ball trajectories for evaluation...")
    num_balls_spec = params.simulation.num_balls
    num_balls_lo, num_balls_hi = parse_num_balls_spec(num_balls_spec)
    num_balls = model_num_balls(num_balls_spec)
    if num_balls_lo == num_balls_hi:
        print(f"num_balls fixed at {num_balls_lo}")
    else:
        print(f"num_balls sampled per rollout from [{num_balls_lo}, {num_balls_hi}]")

    model = build_bb_model(params, diffusion, num_balls)
    model.load_state_dict(torch.load(params.pk_path, map_location=device))
    model.to(device)
    model.eval()

    la_steps = 20
    la_step_sizes = diffusion.betas * 2
    num_steps = 100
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
    if sampler_type == 'ULA':
        sampler = AnnealedULASampler(num_steps, la_steps, la_step_sizes, gradient_function)
    elif sampler_type == 'MALA':
        sampler = AnnealedMALASampler(num_steps, la_steps, la_step_sizes, energy_function)
    elif sampler_type == 'UHMC':
        sampler = AnnealedUHASampler(
            num_steps, ha_steps, ha_step_sizes, damping_coeff,
            mass_diag_sqrt, num_leapfrog_steps, gradient_function,
        )
    elif sampler_type == 'HMC':
        sampler = AnnealedCHASampler(
            num_steps, ha_steps, ha_step_sizes, damping_coeff,
            mass_diag_sqrt, num_leapfrog_steps, energy_function,
        )

    list_loss_position = []
    list_loss_velocity = []
    norm_list_loss_position = []
    norm_list_loss_velocity = []
    list_wall_clock = []
    momentum_metrics = defaultdict(list)
    loss_fn = torch.nn.MSELoss()

    num_eval = int(params.get("num_eval", 30))
    num_timesteps = int(params.get("num_timesteps", 60))
    os.makedirs('comp_physics/out', exist_ok=True)
    do_plot = plot_enabled(params)
    plot_kwargs = visualize_kwargs_from_config(params)
    save_gt = bool(params.plot.get("save_gt", True)) if do_plot else False
    save_pred = bool(params.plot.get("save_pred", True)) if do_plot else False
    plot_root = resolve_plot_root(params) if do_plot else None
    if do_plot:
        os.makedirs(plot_root, exist_ok=True)
        print(f"Plotting enabled → {plot_root}")

    for test in range(num_eval):
        t_annealed = torch.zeros(1, device=device, dtype=torch.long)

        num_balls = sample_num_balls(num_balls_spec)
        if hasattr(model, 'num_balls'):
            model.num_balls = num_balls
        if hasattr(model, 'net') and hasattr(model.net, 'num_balls'):
            model.net.num_balls = num_balls

        trajectory = simulator.simulate_trajectory(num_balls=num_balls, num_timesteps=num_timesteps)
        if do_plot and save_gt:
            traj_dir = os.path.join(plot_root, f"eval_{test:04d}_n{num_balls}", "gt")
            print(f"  plotting gt eval {test + 1}/{num_eval} → {traj_dir}", flush=True)
            simulator.visualize_trajectory(
                trajectory,
                out_dir=traj_dir,
                **plot_kwargs,
            )

        trajectory = torch.tensor(trajectory, device=device, dtype=torch.float32)
        trajectory[:, :, 2:] /= (params.simulation.max_velocity * 2)
        trajectory[:, :, 0] /= params.simulation.width
        trajectory[:, :, 1] /= params.simulation.height

        initial_state = trajectory[0:1, :, :].clone().reshape(1, -1)
        predicted_trajectory = [trajectory[0].clone()]

        for tt in range(trajectory.shape[0] - 1):
            print(tt)
            t_start = time.perf_counter()
            initial_state_gnn = initial_state.clone().reshape(1, num_balls, 4)
            data_list = create_data_objects(initial_state_gnn, params.model.distance_threshold, None)
            batch = batch_data_objects(data_list)

            if params.model.type in CPM_TYPES:
                if params.sampling in ['reverse_diffusion', 'ULA', 'MALA', 'UHMC', 'HMC']:
                    predicted_acc = p_sample_loop(
                        diffusion,
                        sampler=sampler,
                        model=model,
                        shape=(1, num_balls * 2),
                        annealed_timestep=t_annealed,
                        model_kwargs={'x_initial': batch},
                        device=torch.device(device),
                    )
                elif params.sampling == 'gd':
                    predicted_acc = pyg_particle_sampling(
                        batch,
                        diffusion,
                        sampler=None,
                        clip_denoised=True,
                        model=model,
                        shape=(1, num_balls * 2),
                        annealed_timestep=t_annealed,
                        gd_num_particles=params.gd_num_particles,
                        model_kwargs={},
                        device=torch.device(device),
                        steps=params.gd_steps,
                    )
                else:
                    raise ValueError(f"Unknown sampling method: {params.sampling}")

            elif params.model.type in GNN_TYPES:
                predicted_acc = model(batch)
            else:
                raise ValueError(f"Unknown model type: {params.model.type}")

            current_position = initial_state.reshape(1, num_balls, 4)[0, :, 0:2]
            current_velocity = initial_state.reshape(1, num_balls, 4)[0, :, 2:4]
            predicted_acc = predicted_acc.reshape(1, num_balls, 2)[0]
            predicted_velocity = current_velocity + predicted_acc

            current_position = current_position.clone()
            predicted_velocity = predicted_velocity.clone()
            current_position[:, 0] *= params.simulation.width
            current_position[:, 1] *= params.simulation.height
            predicted_velocity[:, 0:2] *= (params.simulation.max_velocity * 2)
            predicted_position = current_position + (predicted_velocity * 0.2)

            predicted_position = predicted_position.clone()
            predicted_position[:, 0] /= params.simulation.width
            predicted_position[:, 1] /= params.simulation.height
            predicted_velocity[:, 0:2] /= (params.simulation.max_velocity * 2)

            predicted_state = torch.cat((predicted_position, predicted_velocity), dim=1)
            predicted_trajectory.append(predicted_state)
            initial_state = predicted_state.reshape(1, -1).clone()

            wall_clock = time.perf_counter() - t_start
            list_wall_clock.append(wall_clock)

        predicted_trajectory = torch.stack(predicted_trajectory, dim=0)

        norm_target_position = trajectory[:, :, 0:2].reshape(trajectory.shape[0], -1)
        norm_target_velocity = trajectory[:, :, 2:4].reshape(trajectory.shape[0], -1)
        norm_predicted_position = predicted_trajectory[:, :, 0:2].reshape(predicted_trajectory.shape[0], -1)
        norm_predicted_velocity = predicted_trajectory[:, :, 2:4].reshape(predicted_trajectory.shape[0], -1)

        norm_list_loss_position.append(loss_fn(norm_predicted_position, norm_target_position).item())
        norm_list_loss_velocity.append(loss_fn(norm_predicted_velocity, norm_target_velocity).item())

        trajectory[:, :, 0] *= params.simulation.width
        trajectory[:, :, 1] *= params.simulation.height
        trajectory[:, :, 2:] *= (params.simulation.max_velocity * 2)
        predicted_trajectory[:, :, 0] *= params.simulation.width
        predicted_trajectory[:, :, 1] *= params.simulation.height
        predicted_trajectory[:, :, 2:] *= (params.simulation.max_velocity * 2)

        predicted_position = predicted_trajectory[:, :, 0:2].clone()
        predicted_velocity = predicted_trajectory[:, :, 2:4].clone()
        target_position = trajectory[:, :, 0:2].clone()
        target_velocity = trajectory[:, :, 2:4].clone()

        list_loss_position.append(loss_fn(predicted_position, target_position).item())
        list_loss_velocity.append(loss_fn(predicted_velocity, target_velocity).item())

        print("Average MSE position", np.mean(list_loss_position))
        print("Average MSE position std", np.std(list_loss_position))
        print("Average MSE velocity", np.mean(list_loss_velocity))
        print("Average MSE velocity std", np.std(list_loss_velocity))
        print("Average Normalized MSE position", np.mean(norm_list_loss_position))
        print("Average Normalized MSE position std", np.std(norm_list_loss_position))
        print("Average Normalized MSE velocity", np.mean(norm_list_loss_velocity))
        print("Average Normalized MSE velocity std", np.std(norm_list_loss_velocity))
        print("Average wall clock per timestep", len(list_wall_clock), np.mean(list_wall_clock))
        print("Average wall clock per timestep std", len(list_wall_clock), np.std(list_wall_clock))

        with open('comp_physics/out/bb_position.csv', 'a') as f:
            for iii in range(norm_predicted_position.shape[0]):
                item = loss_fn(norm_predicted_position[iii, :], norm_target_position[iii, :]).item()
                f.write("%s," % item)
            f.write("\n")
        with open('comp_physics/out/bb_velocity.csv', 'a') as f:
            for iii in range(norm_predicted_velocity.shape[0]):
                item = loss_fn(norm_predicted_velocity[iii, :], norm_target_velocity[iii, :]).item()
                f.write("%s," % item)
            f.write("\n")

        momentum_dict = momentum_eval(
            vel_pred=predicted_velocity.detach().cpu().numpy()[None],
            vel_true=target_velocity.detach().cpu().numpy()[None],
            masses=np.ones((num_balls,), dtype=np.float64),
        )
        for k, v in momentum_dict['metrics'][0].items():
            if k == 'slopes_per_traj':
                v = v.mean(axis=0)
            if type(v) in [float, np.float64]:
                momentum_metrics[k].append(v)
            elif type(v) == np.ndarray:
                momentum_metrics[k].append(v.tolist())

        for k, v in momentum_metrics.items():
            if type(v[0]) in [float, np.float64]:
                print(f"{k}: {np.mean(v)} ± {np.std(v)}")
            elif type(v[0]) == list:
                for i in range(len(v[0])):
                    vi = [vv[i] for vv in v]
                    print(f"    {k}_{i}: {np.mean(vi)} ± {np.std(vi)}")

        if do_plot and save_pred:
            pred_dir = os.path.join(plot_root, f"eval_{test:04d}_n{num_balls}", "pred")
            print(f"  plotting pred eval {test + 1}/{num_eval} → {pred_dir}", flush=True)
            simulator.visualize_trajectory(
                predicted_trajectory.detach().cpu().numpy(),
                out_dir=pred_dir,
                **plot_kwargs,
            )


if __name__ == "__main__":
    experiment()
