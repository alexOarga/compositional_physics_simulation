import torch
import hydra
import numpy as np
from omegaconf import DictConfig
from torch.optim import AdamW
from torch_geometric.loader import DataLoader

from comp_physics.schedulers import get_scheduler
from comp_physics.data.bouncing_ball_mag import (
    BouncingBallMagDatasetWrapper,
    BouncingBallsMagSimulator,
    InMemoryBouncingBallMagPyGDatasetWrapper,
)
from comp_physics.diffusion.composable_diffusion.model_creation import (
    Sampler_create_gaussian_diffusion,
)
from comp_physics.models_mag import build_mag_model

# Diffusion options
options = {
    "learn_sigma": False,
    "noise_schedule": "linear",
}


@hydra.main(version_base=None, config_path="./configs", config_name="bouncing_ball_mag")
def experiment(params: DictConfig):
    device = params.device

    # set numpy and torch seed to params.seed
    np.random.seed(params.seed)
    torch.manual_seed(params.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(params.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    diffusion = Sampler_create_gaussian_diffusion(
        steps=params.num_steps,
        learn_sigma=options['learn_sigma'],
        noise_schedule=options['noise_schedule'],
        timestep_respacing=str(params.num_steps),
    )

    # Initialize bouncing-ball simulator with magnetic dipoles
    sim_cfg = params.simulation
    simulator = BouncingBallsMagSimulator(
        width=sim_cfg.width,
        height=sim_cfg.height,
        min_velocity=sim_cfg.min_velocity,
        max_velocity=sim_cfg.max_velocity,
        dt=0.2,  # 10 timesteps ≈ 1 second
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

    # Generate a single trajectory for visualization
    print("Generating single trajectory for visualization...")
    trajectory = simulator.simulate_trajectory(num_balls=4, num_timesteps=60)
    simulator.visualize_trajectory(trajectory, radius=0.4, save_path="mag_train_preview")

    # Generate windows from this trajectory
    windows = simulator.generate_windows(trajectory, window_size=3)
    print(f"Generated {len(windows)} windows from single trajectory")
    print(f"Each window shape: {windows[0].shape}")  # Should be (3, 4, 6)
    print(
        f"theta range: {trajectory[:, :, 4].min():.3f} - {trajectory[:, :, 4].max():.3f}"
    )
    print(
        f"omega range: {trajectory[:, :, 5].min():.3f} - {trajectory[:, :, 5].max():.3f}"
    )

    # Generate a small dataset (you can increase this to thousands)
    print("\nGenerating dataset...")
    num_balls = 4  # Number of balls in the simulation
    if params.pregenerated_dataset is None:
        dataset = simulator.generate_dataset(
            num_trajectories=30000,
            num_balls=num_balls,
            num_timesteps=60,
            window_size=2,
        )

        print(f"Total dataset size: {len(dataset)} windows")
        simulator.save_dataset(dataset, "comp_physics/pk/bouncing_balls_mag_dataset.npy")
        loaded_dataset = np.load("comp_physics/pk/bouncing_balls_mag_dataset.npy")
        print(f"Generated dataset shape: {loaded_dataset.shape}")
    else:
        print(f"Loading pre-generated dataset from {params.pregenerated_dataset}")
        loaded_dataset = np.load(params.pregenerated_dataset)

    train_dataset = loaded_dataset[0:int(len(loaded_dataset) * 0.9)]
    valid_dataset = loaded_dataset[int(len(loaded_dataset) * 0.9):]
    loaded_dataset = None  # free memory
    train_dataset = BouncingBallMagDatasetWrapper(
        train_dataset,
        max_velocity=sim_cfg.max_velocity,
        width=sim_cfg.width,
        height=sim_cfg.height,
        max_omega=sim_cfg.max_omega,
    )
    valid_dataset = BouncingBallMagDatasetWrapper(
        valid_dataset,
        max_velocity=sim_cfg.max_velocity,
        width=sim_cfg.width,
        height=sim_cfg.height,
        max_omega=sim_cfg.max_omega,
    )

    # Node features [x, y, vx, vy, θ, ω]; target [Δvx, Δvy, Δθ, Δω]
    train_dataset = InMemoryBouncingBallMagPyGDatasetWrapper(
        train_dataset,
        params.model.distance_threshold,
        include_orientation=True,
        predict_orientation=True,
    )
    valid_dataset = InMemoryBouncingBallMagPyGDatasetWrapper(
        valid_dataset,
        params.model.distance_threshold,
        include_orientation=True,
        predict_orientation=True,
    )

    print("Train dataset size:", len(train_dataset))
    print("Valid dataset size:", len(valid_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=params.batch_size,
        shuffle=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=params.batch_size,
        shuffle=False,
    )

    model = build_mag_model(params, diffusion, num_balls)
    model.to(device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=params.optimizer.lr)
    scheduler = get_scheduler(optimizer, params)

    # Output path
    name = f'{params.output_folder}/bouncing_mag_'
    if params.diffusion:
        name += '_diffusion'
    if params.contrastive:
        name += '_contrastive'
    name += '_' + params.model.type
    name += '_' + params.model.aggr
    output_pk = name + '.pk'

    # Load pretrained if a checkpoint path is set
    if params.get("pretrained"):
        print("Loading model from: ", params.pretrained)
        model.load_state_dict(torch.load(params.pretrained, map_location=device))

    def run_epoch(model, loader, optimizer, device, diffusion, params, is_train=True):
        mode = "Train" if is_train else "Valid"
        if is_train:
            model.train()
        else:
            model.eval()

        loss_sum, loss_sum_mse, loss_sum_energy, count = 0.0, 0.0, 0.0, 0

        with torch.set_grad_enabled(is_train):
            for ii, batch in enumerate(loader):

                batch = batch.to(device)

                # assert that batch is undirected
                assert batch.is_undirected(), "Batch graph is not undirected"

                num_batches = batch.num_graphs
                timesteps = torch.randint(0, len(diffusion.betas) - 1, (num_batches,), device=device)

                if params.model.type == 'GNS':
                    loss_mse, loss_energy = model.graph_loss(batch)
                elif params.model.type == 'NPE':
                    loss_mse, loss_energy = model.loss(
                        batch.y.float(),
                        timesteps[batch.batch],
                        None,
                        x_initial=batch,
                        x_0_neg=batch.neg_y.float()
                    )
                else:
                    loss_mse, loss_energy = model.graph_loss(
                        batch.y.float(),
                        timesteps[batch.batch],
                        None,
                        x_initial=batch,
                        x_0_neg=batch.neg_y.float()
                    )

                loss = 0.0
                if params.diffusion:
                    loss += loss_mse
                if params.contrastive:
                    loss += loss_energy * params.contrastive_loss_scale

                if is_train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                loss_sum += loss.item()
                loss_sum_mse += loss_mse.item()
                loss_sum_energy += loss_energy.item() * params.contrastive_loss_scale
                count += 1

                print(ii, "out of", len(loader), f"{mode} Loss: {loss.item():.4f}, MSE: {loss_mse.item():.4f}, Energy: {loss_energy.item():.8f}", end='\r')

        avg_loss = loss_sum / count
        avg_mse = loss_sum_mse / count
        avg_energy = loss_sum_energy / count

        print(f"{mode} epoch: {epoch}, Loss: {avg_loss:.4f}, MSE: {avg_mse:.4f}, Energy: {avg_energy:.8f}")
        return avg_loss


    # --- Main training loop ---

    best_val_loss = float('inf')

    for epoch in range(params.epochs):
        print(epoch)
        run_epoch(model, train_loader, optimizer, device, diffusion, params, is_train=True)
        scheduler.step(epoch)

        val_loss = run_epoch(model, valid_loader, optimizer, device, diffusion, params, is_train=False)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"New best model at epoch {epoch}, saving...")
            torch.save(model.state_dict(), output_pk)

if __name__ == "__main__":
    experiment()
