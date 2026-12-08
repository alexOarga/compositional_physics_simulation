import json
from turtle import shape
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
from torch.utils.data import Dataset

import torch_geometric
from torch_geometric.nn import MessagePassing
from torch_geometric.data import Data, Batch, InMemoryDataset
from torch_geometric.utils import add_self_loops, remove_self_loops
from torch_geometric.nn.inits import reset
from typing import List, Optional
import torch.nn.functional as F


class BouncingBallsSimulator:
    def __init__(self, 
                 width: int = 800, 
                 height: int = 600, 
                 min_velocity: float = 10.0,
                 max_velocity: float = 60.0,
                 dt: float = 0.1,  # 10 timesteps ≈ 1 second
                 ball_radius: float = 60.0):
        """
        Initialize the bouncing balls simulator.
        
        Args:
            width: Scenario width in pixels
            height: Scenario height in pixels
            max_velocity: Maximum velocity in pixels/second
            dt: Time step in seconds
            ball_radius: Radius of balls in pixels
        """
        self.width = width
        self.height = height
        self.min_velocity = min_velocity
        self.max_velocity = max_velocity
        self.dt = dt
        self.ball_radius = ball_radius
        
    def generate_random_ball(self, existing_balls: List[Dict] = None) -> Dict:
        """Generate a ball with random initial position and velocity, avoiding intersections."""
        if existing_balls is None:
            existing_balls = []
        
        max_attempts = 100
        for attempt in range(max_attempts):
            # Random position (ensuring ball stays within bounds)
            x = np.random.uniform(self.ball_radius, self.width - self.ball_radius)
            y = np.random.uniform(self.ball_radius, self.height - self.ball_radius)
            
            # Check if this position intersects with any existing ball
            valid_position = True
            for existing_ball in existing_balls:
                dx = x - existing_ball['x']
                dy = y - existing_ball['y']
                distance = np.sqrt(dx**2 + dy**2)
                
                # Check if balls would overlap (distance < 2 * radius)
                # Add small buffer to ensure clean separation
                min_distance = 2 * self.ball_radius + 5  # 5 pixel buffer
                if distance < min_distance:
                    valid_position = False
                    break
            
            if valid_position:
                # Random velocity (magnitude up to max_velocity)
                angle = np.random.uniform(0, 2 * np.pi)
                speed = np.random.uniform(self.min_velocity, self.max_velocity)  # Minimum speed to ensure movement
                speed = max(speed, 0.0)  # This is just to allow zero speed also
                vx = speed * np.cos(angle)
                vy = speed * np.sin(angle)
                
                return {
                    'x': x,
                    'y': y,
                    'vx': vx,
                    'vy': vy
                }
        
        # If we couldn't find a valid position after max_attempts, 
        # place balls in a grid pattern as fallback
        print(f"Warning: Could not find non-intersecting random position after {max_attempts} attempts. Using grid placement.")
        return self._generate_grid_ball(len(existing_balls))
    
    def _generate_grid_ball(self, ball_index: int) -> Dict:
        """Generate a ball in a grid pattern as fallback when random placement fails."""
        # Simple grid pattern for fallback
        cols = int(np.ceil(np.sqrt(ball_index + 1)))
        rows = int(np.ceil((ball_index + 1) / cols))
        
        col = ball_index % cols
        row = ball_index // cols
        
        # Calculate grid spacing
        x_spacing = (self.width - 2 * self.ball_radius) / max(1, cols - 1) if cols > 1 else 0
        y_spacing = (self.height - 2 * self.ball_radius) / max(1, rows - 1) if rows > 1 else 0
        
        x = self.ball_radius + col * x_spacing
        y = self.ball_radius + row * y_spacing
        
        # Random velocity
        angle = np.random.uniform(0, 2 * np.pi)
        speed = np.random.uniform(10, self.max_velocity)
        vx = speed * np.cos(angle)
        vy = speed * np.sin(angle)
        
        return {
            'x': x,
            'y': y,
            'vx': vx,
            'vy': vy
        }
    
    def simulate_trajectory(self, num_balls: int = 2, num_timesteps: int = 60, initial_balls=None) -> np.ndarray:
        """
        Simulate bouncing balls trajectory.
        
        Args:
            num_balls: Number of balls to simulate
            num_timesteps: Number of timesteps to simulate
            
        Returns:
            trajectory: Array of shape (num_timesteps, num_balls, 4) 
                       where last dimension is [x, y, vx, vy]
        """
        # Initialize balls with non-intersecting positions
        if initial_balls is None:
            balls = []
            for i in range(num_balls):
                ball = self.generate_random_ball(balls)
                balls.append(ball)
        else:
            print("using initial")
            balls = initial_balls
        
        # Initialize trajectory storage
        trajectory = np.zeros((num_timesteps, num_balls, 4))
        
        for t in range(num_timesteps):
            for i, ball in enumerate(balls):
                # Store current state
                trajectory[t, i] = [ball['x'], ball['y'], ball['vx'], ball['vy']]
                
                # Update position
                ball['x'] += ball['vx'] * self.dt
                ball['y'] += ball['vy'] * self.dt
                
                # Handle wall collisions
                if ball['x'] - self.ball_radius <= 0 or ball['x'] + self.ball_radius >= self.width:
                    ball['vx'] = -ball['vx']
                    # Ensure ball stays within bounds
                    ball['x'] = max(self.ball_radius, min(self.width - self.ball_radius, ball['x']))
                
                if ball['y'] - self.ball_radius <= 0 or ball['y'] + self.ball_radius >= self.height:
                    ball['vy'] = -ball['vy']
                    # Ensure ball stays within bounds
                    ball['y'] = max(self.ball_radius, min(self.height - self.ball_radius, ball['y']))
                
                # Handle ball-to-ball collisions (elastic collision)
                for j, other_ball in enumerate(balls):
                    if i != j:
                        dx = ball['x'] - other_ball['x']
                        dy = ball['y'] - other_ball['y']
                        distance = np.sqrt(dx**2 + dy**2)
                        
                        if distance < 2 * self.ball_radius and distance > 0:
                            # Normalize collision vector
                            nx = dx / distance
                            ny = dy / distance
                            
                            # Relative velocity
                            dvx = ball['vx'] - other_ball['vx']
                            dvy = ball['vy'] - other_ball['vy']
                            
                            # Relative velocity in collision normal direction
                            dvn = dvx * nx + dvy * ny
                            
                            # Do not resolve if velocities are separating
                            if dvn > 0:
                                continue
                            
                            # Collision impulse (assuming equal mass)
                            impulse = 2 * dvn / 2
                            
                            # Update velocities
                            ball['vx'] -= impulse * nx
                            ball['vy'] -= impulse * ny
                            other_ball['vx'] += impulse * nx
                            other_ball['vy'] += impulse * ny
                            
                            # Separate balls to prevent overlap
                            overlap = 2 * self.ball_radius - distance
                            ball['x'] += overlap * 0.5 * nx
                            ball['y'] += overlap * 0.5 * ny
                            other_ball['x'] -= overlap * 0.5 * nx
                            other_ball['y'] -= overlap * 0.5 * ny
        
        return trajectory
    
    def generate_windows(self, trajectory: np.ndarray, window_size: int = 3) -> List[np.ndarray]:
        """
        Generate sliding windows from trajectory.
        
        Args:
            trajectory: Full trajectory array
            window_size: Size of each window
            
        Returns:
            List of trajectory windows
        """
        windows = []
        num_timesteps = trajectory.shape[0]
        
        for i in range(num_timesteps - window_size + 1):
            window = trajectory[i:i + window_size]
            windows.append(window)
        
        return windows
    
    def generate_dataset(self, 
                        num_trajectories: int = 1000, 
                        num_balls: int = 2, 
                        num_timesteps: int = 60,
                        window_size: int = 3) -> List[np.ndarray]:
        """
        Generate a dataset of trajectory windows.
        
        Args:
            num_trajectories: Number of trajectories to generate
            num_balls: Number of balls per trajectory
            num_timesteps: Number of timesteps per trajectory
            window_size: Size of sliding windows
            
        Returns:
            List of all trajectory windows from all trajectories
        """
        all_windows = []
        
        for i in range(num_trajectories):
            if i % 100 == 0:
                print(f"Generating trajectory {i}/{num_trajectories}")
            
            trajectory = self.simulate_trajectory(num_balls, num_timesteps)
            windows = self.generate_windows(trajectory, window_size)
            all_windows.extend(windows)
        
        return all_windows
    
    def save_dataset(self, windows: List[np.ndarray], filename: str):
        """Save dataset to file."""
        # Convert to numpy array for easier handling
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
    ):
        """
        Trail visualization for plain bouncing balls.

        Saving modes:
          - ``out_dir``: write ``{out_dir}/frame_{t:03d}.{fmt}`` (preferred for eval)
          - ``save_path``: legacy flat path ``comp_physics/out/{save_path}_{t}.{fmt}``
        """
        import os
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
        from matplotlib.collections import PatchCollection

        _ = cmap  # unused; trails use fixed per-ball colors
        colors = [
            "#C23B22",
            "#3A3A3A",
            "#7A7A7A",
            "#BDBDBD",
        ]
        fmt = str(fmt).lstrip(".").lower()
        if isinstance(figsize, (list, tuple)):
            figsize = tuple(figsize)

        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)

        T = int(trajectory.shape[0])
        N = int(trajectory.shape[1])
        xs = trajectory[:, :, 0]
        ys = trajectory[:, :, 1]
        ball_colors = np.array([colors[i % len(colors)] for i in range(N)])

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
            c_trail = np.tile(ball_colors, t_end_clamped)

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
            ax.scatter(
                final_x,
                final_y,
                s=30,
                c=ball_colors,
                linewidths=0,
                zorder=4,
            )
            circles = [
                Circle(
                    (float(final_x[i]), float(final_y[i])),
                    self.ball_radius,
                    facecolor="none",
                    edgecolor=ball_colors[i],
                    linewidth=2.0,
                    zorder=3,
                )
                for i in range(N)
            ]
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


class BouncingBallDatasetWrapper(Dataset):
    def __init__(self, data_array, max_velocity, width, height):
        # Convert numpy array to torch tensor
        self.data = torch.from_numpy(data_array).float()  # or .long(), depending on your data type
        # divide [:, :, :, 2:] by max_velocity to normalize velocities
        self.data[:, :, :, 2:] /= (max_velocity * 2)
        # divide [:, :, :, 0] by width
        self.data[:, :, :, 0] /= width
        # divide [:, :, :, 1] by height
        self.data[:, :, :, 1] /= height

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


class InMemoeryBouncingBallPyGDatasetWrapper(Dataset):
    def __init__(self, dataset, distance_threshold):
        super().__init__()
        self.dataset = dataset
        self.distance_threshold = distance_threshold
        self.data_list = []
        print("Processing dataset...")
        for data in self.dataset:
            target = data[1, :, 2:] - data[0, :, 2:]
            initial = data[0, :, :]
            data_pyg = create_data_objects(initial.unsqueeze(0), self.distance_threshold, target.unsqueeze(0))
            data_pyg = data_pyg[0] # we only passed one batch in create_data_objects
            self.data_list.append(data_pyg)

    def __len__(self):
        return len(self.data_list)

    def generate_negative(self, data, std=1e-3):
        a = data.y
        v = data.x[:, 2:]
        x = data.x[:, :2]
        a_neg = a.clone()

        #choices = ['gaussian', 'axis_gaussian', 'sign_flip', 'overshoot', 'energy_increase']
        choices = ['gaussian']
        choice = np.random.choice(choices)

        if choice == 'gaussian':
            noise = np.random.normal(0, std, size=a.shape)
            a_neg = a_neg + noise
        elif choice == 'axis_gaussian':
            axis = np.random.choice([0, 1])
            noise = np.random.normal(0, std)
            if axis == 0:
                a_neg[:, 0] += noise
            else:
                a_neg[:, 1] += noise
        elif choice == 'sign_flip':
            flip_mask = np.random.choice([1, -1], size=a.shape)
            a_neg = a_neg * flip_mask
        elif choice == 'overshoot':
            overshoot_factor = 1 + noise_scale * np.random.rand()
            a_neg = a_neg * overshoot_factor
        elif choice == 'energy_increase':
            if np.linalg.norm(a) > 1e-6:
                random_scale = np.random.normal(0, std) * 1.0
                random_scale = np.abs(random_scale)
                a_neg = a_neg + (a_neg * random_scale)
            else:
                # If velocity is zero, just overshoot
                noise = np.random.normal(0, std, size=a.shape)
                a_neg = a_neg + noise

        data.neg_y = a_neg
        return data

    def __getitem__(self, idx):
        data = self.data_list[idx]
        data = self.generate_negative(data)
        return data


class BouncingBallPyGDatasetWrapper(InMemoryDataset):
    def __init__(self, dataset, root, split, distance_threshold, transform=None, pre_transform=None, force_reprocess=True):
        self.dataset = dataset
        self.split = split
        self.distance_threshold = distance_threshold
        self.force_reprocess = force_reprocess
        super().__init__(root, transform, pre_transform)

        # Load processed data
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        # Required by PyG, even if unused
        return [f'raw_{self.split}.pt']

    @property
    def processed_file_names(self):
        return [f'{self.split}_processed.pt']

    def process(self):
        data_list = []
        print("Processing dataset...")
        for data in self.dataset:
            target = data[1, :, 2:] - data[0, :, 2:]
            initial = data[0, :, :]
            data_pyg = create_data_objects(initial.unsqueeze(0), self.distance_threshold, target.unsqueeze(0))
            data_pyg = data_pyg[0] # we only passed one batch in create_data_objects
            data_list.append(data_pyg)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
        print("Done")



def create_data_objects(node_features: torch.Tensor, distance_threshold: Optional[float],
                       y: Optional[torch.Tensor] = None) -> List[Data]:

    B, N, D = node_features.size()
    
    if distance_threshold is None:
        # Fast path for all-to-all edges
        # Create edge_index once for all graphs (N^2 edges per graph)
        sources = torch.arange(N, device=node_features.device).repeat(N)
        targets = torch.arange(N, device=node_features.device).repeat_interleave(N)
        
        mask = sources != targets
        edge_index = torch.stack([sources[mask], targets[mask]], dim=0)  # [2, N*(N-1)]
        
        # Remove self-loops if desired (uncomment the lines below)
        # mask = sources != targets
        # edge_index = edge_index[:, mask]
        
        data_list = []
        for i in range(B):
            x = node_features[i]  # [num_nodes, feature_dim]
            data = Data(x=x, edge_index=edge_index.clone())
            
            if y is not None:
                data.y = y[i]  # [num_nodes, target_dim]
            
            data_list.append(data)
        
        return data_list
    
    else:
        # Original distance-based method
        # Extract positions (assuming first 2 dimensions are positions)
        positions = node_features[:, :, :2]  # (B, N, 2)
        
        # Create edges for all batches using the original vectorized method
        dist_matrices = torch.cdist(positions, positions)
        adj_matrices = (dist_matrices < distance_threshold)
        
        data_list = []
        
        for i in range(B):
            x = node_features[i]  # [num_nodes, feature_dim]
            
            # Extract edges for this batch
            sources, targets = torch.where(adj_matrices[i])
            edge_index = torch.stack([sources, targets], dim=0)  # [2, num_edges]
            
            # Create Data object with precomputed edges
            data = Data(x=x, edge_index=edge_index)
            
            if y is not None:
                data.y = y[i]  # [num_nodes, target_dim]
            
            data_list.append(data)
        
        return data_list


def batch_data_objects(data_list: List[Data]) -> Batch:
    """Batch a list of Data objects."""
    return Batch.from_data_list(data_list)