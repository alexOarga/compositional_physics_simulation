"""Shared magnetic bouncing-ball model constructors for train and eval."""

from comp_physics.models import (
    MLPModel,
    InteractingNetworkGNN,
    EBMDiffModel,
    GraphPygEdgeEMBsMagnetic,
)
from comp_physics.models_particles import GNS
from comp_physics.diffusion_models import PortableDiffusionModel

# Magnetic state: [x, y, vx, vy, θ, ω]; predict [Δvx, Δvy, Δθ, Δω]
STATE_DIM = 6
OUT_DIM = 4

# Models that predict via diffusion / EBM sampling
CPM_TYPES = frozenset({"CPM-magnetic"})
# Models that predict with a direct forward pass
GNN_TYPES = frozenset({"NPE", "GNS"})


def build_mag_model(params, diffusion, num_balls):
    """Build NPE, GNS, or CPM-magnetic from Hydra params."""
    model_type = params.model.type

    if model_type == "NPE":
        return InteractingNetworkGNN(
            input_dim=STATE_DIM,
            message_mlp_dims=[params.model.h_dim] * params.model.n_layers,
            update_mlp_dims=[params.model.h_dim] * params.model.n_layers,
            output_dim=OUT_DIM,
            aggr=params.model.aggr,
        )

    if model_type == "GNS":
        return GNS(
            input_node_size=STATE_DIM,
            input_edge_size=1,
            latent_size=params.model.h_dim,
            mlp_hidden_size=params.model.h_dim,
            mlp_num_hidden_layers=2,
            num_message_passing_steps=params.model.n_layers,
            output_dim=OUT_DIM,
            num_steps=None,
        )

    if model_type == "CPM-magnetic":
        mlp_self = MLPModel(
            n_steps=params.num_steps,
            n_steps_annealed=None,
            n_layers=params.model.n_layers,
            x_dim=STATE_DIM + OUT_DIM,
            h_dim=params.model.h_dim,
            out_dim=OUT_DIM,
            emb_dim=params.model.emb_dim,
            widen=params.model.widen,
        )
        mlp_inter = MLPModel(
            n_steps=params.num_steps,
            n_steps_annealed=None,
            n_layers=params.model.n_layers,
            x_dim=(2 * STATE_DIM) + (2 * OUT_DIM),
            h_dim=params.model.h_dim,
            out_dim=(2 * OUT_DIM),
            emb_dim=params.model.emb_dim,
            widen=params.model.widen,
        )
        ebm = GraphPygEdgeEMBsMagnetic(
            EBMDiffModel(mlp_self),
            EBMDiffModel(mlp_inter),
            num_balls=num_balls,
            state_dim=STATE_DIM,
            out_dim=OUT_DIM,
        )
        return PortableDiffusionModel(
            ebm,
            diffusion,
            None,
            annealed_landscape=False,
            contrastive=params.contrastive,
        )

    raise ValueError(f"Unknown model type: {model_type}")
