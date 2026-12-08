"""Shared plain bouncing-ball model constructors for train and eval."""

from comp_physics.models import (
    MLPModel,
    InteractingNetworkGNN,
    EBMDiffModel,
    EBMDiffGNNWrapper,
    GraphPygEdgeEMBs,
)
from comp_physics.models_particles import GNS
from comp_physics.diffusion_models import PortableDiffusionModel

# Models that predict via diffusion / EBM sampling
CPM_TYPES = frozenset({"CPM", "GNS-EBM"})
# Models that predict with a direct forward pass
GNN_TYPES = frozenset({"NPE", "GNS"})


def build_bb_model(params, diffusion, num_balls):
    """Build NPE, GNS, CPM, or GNS-EBM from Hydra params."""
    model_type = params.model.type

    if model_type == "NPE":
        return InteractingNetworkGNN(
            input_dim=4,
            message_mlp_dims=[params.model.h_dim] * params.model.n_layers,
            update_mlp_dims=[params.model.h_dim] * params.model.n_layers,
            output_dim=2,
            aggr=params.model.aggr,
        )

    if model_type == "GNS":
        return GNS(
            input_node_size=4,
            input_edge_size=1,
            latent_size=params.model.h_dim,
            mlp_hidden_size=params.model.h_dim,
            mlp_num_hidden_layers=2,
            num_message_passing_steps=params.model.n_layers,
            output_dim=2,
            num_steps=None,
        )

    if model_type == "CPM":
        mlp_self = MLPModel(
            n_steps=params.num_steps,
            n_steps_annealed=None,
            n_layers=params.model.n_layers,
            x_dim=(4) + (2),
            h_dim=params.model.h_dim,
            out_dim=2,
            emb_dim=params.model.emb_dim,
            widen=params.model.widen,
        )
        mlp_inter = MLPModel(
            n_steps=params.num_steps,
            n_steps_annealed=None,
            n_layers=params.model.n_layers,
            x_dim=(2 * 4) + (2 * 2),
            h_dim=params.model.h_dim,
            out_dim=(2 * 2),
            emb_dim=params.model.emb_dim,
            widen=params.model.widen,
        )
        ebm = GraphPygEdgeEMBs(
            EBMDiffModel(mlp_self),
            EBMDiffModel(mlp_inter),
            num_balls=num_balls,
        )
        return PortableDiffusionModel(
            ebm,
            diffusion,
            None,
            annealed_landscape=False,
            contrastive=params.contrastive,
        )

    if model_type == "GNS-EBM":
        gns = GNS(
            input_node_size=4 + 2,  # +2 for denoised target appended to node features
            input_edge_size=1,
            latent_size=params.model.h_dim,
            mlp_hidden_size=params.model.h_dim,
            mlp_num_hidden_layers=2,
            num_message_passing_steps=params.model.n_layers,
            output_dim=2,
            num_steps=params.num_steps,
        )
        return PortableDiffusionModel(
            EBMDiffGNNWrapper(gns),
            diffusion,
            None,
            annealed_landscape=False,
            contrastive=params.contrastive,
        )

    raise ValueError(f"Unknown model type: {model_type}")
