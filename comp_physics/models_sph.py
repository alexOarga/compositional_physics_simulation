"""Shared SPH bouncing-ball model constructors for train and eval."""

from comp_physics.models import (
    MLPModel,
    InteractingNetworkGNN,
    EBMDiffModel,
    GraphPygEdgeEMBsHighOrder,
    GraphPygEdgeEMBsPressure,
)
from comp_physics.models_particles import GNS
from comp_physics.diffusion_models import PortableDiffusionModel

# Models that predict via diffusion / EBM sampling
CPM_TYPES = frozenset({"CPM-pressure", "CPM-high-order"})
# Models that predict with a direct forward pass
GNN_TYPES = frozenset({"NPE", "GNS"})


def build_sph_model(params, diffusion, num_balls):
    """Build NPE, GNS, CPM-pressure, or CPM-high-order from Hydra params."""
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

    if model_type == "CPM-high-order":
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
        mlp_high = MLPModel(
            n_steps=params.num_steps,
            n_steps_annealed=None,
            n_layers=params.model.n_layers,
            x_dim=(3 * 4) + (3 * 2),
            h_dim=params.model.h_dim,
            out_dim=(3 * 2),
            emb_dim=params.model.emb_dim,
            widen=params.model.widen,
        )
        ebm = GraphPygEdgeEMBsHighOrder(
            EBMDiffModel(mlp_self),
            EBMDiffModel(mlp_inter),
            num_balls=num_balls,
            net_high=EBMDiffModel(mlp_high),
        )
        return PortableDiffusionModel(
            ebm,
            diffusion,
            None,
            annealed_landscape=False,
            contrastive=params.contrastive,
        )

    if model_type == "CPM-pressure":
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
        mlp_pressure = MLPModel(
            n_steps=params.num_steps,
            n_steps_annealed=None,
            n_layers=params.model.n_layers,
            x_dim=(2 * 4) + (2 * 2) + 2,
            h_dim=params.model.h_dim,
            out_dim=(2 * 2),
            emb_dim=params.model.emb_dim,
            widen=params.model.widen,
        )
        ebm = GraphPygEdgeEMBsPressure(
            EBMDiffModel(mlp_self),
            EBMDiffModel(mlp_inter),
            num_balls=num_balls,
            net_pressure=EBMDiffModel(mlp_pressure),
        )
        return PortableDiffusionModel(
            ebm,
            diffusion,
            None,
            annealed_landscape=False,
            contrastive=params.contrastive,
        )

    raise ValueError(f"Unknown model type: {model_type}")
