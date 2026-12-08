"""Shared model construction for RigidFall (RF) train / eval.

Supported model types:
  * CPM -> comp_EBM_SGNN wrapped in PortableDiffusionModel / DPIEBMWrapperBatch
  * GNS -> GNN4DPI

Python class names are intentionally unchanged so that old checkpoints load.
"""
import torch.nn as nn

from comp_physics.diffusion.composable_diffusion.model_creation import (
    Sampler_create_gaussian_diffusion,
)
from comp_physics.diffusion_models import PortableDiffusionModel
from comp_physics.models import MLPModel, EBMDiffModel
from comp_physics.models_particles import GNN4DPI, DPIEBMWrapperBatch
from comp_physics.models_rf_sgnn import comp_SGNN, comp_EBMWrapper_SGNN, comp_EBM_SGNN


RF_MODEL_TYPES = ('CPM', 'GNS')

RF_DIFFUSION_OPTIONS = {
    "learn_sigma": False,
    "noise_schedule": "linear",
    "num_steps": 30,
}


def normalize_model_type(model_type):
    if model_type in RF_MODEL_TYPES:
        return model_type
    raise AssertionError(
        "unknown model type: %r (supported: CPM, GNS)" % (model_type,))


def is_cpm(model_type):
    return model_type == 'CPM'


def is_gns(model_type):
    return model_type == 'GNS'


def make_rf_diffusion(options=None):
    options = RF_DIFFUSION_OPTIONS if options is None else options
    return Sampler_create_gaussian_diffusion(
        steps=options['num_steps'],
        learn_sigma=options['learn_sigma'],
        noise_schedule=options['noise_schedule'],
        timestep_respacing=str(options['num_steps']),
    )


def build_rf_model(args, datasets, diffusion, options, use_gpu, contrastive=None):
    """Build the RF model for ``args.model_type``.

    ``datasets`` may be None / lack a 'train' entry (eval); GNN4DPI only stores ``stat``.
    ``contrastive`` overrides ``args.contrastive == 1`` for the CPM diffusion wrapper
    (evals pass False).
    """
    model_type = normalize_model_type(args.model_type)

    if model_type == 'GNS':
        stat = None
        if datasets is not None and 'train' in datasets:
            stat = getattr(datasets['train'], 'stat', None)
        # GNS node input = [x_norm(3), v_norm(3), attr(2)] (built in train/eval), hence input_node_size.
        return GNN4DPI(
            args,
            stat,
            phases_dict={},
            hidden_dim=128,
            output_dim=3,
            residual=True,
            use_gpu=use_gpu,
            input_node_size=2 * args.state_dim + args.attr_dim,
        )

    # ---- CPM ----
    mlp_gravity = MLPModel(
        n_steps=options['num_steps'],
        n_steps_annealed=None,
        n_layers=args.model_num_layers,
        x_dim=3,
        h_dim=args.model_h_dim,
        out_dim=1,
        emb_dim=args.model_emb_dim,
        widen=args.model_widen,
        annealed_landscape=None
    )
    mlp_gravity = EBMDiffModel(mlp_gravity)
    sgnn = comp_SGNN(
        n_steps=options['num_steps'],
        n_layer=1,
        p_step=4,
        s_dim=1,  # should be 2 but we remove gravity
        hidden_dim=200,
        activation=nn.SiLU(),
        gravity_axis=None)
    sgnn = comp_EBMWrapper_SGNN(sgnn)
    ebm = comp_EBM_SGNN(sgnn, mlp_gravity)

    if contrastive is None:
        contrastive = getattr(args, 'contrastive', 0) == 1
    port_diff = PortableDiffusionModel(
        ebm,
        diffusion,
        None,  # annealed_diff
        annealed_landscape=False,
        contrastive=contrastive,
    )
    return DPIEBMWrapperBatch(diffusion, port_diff)


def unwrap_for_eval(model, model_type):
    """CPM: discard DPIEBMWrapperBatch (use portable_diff); GNS: model as-is."""
    if is_cpm(model_type):
        return model.portable_diff
    return model


def load_rf_checkpoint(model, modelf, map_location='cpu'):
    """Load a state dict (strict) into the *unwrapped* training model."""
    import os
    import torch
    if not modelf:
        raise ValueError("--modelf is required for evaluation (path to a .pth checkpoint)")
    if not os.path.isfile(modelf):
        raise FileNotFoundError("checkpoint not found: %s" % modelf)
    state = torch.load(modelf, map_location=map_location)
    model.load_state_dict(state, strict=True)
    return model
