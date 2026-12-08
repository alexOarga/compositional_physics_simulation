"""Minimal factory for sampler diffusion used by DPI training."""

from .sampler_gd import get_named_beta_schedule
from .sampler_gd import ModelVarType
from .respace_sampler import Sampler_SpacedDiffusion, space_timesteps


def Sampler_create_gaussian_diffusion(
    steps=1000,
    learn_sigma=False,
    sigma_small=False,
    noise_schedule="squaredcos_cap_v2",
    timestep_respacing="",
):
    betas = get_named_beta_schedule(noise_schedule, steps)

    if not timestep_respacing:
        timestep_respacing = [steps]

    return Sampler_SpacedDiffusion(
        use_timesteps=space_timesteps(steps, timestep_respacing),
        betas=betas,
        model_var_type=(
            (
                ModelVarType.FIXED_LARGE
                if not sigma_small
                else ModelVarType.FIXED_SMALL
            )
            if not learn_sigma
            else ModelVarType.LEARNED_RANGE
        ),
    )
