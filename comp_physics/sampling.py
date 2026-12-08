import torch
from torch_geometric.data import Batch


def p_sample_loop(
    diffusion,
    sampler,
    model,
    shape,
    annealed_timestep,
    noise=None,
    clip_denoised=True,
    denoised_fn=None,
    cond_fn=None,
    model_kwargs=None,
    device=None,
    progress=False,
    return_samples=False,
):
    """
    Generate samples from the model and yield intermediate samples from
    each timestep of diffusion.
    Arguments are the same as p_sample_loop().
    Returns a generator over dicts, where each dict is the return value of
    p_sample().
    """
    if device is None:
        device = next(model.parameters()).device
    assert isinstance(shape, (tuple, list))
    if noise is not None:
        img = noise
    else:
        img = torch.randn(*shape, device=device)
    indices = list(range(diffusion.num_timesteps))[::-1]

    if progress:
        # Lazy import so that we don't depend on tqdm.
        from tqdm.auto import tqdm
        indices = tqdm(indices)

    samples = [img.clone().detach().cpu()]

    for i in indices:
        #print(i)
        t = torch.tensor([i] * shape[0], device=device)
        out = diffusion.p_sample(
            model,
            img,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
        )
        out = out["sample"].detach()

        if sampler is not None:
            if i > 50 :
                print(i)
                out=sampler.sample_step(out, i, t, model_kwargs).detach()

        img = out
        samples.append(img.clone().detach().cpu())

    if not return_samples:
        return img
    else:
        return img, samples


def pyg_particle_sampling(
    data,
    diffusion,
    sampler,
    model,
    shape,
    annealed_timestep,
    gd_num_particles,
    noise=None,
    clip_denoised=True,
    clip_range=None,
    denoised_fn=None,
    cond_fn=None,
    model_kwargs=None,
    device=None,
    progress=False,
    interleave_repeat=False,
    return_samples=False,
    steps=5,
):
    if device is None:
        device = next(model.parameters()).device
    assert isinstance(shape, (tuple, list))
    indices = list(range(diffusion.num_timesteps))[::-1]

    def repeat_fn(t, num):
        if interleave_repeat == True:
            return t.repeat_interleave(num, 0)
        else:
            return t.repeat(num, *[1] * (t.ndim - 1))
        
    P = gd_num_particles

    if noise is not None:
        img = noise
        img = repeat_fn(img, P)
    else:
        shape_copy = list(shape)
        shape_copy[0] = shape_copy[0] * P
        img = torch.randn(*shape_copy, device=device)

    pyg_data_list = []
    for p in range(P):
        d = data.clone()
        pyg_data_list.append(d)
    batch = Batch.from_data_list(pyg_data_list)
    batch = batch.to(device)

    for i in indices:
        #print(i)
        t = torch.tensor([i] * img.shape[0], device=device)

        '''
        x_estimate = img.clone()
        for j in range(i, -1, -1):
            t_estimate = torch.tensor([j] * x_estimate.shape[0], device=device)
            out = diffusion.p_sample(
                model,
                x_estimate,
                t_estimate,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                cond_fn=cond_fn,
                model_kwargs={
                    'x_initial': batch,
                },
            )
            out = out["sample"].detach()
            x_estimate = out
        x_0_estimate = x_estimate
        x_t_estimate = diffusion.q_sample(x_0_estimate, t, noise=noise)
        img = x_t_estimate
        '''

        for _ in range(steps):
            x_estimate = img.clone()
            for j in range(i, i-1, -1):
                t_estimate = torch.tensor([j] * x_estimate.shape[0], device=device)
                if t_estimate.shape[0] != x_estimate.shape[0]:
                    t_estimate = t_estimate[:, None]
                    t_estimate = t_estimate.repeat(1, x_estimate.shape[1])
                out = diffusion.p_sample(
                    model,
                    x_estimate,
                    t_estimate,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs={
                        'x_initial': batch,
                    },
                )
                out = out["sample"].detach()
                x_estimate = out
            img = x_estimate

    if P == 1:
        return img

    e = model.net.neg_logp_unnorm(
        img,
        torch.tensor([0] * img.shape[0], device=device),
        x_initial=batch,
    )
    '''
    argmax_e = torch.argmax(e, dim=0)
    res = img[argmax_e.item()]

    return res
    '''
    #e = torch_scatter.scatter_sum(e, batch.batch, dim=0)
    e = e.view(P, -1).sum(dim=1)
    argmax_e = torch.argmax(e, dim=0)
    min_batch = argmax_e.item()
    return img[min_batch]


def batched_pyg_particle_sampling(
    data_list,
    diffusion,
    sampler,
    model,
    shape,
    annealed_timestep,
    gd_num_particles,
    noise=None,
    clip_denoised=True,
    clip_range=None,
    denoised_fn=None,
    cond_fn=None,
    model_kwargs=None,
    device=None,
    progress=False,
    interleave_repeat=False,
    return_samples=False,
    steps=5,
):
    """
    Particle sampling over a list of PyG graphs in one batched pass.
    Returns a tensor of shape (G, *shape[1:]), one sample per input graph.
    """
    if device is None:
        device = next(model.parameters()).device
    assert isinstance(shape, (tuple, list))
    indices = list(range(diffusion.num_timesteps))[::-1]

    def repeat_fn(t, num):
        if interleave_repeat:
            return t.repeat_interleave(num, 0)
        return t.repeat(num, *[1] * (t.ndim - 1))

    P = gd_num_particles
    G = len(data_list)

    if noise is not None:
        img = repeat_fn(noise, P * G)
    else:
        shape_copy = list(shape)
        shape_copy[0] = shape_copy[0] * P * G
        img = torch.randn(*shape_copy, device=device)

    pyg_data_list = []
    for d in data_list:
        for _ in range(P):
            pyg_data_list.append(d.clone())
    batch = Batch.from_data_list(pyg_data_list).to(device)

    for i in indices:
        t = torch.tensor([i] * img.shape[0], device=device)
        for _ in range(steps):
            x_estimate = img.clone()
            for j in range(i, i - 1, -1):
                t_estimate = torch.tensor([j] * x_estimate.shape[0], device=device)
                if t_estimate.shape[0] != x_estimate.shape[0]:
                    t_estimate = t_estimate[:, None].repeat(1, x_estimate.shape[1])
                out = diffusion.p_sample(
                    model,
                    x_estimate,
                    t_estimate,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs={"x_initial": batch},
                )
                x_estimate = out["sample"].detach()
            img = x_estimate

    e = model.net.neg_logp_unnorm(
        img,
        torch.tensor([0] * img.shape[0], device=device),
        x_initial=batch,
    )
    e = e.view(P * G, -1).sum(dim=1)
    result = []
    for g in range(G):
        e_g = e[g * P : (g + 1) * P]
        argmax_e = torch.argmax(e_g, dim=0)
        result.append(img[g * P + argmax_e.item()])
    return torch.stack(result)


def dpi_sampling(
    diffusion,
    sampler,
    model,
    shape,
    annealed_timestep,
    pem_num_particles,
    noise=None,
    clip_denoised=True,
    clip_range=None,
    denoised_fn=None,
    cond_fn=None,
    model_kwargs=None,
    device=None,
    progress=False,
    interleave_repeat=False,
    return_samples=False,
):
    if device is None:
        device = next(model.parameters()).device
    assert isinstance(shape, (tuple, list))
    indices = list(range(diffusion.num_timesteps))[::-1]

    def repeat_fn(t, num):
        if interleave_repeat == True:
            return t.repeat_interleave(num, 0)
        else:
            return t.repeat(num, *[1] * (t.ndim - 1))
        
    P = pem_num_particles

    if noise is not None:
        img = noise
    else:
        img = torch.randn(shape, device=device)

    for i in indices:
        #print(i)
        t = torch.tensor([i] * img.shape[0], device=device)

        for grad_step in range(1):
            x_estimate = img.clone()
            for j in range(i, i-1, -1):
                t_estimate = torch.tensor([j] * x_estimate.shape[0], device=device)
                if t_estimate.shape[0] != x_estimate.shape[0]:
                    t_estimate = t_estimate[:, None]
                    t_estimate = t_estimate.repeat(1, x_estimate.shape[1])
                out = diffusion.p_sample(
                    model,
                    x_estimate,
                    t_estimate,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                )
                out = out["sample"].detach()
                x_estimate = out
            img = x_estimate

    img = torch.clamp(img, min=-5.0, max=5.0)
    #print("============>", img.min(), img.max())
    return img



def pyg_batched_sampling(
    data,
    diffusion,
    sampler,
    model,
    shape,
    annealed_timestep,
    noise=None,
    clip_denoised=True,
    clip_range=None,
    denoised_fn=None,
    cond_fn=None,
    model_kwargs=None,
    device=None,
    progress=False,
    interleave_repeat=False,
    return_samples=False,
    steps=5,
):
    if device is None:
        device = next(model.parameters()).device
    assert isinstance(shape, (tuple, list))
    indices = list(range(diffusion.num_timesteps))[::-1]

    def repeat_fn(t, num):
        if interleave_repeat == True:
            return t.repeat_interleave(num, 0)
        else:
            return t.repeat(num, *[1] * (t.ndim - 1))
        
    if noise is not None:
        img = noise
    else:
        img = torch.randn(shape, device=device)

    data = data.to(device)

    for i in indices:
        #print(i)
        t = torch.tensor([i] * img.shape[0], device=device)

        '''
        x_estimate = img.clone()
        for j in range(i, -1, -1):
            t_estimate = torch.tensor([j] * x_estimate.shape[0], device=device)
            out = diffusion.p_sample(
                model,
                x_estimate,
                t_estimate,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                cond_fn=cond_fn,
                model_kwargs={
                    'x_initial': batch,
                },
            )
            out = out["sample"].detach()
            x_estimate = out
        x_0_estimate = x_estimate
        x_t_estimate = diffusion.q_sample(x_0_estimate, t, noise=noise)
        img = x_t_estimate
        '''

        for _ in range(steps):
            x_estimate = img.clone()
            for j in range(i, i-1, -1):
                t_estimate = torch.tensor([j] * x_estimate.shape[0], device=device)
                if t_estimate.shape[0] != x_estimate.shape[0]:
                    t_estimate = t_estimate[:, None]
                    t_estimate = t_estimate.repeat(1, x_estimate.shape[1])
                out = diffusion.p_sample(
                    model,
                    x_estimate,
                    t_estimate,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs={
                        'x_initial': data,
                    },
                )
                out = out["sample"].detach()
                x_estimate = out
            img = x_estimate

    return img
