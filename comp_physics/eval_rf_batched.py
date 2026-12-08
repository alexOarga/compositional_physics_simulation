import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.utils import unbatch
from torch_geometric.nn.pool import radius_graph

from comp_physics.config_rf import gen_args
from comp_physics.data.data_rf import normalize_scene_param
from comp_physics.data.data_rf import load_data, get_scene_info
from comp_physics.data.data_rf import get_env_group, calc_rigid_transform
from comp_physics.models_rf_build import (
    RF_DIFFUSION_OPTIONS,
    build_rf_model,
    is_cpm,
    is_gns,
    load_rf_checkpoint,
    make_rf_diffusion,
    unwrap_for_eval,
)
from comp_physics.sampling import pyg_batched_sampling
from comp_physics.utils_rf import RFVispyRenderer
from comp_physics.utils_rf import set_seed, Tee, count_parameters

options = RF_DIFFUSION_OPTIONS
diffusion = make_rf_diffusion(options)

args = gen_args()
set_seed(args.random_seed)

if not args.modelf:
    raise SystemExit("--modelf is required: path to a trained RigidFall checkpoint (.pth), "
                     "e.g. net_CPM_best.pth")

os.makedirs(args.evalf, exist_ok=True)
os.makedirs(os.path.join(args.evalf, 'render'), exist_ok=True)

tee = Tee(os.path.join(args.evalf, 'eval.log'), 'w')


### evaluating

data_names = args.data_names

use_gpu = torch.cuda.is_available()
dev = torch.device('cuda' if use_gpu else 'cpu')

# args.model_type is CPM or GNS (validated in gen_args)
model = build_rf_model(args, None, diffusion, options, use_gpu, contrastive=False)
print("model_type: %s | model_kp #params: %d" % (args.model_type, count_parameters(model)))

if args.stage == 'dy':
    load_rf_checkpoint(model, args.modelf, map_location='cpu')
else:
    raise AssertionError("Unsupported stage %s, using other evaluation scripts" % args.stage)

model = unwrap_for_eval(model, args.model_type)  # CPM: discard wrapper during evaluation
model.eval()
model = model.to(dev)


def inference_batch(batch, steps):
    """Run sampling (CPM) / forward (GNS) on a PyG ``Data`` or ``Batch`` (multi-graph) graph."""
    if is_gns(args.model_type):
        pred = model(batch)
    elif is_cpm(args.model_type):
        num_nodes = batch.num_nodes
        pred = pyg_batched_sampling(
            batch,
            diffusion,
            sampler=None,
            clip_denoised=True,
            model=model,
            shape=(1, num_nodes * 3),
            annealed_timestep=None,
            model_kwargs=None,
            device=dev,
            steps=steps,
        )
        pred = pred.view(-1, 3)
    else:
        raise AssertionError("Unsupported model:" + args.model_type)
    return pred


def inference_batch_energy(batch, img):
    """CPM only: energy of ``img`` under the model (model is PortableDiffusionModel)."""
    return model.net.neg_logp_unnorm(
        img,
        torch.tensor([0] * img.shape[0], device=dev),
        x_initial=batch,
    )


mean_p = torch.FloatTensor(args.mean_p).to(dev)
std_p = torch.FloatTensor(args.std_p).to(dev)
mean_d = torch.FloatTensor(args.mean_d).to(dev)
std_d = torch.FloatTensor(args.std_d).to(dev)

# infos = np.arange(10)
infos = np.arange(100)

loss_keeper_all = []
loss_raw_keeper_all = []
loss_keeper_20 = []
loss_keeper_40 = []

vispy_renderer = None

eval_bs = max(1, int(args.eval_inference_batch_size))

for chunk_start in range(0, len(infos), eval_bs):
    chunk_slots = list(range(chunk_start, min(chunk_start + eval_bs, len(infos))))
    G = len(chunk_slots)

    print("Rollouts %d-%d / %d (inference batch size %d)" % (
        chunk_slots[0], chunk_slots[-1], len(infos), G))

    n_particle, n_shape = 0, 0
    p_gt_chunks = []
    s_gt_chunks = []
    scene_params_cpu = []

    for g, info_idx in enumerate(chunk_slots):
        ep = infos[info_idx]
        p_gt_rows = []
        s_gt_rows = []
        for step in range(args.time_step):
            data_path = os.path.join(args.dataf, 'valid', str(ep), str(step) + '.h5')
            data = load_data(data_names, data_path)
            if n_particle == 0 and n_shape == 0 and g == 0:
                n_particle, n_shape, _ = get_scene_info(data)
            _, _, sp = get_scene_info(data)
            if step == 0:
                scene_params_cpu.append(torch.FloatTensor(sp))
            if args.verbose_data and g == 0:
                print("n_particle", n_particle)
                print("n_shape", n_shape)
            p_gt_rows.append(data[0])
            s_gt_rows.append(data[1])
        p_gt_chunks.append(torch.FloatTensor(np.stack(p_gt_rows)))
        s_gt_chunks.append(torch.FloatTensor(np.stack(s_gt_rows)))

    n_state = p_gt_chunks[0].shape[1]
    for g in range(1, G):
        assert p_gt_chunks[g].shape[1] == n_state, (
            "eval_inference_batch_size > 1 requires the same particle+shape count for each rollout")

    p_gt = torch.stack(p_gt_chunks, dim=0)
    s_gt = torch.stack(s_gt_chunks, dim=0)
    if use_gpu:
        p_gt = p_gt.to(dev)
        s_gt = s_gt.to(dev)

    p_pred_all = torch.zeros(G, args.time_step, n_state, args.state_dim)

    group_gt_list = []
    for g in range(G):
        gg = get_env_group(args, n_particle, scene_params_cpu[g], use_gpu=use_gpu)
        group_gt_list.append(gg)
        if g == 0:
            print('scene_params:', gg[-1][0, 0].item())

    st_idx = args.n_his
    ed_idx = args.sequence_length

    loss_per = [0.0] * G
    loss_raw_per = [0.0] * G
    loss_counter = 0
    loss_raw_keeper_chunk = [[] for _ in range(G)]
    loss_keeper_chunk = [[] for _ in range(G)]
    energy_keeper = []

    with torch.set_grad_enabled(False):
        state_cur = None
        for step_id in range(st_idx, ed_idx):

            if step_id == st_idx:
                state_cur = p_gt[:, step_id - args.n_his:step_id, :, :].clone()
                if use_gpu:
                    state_cur = state_cur.to(dev)

            if step_id % 1 == 0:
                print("Step %d / %d" % (step_id, ed_idx))

            n_particle_graph = 64 * 3
            device = state_cur.device
            dtype = state_cur.dtype
            if isinstance(args.motion_min, torch.Tensor):
                motion_min = args.motion_min.to(device=device, dtype=dtype)
                motion_max = args.motion_max.to(device=device, dtype=dtype)
            else:
                motion_min = torch.tensor(args.motion_min, device=device, dtype=dtype)
                motion_max = torch.tensor(args.motion_max, device=device, dtype=dtype)

            data_list = []
            for g in range(G):
                scene_params = scene_params_cpu[g]
                if use_gpu:
                    scene_params = scene_params.to(dev)
                attr = torch.zeros(n_particle_graph, 2, device=device, dtype=dtype)
                particles = state_cur[g].clone()
                particles = particles[:, :n_particle_graph, :]
                mask = particles[1, :, 1] < args.neighbor_radius
                attr[mask, 1] = 1

                cur_x = particles[1, ...]
                obj_id = torch.zeros_like(attr)[..., 0].long()
                obj_id[:64] = (g * 3) + 0
                obj_id[64:64 * 2] = (g * 3) + 1
                obj_id[64 * 2:] = (g * 3) + 2

                edge_index = radius_graph(cur_x, r=0.08, loop=False)
                edge_index_inner_mask = obj_id[edge_index[0]] == obj_id[edge_index[1]]
                edge_index_inter_mask = obj_id[edge_index[0]] != obj_id[edge_index[1]]
                edge_index_inner = edge_index[..., edge_index_inner_mask]
                edge_index_inter = edge_index[..., edge_index_inter_mask]

                norm_g = normalize_scene_param(scene_params, 1, args.physics_param_range)
                attr[..., 0] = float(norm_g)

                state_g = state_cur[g]
                delta = state_g[1:] - state_g[:-1]
                v_norm = (delta - motion_min) / (motion_max - motion_min) * 2.0 - 1.0
                x_norm = (state_g[-1:] - mean_p) / std_p
                x_norm = x_norm.squeeze(0)
                v_norm = v_norm.squeeze(0)

                graph_kwargs = dict(
                    x=attr.reshape(-1, 2)[:n_particle_graph],
                    h=attr.reshape(-1, 2)[:n_particle_graph],
                    x_norm=x_norm.reshape(-1, 3)[:n_particle_graph],
                    v_norm=v_norm.reshape(-1, 3)[:n_particle_graph],
                    edge_index_inner=edge_index_inner,
                    edge_index_inter=edge_index_inter,
                    obj_id=obj_id,
                )
                if is_gns(args.model_type):
                    # GNS node features = [x_norm, v_norm, attr]; one graph over inner + inter edges
                    graph_kwargs['x'] = torch.cat(
                        [graph_kwargs['x_norm'], graph_kwargs['v_norm'], graph_kwargs['h']], dim=-1)
                    graph_kwargs['edge_index'] = torch.cat([edge_index_inner, edge_index_inter], dim=-1)
                data_list.append(Data(**graph_kwargs))
            batched = Batch.from_data_list(data_list)
            pred_motion_norm = inference_batch(batched, args.gd_steps)

            if args.energy_eval == 1 and is_cpm(args.model_type):
                energy = inference_batch_energy(batched, pred_motion_norm)
                energy_keeper.append(energy.mean().item())

            pred_motion_norm_list = unbatch(pred_motion_norm, batched.batch)

            pred_pos_list = []
            for g in range(G):
                pred_motion_norm = pred_motion_norm_list[g]
                pred_motion = (pred_motion_norm + 1.0) / 2.0 * (motion_max - motion_min) + motion_min
                cur_x = state_cur[g, 1, :n_particle_graph, :]
                next_pos = cur_x + pred_motion

                try:
                    for obj_i in range(3):
                        R, T = calc_rigid_transform(
                            cur_x.detach().cpu().numpy()[64 * obj_i: 64 * (obj_i + 1)],
                            next_pos.detach().cpu().numpy()[64 * obj_i: 64 * (obj_i + 1)],
                        )
                        next_pos[64 * obj_i: 64 * (obj_i + 1)] = torch.from_numpy(
                            (np.dot(R, cur_x[64 * obj_i: 64 * (obj_i + 1)].detach().cpu().numpy().T) + T).T
                        ).to(device=device, dtype=dtype)
                except Exception:
                    print('svd does not converge')

                pred_pos = state_cur[g, -1, :n_particle_graph] + (next_pos - cur_x)
                pred_pos_list.append(pred_pos)

            gt_pos = p_gt[:, step_id]
            gt_motion = p_gt[:, step_id] - p_gt[:, step_id - 1]
            gt_motion_norm = (gt_motion - motion_min) / (motion_max - motion_min) * 2.0 - 1.0

            pred_motion_norm_full = []
            pred_pos_full = []
            for g in range(G):
                pred_pos = pred_pos_list[g]
                pred_pos = torch.cat([pred_pos, gt_pos[g, n_particle_graph:]], 0)
                pred_pos_full.append(pred_pos)

                pred_motion_actual = pred_pos_list[g] - state_cur[g, 1, :n_particle_graph]
                pmn = (pred_motion_actual - motion_min) / (motion_max - motion_min) * 2.0 - 1.0
                pmn = torch.cat([pmn, gt_motion_norm[g, n_particle_graph:]], 0)
                pred_motion_norm_full.append(pmn)

            pred_pos_bt = torch.stack(pred_pos_full, dim=0)
            pred_motion_norm_bt = torch.stack(pred_motion_norm_full, dim=0)

            l2_loss = F.mse_loss(
                pred_motion_norm_bt[:, :n_particle_graph],
                gt_motion_norm[:, :n_particle_graph],
                reduction='none',
            ).mean(dim=(1, 2))
            l2_loss_raw = F.mse_loss(
                pred_pos_bt[:, :n_particle_graph],
                gt_pos[:, :n_particle_graph],
                reduction='none',
            ).mean(dim=(1, 2))

            for g in range(G):
                loss_per[g] += l2_loss[g].item()
                loss_raw_per[g] += l2_loss_raw[g].item()
                loss_keeper_chunk[g].append(
                    F.l1_loss(pred_motion_norm_bt[g, :n_particle_graph], gt_motion_norm[g, :n_particle_graph]).item())
                loss_raw_keeper_chunk[g].append(
                    F.l1_loss(pred_pos_bt[g, :n_particle_graph], gt_pos[g, :n_particle_graph]).item())

            loss_counter += 1

            new_tail = torch.stack(pred_pos_full, dim=0).unsqueeze(1)
            state_cur = torch.cat([state_cur[:, 1:], new_tail], dim=1)
            state_cur = state_cur.detach()

            p_pred_all[:, step_id, :state_cur[:, -1].shape[1]] = state_cur[:, -1].detach().cpu()

            if step_id == 22 or step_id == 42:
                mean_l = sum(loss_per) / (loss_counter * G)
                mean_lr = sum(loss_raw_per) / (loss_counter * G)
                print("loss (mean over batch): %.6f, loss_raw: %.10f" % (mean_l, mean_lr))
            if step_id == 22:
                for g in range(G):
                    loss_keeper_20.append(l2_loss_raw[g].item())
            if step_id == 42:
                for g in range(G):
                    loss_keeper_40.append(l2_loss_raw[g].item())

    for g in range(G):
        loss_keeper_all.append(loss_keeper_chunk[g])
        loss_raw_keeper_all.append(loss_raw_keeper_chunk[g])

    for g in range(G):
        li = chunk_slots[g]
        loss_mean = loss_per[g] / max(loss_counter, 1)
        loss_raw_mean = loss_raw_per[g] / max(loss_counter, 1)
        print("loss [%d]: %.6f, loss_raw: %.10f" % (li, loss_mean, loss_raw_mean))

    print(" > MSE loss (t=20): ", np.mean(loss_keeper_20), np.std(loss_keeper_20))
    print(" > MSE loss (t=40): ", np.mean(loss_keeper_40), np.std(loss_keeper_40))
    if args.energy_eval == 1 and energy_keeper:
        print(" > Energy: ", np.mean(energy_keeper), np.std(energy_keeper))

    vis_length = ed_idx - st_idx

    if args.vispy:
        if vispy_renderer is None:
            vispy_renderer = RFVispyRenderer(args.n_instance)

        p_pred_np = p_pred_all.detach().cpu().numpy()[:, st_idx:ed_idx]
        p_gt_np = p_gt.detach().cpu().numpy()[:, st_idx:ed_idx]
        s_gt_np = s_gt.detach().cpu().numpy()[:, st_idx:ed_idx]

        for g in range(G):
            idx_episode = chunk_slots[g]
            group_gt = [d.data.cpu().numpy()[0, ...] for d in group_gt_list[g]]
            print('vispy episode %d | p_pred %s p_gt %s s_gt %s' % (
                idx_episode, p_pred_np[g].shape, p_gt_np[g].shape, s_gt_np[g].shape))
            vispy_renderer.render_episode(
                idx_episode, p_gt_np[g], p_pred_np[g], group_gt, n_particle,
                out_dir=args.evalf, env=args.env)

if vispy_renderer is not None:
    vispy_renderer.close()
