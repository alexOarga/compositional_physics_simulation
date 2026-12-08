import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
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
from comp_physics.sampling import pyg_particle_sampling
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


def inference_batch(batch):
    if is_gns(args.model_type):
        pred = model(batch)
    elif is_cpm(args.model_type):
        pred = pyg_particle_sampling(
            batch,
            diffusion,
            sampler=None,
            clip_denoised=True,
            model=model,
            shape=(1, batch.x.shape[0] * 3),
            annealed_timestep=None,
            gd_num_particles=1,
            model_kwargs=None,
            device=dev,
            steps=5,
        )
        pred = pred.view(-1, 3)
    else:
        raise AssertionError("Unsupported model:" + args.model_type)
    return pred


mean_p = torch.FloatTensor(args.mean_p).to(dev)
std_p = torch.FloatTensor(args.std_p).to(dev)
mean_d = torch.FloatTensor(args.mean_d).to(dev)
std_d = torch.FloatTensor(args.std_d).to(dev)

infos = np.arange(100)
eval_episodes = set(args.eval_episodes)

vispy_renderer = None

loss_keeper_all = []
loss_raw_keeper_all = []
loss_keeper_20 = []
loss_keeper_40 = []
list_wall_clock = []

for idx_episode in range(len(infos)):

    if idx_episode not in eval_episodes:
        continue

    print("Rollout %d / %d" % (idx_episode, len(infos)))

    B = 1
    n_particle, n_shape = 0, 0

    # ground truth
    datas = []
    p_gt = []
    s_gt = []
    for step in range(args.time_step):
        data_path = os.path.join(args.dataf, 'valid', str(infos[idx_episode]), str(step) + '.h5')

        data = load_data(data_names, data_path)

        if n_particle == 0 and n_shape == 0:
            n_particle, n_shape, scene_params = get_scene_info(data)
            scene_params = torch.FloatTensor(scene_params)#.unsqueeze(0)

        if args.verbose_data:
            print("n_particle", n_particle)
            print("n_shape", n_shape)

        datas.append(data)

        p_gt.append(data[0])
        s_gt.append(data[1])

    # p_gt: time_step x N x state_dim
    # s_gt: time_step x n_s x 4
    p_gt = torch.FloatTensor(np.stack(p_gt))
    s_gt = torch.FloatTensor(np.stack(s_gt))
    p_pred = torch.zeros(args.time_step, n_particle + n_shape, args.state_dim)

    # initialize particle grouping
    group_gt = get_env_group(args, n_particle, scene_params, use_gpu=use_gpu)

    print('scene_params:', group_gt[-1][0, 0].item())

    # memory: B x mem_nlayer x (n_particle + n_shape) x nf_memory
    # for now, only used as a placeholder
    # memory_init = model.init_memory(B, n_particle + n_shape)

    # model rollout
    loss = 0.
    loss_raw = 0.
    loss_counter = 0.
    loss_raw_keeper = []
    loss_keeper = []
    st_idx = args.n_his
    ed_idx = args.sequence_length

    with torch.set_grad_enabled(False):

        for step_id in range(st_idx, ed_idx):

            if step_id == st_idx:
                # state_cur (unnormalized): n_his x (n_p + n_s) x state_dim
                state_cur = p_gt[step_id - args.n_his:step_id]
                if use_gpu:
                    state_cur = state_cur.to(dev)

            if step_id % 1 == 0:
                print("Step %d / %d" % (step_id, ed_idx))

            n_particle = 64 * 3
            attr = torch.zeros(n_particle, 2)
            attr = attr[:64 * 3, :]
            particles = state_cur.clone()  # [T, N, 3]
            particles = particles[:, :64 * 3, :]
            mask = particles[1, :, 1] < args.neighbor_radius
            attr[mask.cpu(), 1] = 1
            scene_params = torch.FloatTensor(scene_params)

            cur_x = particles[1, ...]
            obj_id = torch.zeros_like(attr)[..., 0].long()
            obj_id[:64] = 0
            obj_id[64:64 * 2] = 1
            obj_id[64 * 2:] = 2

            if use_gpu:
                obj_id = obj_id.to(dev)

            edge_index = radius_graph(cur_x, r=0.08, loop=False)  # [2, M]
            edge_index_inner_mask = obj_id[edge_index[0]] == obj_id[edge_index[1]]
            edge_index_inter_mask = obj_id[edge_index[0]] != obj_id[edge_index[1]]
            edge_index_inner = edge_index[..., edge_index_inner_mask]  # [2, M_in]
            edge_index_inter = edge_index[..., edge_index_inter_mask]  # [2, M_out]

            norm_g = normalize_scene_param(scene_params, 1, args.physics_param_range)
            attr[..., 0] = float(norm_g)
            if use_gpu:
                attr = attr.to(dev)
                particles = particles.to(dev)
                edge_index_inner = edge_index_inner.to(dev)
                edge_index_inter = edge_index_inter.to(dev)
                obj_id = obj_id.to(dev)

            # t
            st_time = time.time()

            # Ensure motion_min/motion_max match data device and dtype (model inputs and outputs use [-1,1])
            device = state_cur.device
            dtype = state_cur.dtype
            if isinstance(args.motion_min, torch.Tensor):
                motion_min = args.motion_min.to(device=device, dtype=dtype)
                motion_max = args.motion_max.to(device=device, dtype=dtype)
            else:
                motion_min = torch.tensor(args.motion_min, device=device, dtype=dtype)
                motion_max = torch.tensor(args.motion_max, device=device, dtype=dtype)

            # Match training: v_norm in [-1, 1] (same as model target) so input/target scales are consistent
            delta = state_cur[1:] - state_cur[:-1]
            v_norm = (delta - motion_min) / (motion_max - motion_min) * 2.0 - 1.0
            x_norm = (state_cur[-1:] - mean_p) / std_p
            x_norm = x_norm.squeeze(1)
            v_norm = v_norm.squeeze(1)  # [B, N, 3]
            h = attr

            B = 1
            num_nodes = x_norm.shape[1]

            graph_kwargs = dict(
                x=attr.reshape(-1, 2)[:n_particle],
                h=attr.reshape(-1, 2)[:n_particle],
                x_norm=x_norm.reshape(-1, 3)[:n_particle],
                v_norm=v_norm.reshape(-1, 3)[:n_particle],
                edge_index_inner=edge_index_inner,
                edge_index_inter=edge_index_inter,
                obj_id=obj_id,
                batch=torch.arange(B).repeat_interleave(n_particle).to(x_norm.device),
            )
            if is_gns(args.model_type):
                # GNS node features = [x_norm, v_norm, attr]; single graph over inner + inter edges
                graph_kwargs['x'] = torch.cat(
                    [graph_kwargs['x_norm'], graph_kwargs['v_norm'], graph_kwargs['h']], dim=-1)
                graph_kwargs['edge_index'] = torch.cat([edge_index_inner, edge_index_inter], dim=-1)
            data = Data(**graph_kwargs)
            pred_motion_norm = inference_batch(data)
            pred_motion_norm = pred_motion_norm.reshape(-1, 3)

            # use Kab
            #next_pos = cur_x + (pred_motion_norm * std_d) + mean_d
            #pred_motion = (pred_motion_norm * std_d) + mean_d
            # Denormalize model output from [-1, 1] to world-space motion (same as training)
            pred_motion = (pred_motion_norm + 1.0) / 2.0 * (motion_max - motion_min) + motion_min
            next_pos = cur_x + pred_motion

            try:
                for obj_i in range(3):
                    R, T = calc_rigid_transform(
                        cur_x.detach().cpu().numpy()[64*obj_i: 64*(obj_i+1)], 
                        next_pos.detach().cpu().numpy()[64*obj_i: 64*(obj_i+1)]
                    )
                    next_pos[64*obj_i: 64*(obj_i+1)] = torch.from_numpy((np.dot(R, cur_x[64*obj_i: 64*(obj_i+1)].detach().cpu().numpy().T) + T).T).to(dev).float()
            except Exception:
                print('svd does not converge')
                pass

            # State update: use actual motion (next_pos - cur_x), not mean_d/std_d, to stay consistent with [-1,1] normalization
            pred_pos = state_cur[-1][:n_particle] + (next_pos - cur_x)

            # concatenate the state of the shapes
            # pred_pos (unnormalized): B x (n_p + n_s) x state_dim
            n_particle = 64 * 3

            # concatenate the state of the shapes
            # pred_pos (unnormalized): B x (n_p + n_s) x state_dim
            gt_pos = p_gt[step_id]
            if use_gpu:
                gt_pos = gt_pos.to(dev)
            pred_pos = torch.cat([pred_pos, gt_pos[n_particle:]], 0)

            # gt_motion_norm / pred_motion_norm in [-1, 1] space (same as training target)
            gt_motion = (p_gt[step_id] - p_gt[step_id - 1])
            if use_gpu:
                gt_motion = gt_motion.to(dev)
            gt_motion_norm = (gt_motion - motion_min) / (motion_max - motion_min) * 2.0 - 1.0
            pred_motion_actual = next_pos - cur_x
            pred_motion_norm = (pred_motion_actual - motion_min) / (motion_max - motion_min) * 2.0 - 1.0
            pred_motion_norm = torch.cat([pred_motion_norm, gt_motion_norm[n_particle:]], 0)

            loss_cur = F.l1_loss(pred_motion_norm[:n_particle], gt_motion_norm[:n_particle])
            loss_cur_raw = F.l1_loss(pred_pos[:n_particle], gt_pos[:n_particle])

            l2_loss = F.mse_loss(pred_motion_norm[:n_particle], gt_motion_norm[:n_particle])
            l2_loss_raw = F.mse_loss(pred_pos[:n_particle], gt_pos[:n_particle])

            #print(step_id, "L2 loss: ", l2_loss.item(), "L2 pos loss: ", l2_loss_raw.item())

            loss += l2_loss
            loss_raw += loss_cur_raw #l2_loss_raw
            loss_keeper.append(loss_cur.item())
            loss_raw_keeper.append(loss_cur_raw.item())
            loss_counter += 1

            # state_cur (unnormalized): B x n_his x (n_p + n_s) x state_dim
            state_cur = torch.cat([state_cur[1:], pred_pos.unsqueeze(0)], 0)
            state_cur = state_cur.detach()

            # record the prediction
            p_pred[step_id, :state_cur[-1].shape[0]] = state_cur[-1].detach().cpu()

            wall_clock = time.time() - st_time
            #list_wall_clock.append(wall_clock)
            #print(
            #    "wall clock timestep %d: %.6fs | mean %.6fs ± %.6fs"
            #    % (step_id, wall_clock, np.mean(list_wall_clock), np.std(list_wall_clock))
            #)

            if step_id == 22 or step_id == 42:
                loss_inter = loss / loss_counter
                loss_raw_inter = loss_raw / loss_counter
                print("loss: %.6f, loss_raw: %.10f" % (loss_inter.item(), loss_raw_inter.item()))
            if step_id == 22:
                loss_keeper_20.append(l2_loss_raw.item())
            if step_id == 42:
                loss_keeper_40.append(l2_loss_raw.item())

    loss_keeper_all.append(loss_keeper)
    loss_raw_keeper_all.append(loss_raw_keeper)

    '''
    print loss
    '''
    loss /= loss_counter
    loss_raw /= loss_counter
    print("loss: %.6f, loss_raw: %.10f" % (loss.item(), loss_raw.item()))
    print(" > MSE loss (t=20): ", np.mean(loss_keeper_20), np.std(loss_keeper_20))
    print(" > MSE loss (t=40): ", np.mean(loss_keeper_40), np.std(loss_keeper_40))
    #print(" > wall clock per timestep: ", np.mean(list_wall_clock), np.std(list_wall_clock))


    '''
    visualization
    '''
    group_gt = [d.data.cpu().numpy()[0, ...] for d in group_gt]
    p_pred = p_pred.numpy()[st_idx:ed_idx]
    p_gt = p_gt.numpy()[st_idx:ed_idx]
    s_gt = s_gt.numpy()[st_idx:ed_idx]
    vis_length = ed_idx - st_idx

    if args.vispy:
        print('p_pred', p_pred.shape)
        print('p_gt', p_gt.shape)
        print('s_gt', s_gt.shape)

        if vispy_renderer is None:
            vispy_renderer = RFVispyRenderer(args.n_instance)

        print("Render video for dynamics prediction")
        vispy_renderer.render_episode(
            idx_episode, p_gt, p_pred, group_gt, n_particle,
            out_dir=args.evalf, env=args.env)

if vispy_renderer is not None:
    vispy_renderer.close()
