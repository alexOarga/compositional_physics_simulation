import os
import time
import argparse
import numpy as np

import torch
import torch.nn as nn
from torch.autograd import Variable
from torch_geometric.data import Data

from comp_physics.data.data_particles_gnn import load_data, prepare_input, normalize, denormalize
from comp_physics.utils_particles import calc_rigid_transform
from comp_physics.diffusion_models import PortableDiffusionModel
from comp_physics.models_particles import (
    DPIEBMWrapperBatch,
    DPINetGNNEBMComp,
    Extended_DPINetGNNEBMComp,
    GNN4DPI,
    GNN4DPI_Wrapper,
    create_rigid_ebm,
)
from comp_physics.models import EBMDiffModel, MLPModel
from comp_physics.sampling import pyg_particle_sampling
from comp_physics.diffusion.composable_diffusion.model_creation import (
    Sampler_create_gaussian_diffusion,
)


options = {
    "learn_sigma": False,
    "noise_schedule": "linear",
}

parser = argparse.ArgumentParser()
parser.add_argument("--pstep", type=int, default=2)
parser.add_argument("--env", default="")
parser.add_argument("--time_step", type=int, default=0)
parser.add_argument("--time_step_clip", type=int, default=0)
parser.add_argument("--dt", type=float, default=1.0 / 60.0)
parser.add_argument("--nf_relation", type=int, default=300)
parser.add_argument("--nf_particle", type=int, default=200)
parser.add_argument("--nf_effect", type=int, default=200)
parser.add_argument("--outf", default="files")
parser.add_argument("--dataf", default="data")
parser.add_argument("--evalf", default="eval")
parser.add_argument("--modelf", default="",
                    help="Path to checkpoint .pth (required)")
parser.add_argument("--eval", type=int, default=1)
parser.add_argument("--verbose_data", type=int, default=0)
parser.add_argument("--verbose_model", type=int, default=0)
parser.add_argument("--debug", type=int, default=0)

parser.add_argument("--n_instances", type=int, default=0)
parser.add_argument("--n_stages", type=int, default=0)
parser.add_argument("--n_his", type=int, default=0)

parser.add_argument("--shape_state_dim", type=int, default=14)
parser.add_argument("--attr_dim", type=int, default=0)
parser.add_argument("--state_dim", type=int, default=0)
parser.add_argument("--position_dim", type=int, default=0)
parser.add_argument("--relation_dim", type=int, default=0)

parser.add_argument("--num_steps", type=int, default=30)
parser.add_argument("--steps", type=int, default=5,
                    help="Inner sampling steps per diffusion timestep in pyg_particle_sampling")
parser.add_argument("--seed", type=int, default=42)

parser.add_argument("--model_type", default="dpi-gnn-ebm-comp")
parser.add_argument("--model_num_layers", type=int, default=4)
parser.add_argument("--model_h_dim", type=int, default=128)
parser.add_argument("--model_emb_dim", type=int, default=128)
parser.add_argument("--model_widen", type=int, default=2)

parser.add_argument("--timestep_predict", type=int, default=1)
parser.add_argument("--contrastive", default=False)
parser.add_argument(
    "--gate_rigid_contact", type=int, default=0,
    help="If 1, zero physical rigid velocities when a rigid instance has no fluid neighbor edge",
)

parser.add_argument("--latent_size", type=int, default=128)
parser.add_argument("--mlp_hidden_size", type=int, default=128)
parser.add_argument("--mlp_num_hidden_layers", type=int, default=2)
parser.add_argument("--num_message_passing_steps", type=int, default=10)

parser.add_argument(
    "--plot_vispy", type=int, default=1,
    help="If 1, render rollout GIFs with VisPy after evaluation",
)
parser.add_argument(
    "--export_sim", type=int, default=0,
    help="If 1, save per-rollout sim_data.npz for offline PyFleX rendering "
         "(avoids torch_geometric / pyflex import collision)",
)

args = parser.parse_args()
assert args.num_steps == 30, "Only support 30 steps diffusion for now"

_SUPPORTED = ("dpi-gnn-ebm-comp", "dpi-comp+gn-ebm")
if args.model_type not in _SUPPORTED:
    raise AssertionError(
        "Supported model_type=%s (got %r)." % (_SUPPORTED, args.model_type)
    )

phases_dict = dict()

if args.env == 'FluidFall':
    env_idx = 4
    data_names = ['positions', 'velocities']

    # object states:
    # [x, y, z, xdot, ydot, zdot]
    args.state_dim = 6
    args.position_dim = 3

    # object attr:
    # [fluid]
    args.attr_dim = 1

    # relation attr:
    # [none]
    args.relation_dim = 1

    args.time_step = 121
    args.time_step_clip = 5
    args.n_instance = 1
    args.n_stages = 1

    args.neighbor_radius = 0.08

    phases_dict["instance_idx"] = [0, 189]
    phases_dict["root_num"] = [[]]
    phases_dict["instance"] = ['fluid']
    phases_dict["material"] = ['fluid']

    args.outf = 'dump_FluidFall/' + args.outf
    args.evalf = 'dump_FluidFall/' + args.evalf

elif args.env == 'BoxBath':
    env_idx = 1
    data_names = ['positions', 'velocities', 'clusters']

    # object states:
    # [x, y, z, xdot, ydot, zdot]
    args.state_dim = 6
    args.position_dim = 3

    # object attr:
    # [rigid, fluid, root_0]
    args.attr_dim = 3

    # relation attr:
    # [none]
    args.relation_dim = 1

    args.time_step = 151
    args.time_step_clip = 0
    args.n_instance = 2
    args.n_stages = 4

    args.neighbor_radius = 0.08

    # ball, fluid
    phases_dict["instance_idx"] = [0, 64, 1024]
    phases_dict["root_num"] = [[8], []]
    phases_dict["root_sib_radius"] = [[0.4], []]
    phases_dict["root_des_radius"] = [[0.08], []]
    phases_dict["root_pstep"] = [[args.pstep], []]
    phases_dict["instance"] = ['cube', 'fluid']
    phases_dict["material"] = ['rigid', 'fluid']

    args.outf = 'dump_BoxBath/' + args.outf
    args.evalf = 'dump_BoxBath/' + args.evalf

    args.norm_stats = [
        (np.array([-0.00478255, -0.00498875, -0.0133188]), np.array([1.2532773,  1.094787,   0.40462637])),
        (np.array([-3.29416728, -4.32553291, -4.90279722]), np.array([4.44181681, 4.43340874, 5.24827719]))
    ]

elif 'BoxBath' in args.env:
    # PyFleX scene indices (see PyFleX/bindings/pyflex.cpp g_scenes):
    # 1=BoxBath, 10=BoxBath10x10, 11=BoxBath12x12
    if args.env == 'BoxBath10x10':
        env_idx = 10
    elif args.env == 'BoxBath12x12':
        env_idx = 11
    else:
        raise AssertionError(
            "Unsupported box bath env %s (supported: BoxBath, BoxBath10x10, BoxBath12x12)" % args.env)
    data_names = ['positions', 'velocities', 'clusters']

    # object states:
    # [x, y, z, xdot, ydot, zdot]
    args.state_dim = 6
    args.position_dim = 3

    # object attr:
    # [rigid, fluid, root_0]
    args.attr_dim = 3

    # relation attr:
    # [none]
    args.relation_dim = 1

    args.time_step = 151
    args.time_step_clip = 0
    args.n_instance = 2
    args.n_stages = 4

    args.neighbor_radius = 0.08

    if args.env == 'BoxBath10x10':
        BOX_DIM = 4 # 4
        BOX_VOL = BOX_DIM * BOX_DIM * BOX_DIM
        PARTICLES = 1500 + BOX_VOL
    elif args.env == 'BoxBath12x12':
        BOX_DIM = 4 # 4
        BOX_VOL = BOX_DIM * BOX_DIM * BOX_DIM
        PARTICLES = 2160 + BOX_VOL
    else:
        raise AssertionError(
            "Unsupported box bath env %s (supported: BoxBath, BoxBath10x10, BoxBath12x12)" % args.env)

    # ball, fluid
    phases_dict["instance_idx"] = [0, BOX_VOL, PARTICLES]
    phases_dict["root_num"] = [[8], []]
    phases_dict["root_sib_radius"] = [[0.4], []]
    phases_dict["root_des_radius"] = [[0.08], []]
    phases_dict["root_pstep"] = [[args.pstep], []]
    phases_dict["instance"] = ['cube', 'fluid']
    phases_dict["material"] = ['rigid', 'fluid']

    args.outf = 'dump_' + args.env + '/' + args.outf
    args.evalf = 'dump_' + args.env + '/' + args.evalf

    args.norm_stats = [
        (np.array([-0.00478255, -0.00498875, -0.0133188]), np.array([1.2532773,  1.094787,   0.40462637])),
        (np.array([-3.29416728, -4.32553291, -4.90279722]), np.array([4.44181681, 4.43340874, 5.24827719]))
    ]

elif args.env == 'FluidShake':
    env_idx = 6
    data_names = ['positions', 'velocities', 'shape_quats', 'scene_params']

    height = 1.0
    border = 0.025
    args.fluid_height = height
    args.fluid_border = border

    # object states:
    # [x, y, z, xdot, ydot, zdot]
    args.state_dim = 6
    args.position_dim = 3

    # object attr:
    # [fluid, wall_0, wall_1, wall_2, wall_3, wall_4]
    # wall_0: floor
    # wall_1: left
    # wall_2: right
    # wall_3: back
    # wall_4: front
    args.attr_dim = 6

    # relation attr:
    # [none]
    args.relation_dim = 1

    args.n_instance = 1
    args.time_step = 301
    args.time_step_clip = 0
    args.n_stages = 2

    args.neighbor_radius = 0.08

    phases_dict["root_num"] = [[]]
    phases_dict["instance"] = ["fluid"]
    phases_dict["material"] = ["fluid"]

    args.outf = 'dump_FluidShake/' + args.outf
    args.evalf = 'dump_FluidShake/' + args.evalf

elif args.env == 'RiceGrip':
    env_idx = 5
    data_names = ['positions', 'velocities', 'shape_quats', 'clusters', 'scene_params']

    args.n_his = 3

    # object state:
    # [rest_x, rest_y, rest_z, rest_xdot, rest_ydot, rest_zdot,
    #  x, y, z, xdot, ydot, zdot, quat.x, quat.y, quat.z, quat.w]
    args.state_dim = 16 + 6 * args.n_his
    args.position_dim = 6

    # object attr:
    # [fluid, root, gripper_0, gripper_1,
    #  clusterStiffness, clusterPlasticThreshold, clusterPlasticCreep]
    args.attr_dim = 7

    # relation attr:
    # [none]
    args.relation_dim = 1

    args.n_instance = 1
    args.time_step = 41
    args.time_step_clip = 0
    args.n_stages = 4

    args.neighbor_radius = 0.08
    args.n_roots = 30

    phases_dict["root_num"] = [[args.n_roots]]
    phases_dict["root_sib_radius"] = [[5.0]]
    phases_dict["root_des_radius"] = [[0.2]]
    phases_dict["root_pstep"] = [[args.pstep]]
    phases_dict["instance"] = ["rice"]
    phases_dict["material"] = ["fluid"]

    args.outf = 'dump_RiceGrip/' + args.outf
    args.evalf = 'dump_RiceGrip/' + args.evalf

else:
    raise AssertionError("Unsupported env")


args.outf = args.outf + '_' + args.env
args.evalf = args.evalf + '_' + args.env
args.dataf = args.dataf + '_' + args.env

print(args)


print("Loading stored stat from %s" % args.dataf)
stat_path = os.path.join(args.dataf, 'stat.h5')
stat = load_data(data_names[:2], stat_path)
for i in range(len(stat)):
    stat[i] = stat[i][-args.position_dim:, :]
    # print(data_names[i], stat[i].shape)



use_gpu = torch.cuda.is_available()
device = torch.device("cuda" if use_gpu else "cpu")

diffusion = Sampler_create_gaussian_diffusion(
    steps=args.num_steps,
    learn_sigma=options["learn_sigma"],
    noise_schedule=options["noise_schedule"],
    timestep_respacing=str(args.num_steps),
)

ebm_rigid = create_rigid_ebm(args)
tp = 3 * args.timestep_predict
mlp_inter = MLPModel(
    n_steps=args.num_steps,
    n_steps_annealed=None,
    n_layers=args.model_num_layers,
    x_dim=(tp * 2) + 6 + 9,
    h_dim=args.model_h_dim,
    out_dim=(tp * 2) + 6 + 9,
    emb_dim=args.model_emb_dim,
    widen=args.model_widen,
    annealed_landscape=None,
)
ebm_inter = EBMDiffModel(mlp_inter)
mlp_self = MLPModel(
    n_steps=args.num_steps,
    n_steps_annealed=None,
    n_layers=args.model_num_layers,
    x_dim=tp + 3,
    h_dim=args.model_h_dim,
    out_dim=tp + 3,
    emb_dim=args.model_emb_dim,
    widen=args.model_widen,
    annealed_landscape=None,
)
ebm_self = EBMDiffModel(mlp_self)
mlp_wall = MLPModel(
    n_steps=args.num_steps,
    n_steps_annealed=None,
    n_layers=args.model_num_layers,
    x_dim=tp + 6,
    h_dim=args.model_h_dim,
    out_dim=tp + 6,
    emb_dim=args.model_emb_dim,
    widen=args.model_widen,
    annealed_landscape=None,
)
ebm_wall = EBMDiffModel(mlp_wall)

# dpi-gnn-ebm-comp and dpi-comp+gn-ebm share the same DPI backbone
base = DPINetGNNEBMComp(
    ebm_inter,
    ebm_self,
    ebm_rigid,
    ebm_wall,
    args,
    stat,
    phases_dict,
    residual=True,
    use_gpu=use_gpu,
)

if args.model_type == "dpi-comp+gn-ebm":
    # Fine-trained model: DPINetGNNEBMComp + GNN4DPI under Extended_DPINetGNNEBMComp
    gn_ = GNN4DPI(
        args,
        stat,
        phases_dict,
        hidden_dim=128,
        output_dim=3,
        residual=True,
        use_gpu=use_gpu,
        num_steps=args.num_steps,
        input_node_size=args.state_dim + args.attr_dim + (3 * args.timestep_predict),
    )
    gn_ = GNN4DPI_Wrapper(gn_)
    base = Extended_DPINetGNNEBMComp(base, gn_)

port_diff = PortableDiffusionModel(
    base,
    diffusion,
    None,
    annealed_landscape=False,
    contrastive=args.contrastive == "True",
)
model = DPIEBMWrapperBatch(diffusion, port_diff)

if not args.modelf:
    raise AssertionError("Pass --modelf /path/to/checkpoint.pth")
print("Loading saved ckp from %s" % args.modelf)
model.load_state_dict(torch.load(args.modelf, map_location=device))
model.eval()
model = model.portable_diff
if use_gpu:
    model = model.cuda()

cached_pred = None

def inference(n_particles, data, step=0):
    global cached_pred
    if step % args.timestep_predict == 0:
        pred = pyg_particle_sampling(
            data,
            diffusion,
            sampler=None,
            clip_denoised=True,
            model=model,
            shape=(n_particles, 3 * args.timestep_predict),
            annealed_timestep=None,
            gd_num_particles=1,
            model_kwargs=None,
            device=device,
            steps=args.steps,
        )
        vels = pred.view(-1, 3 * args.timestep_predict)
        cached_pred = vels.clone()
        vels = vels[:, :3]
    else:
        t = step % args.timestep_predict
        vels = cached_pred[:, t * 3 : t * 3 + 3]
    return vels


def gate_rigid_velocities_physical(vels, batch, instance_idx, materials):
    """Zero *physical* velocities for rigid instances with no fluid contact.

    Must run after denormalize: normalized 0 is not rest under minmax.
    """
    rigid_mask = batch.x[:, 0] == 1
    ei = batch.edge_index
    in_contact = torch.zeros(batch.num_nodes, dtype=torch.bool, device=batch.x.device)
    if ei.numel() > 0:
        is_rf = rigid_mask[ei[0]] ^ rigid_mask[ei[1]]
        if is_rf.any():
            in_contact[ei[0][is_rf]] = True
            in_contact[ei[1][is_rf]] = True

    for i, mat in enumerate(materials):
        if mat != "rigid":
            continue
        st, ed = instance_idx[i], instance_idx[i + 1]
        if not bool(in_contact[st:ed].any().item()):
            vels[st:ed] = 0
    return vels


def compute_total_momentum(vels, masses=None):
    """
    vels: (N, 3)
    masses: (N,) or None
    """
    if masses is None:
        return np.sum(vels, axis=0)
    return np.sum(vels * masses[:, None], axis=0)


def momentum_error(pred_vels, gt_vels, masses=None, eps=1e-8):
    """
    Returns:
        abs_err: ||P_pred - P_gt||
        rel_err: ||P_pred - P_gt|| / ||P_gt||
        per_axis_err: |P_pred - P_gt| (x,y,z)
    """
    P_pred = compute_total_momentum(pred_vels, masses)
    P_gt   = compute_total_momentum(gt_vels, masses)

    diff = P_pred - P_gt
    abs_err = np.linalg.norm(diff)
    rel_err = abs_err / (np.linalg.norm(P_gt) + eps)

    return abs_err, rel_err, np.abs(diff)


criterionMSE = nn.MSELoss()


infos = np.arange(30)

#import pyflex
#pyflex.init()

recs = []
all_mse = []
list_wall_clock = []

for idx in range(0, len(infos)):

    if idx < 2:
        continue

    print("Rollout %d / %d" % (idx, len(infos)))
    des_dir = os.path.join(args.evalf, 'rollout_%d' % idx)
    os.system('mkdir -p ' + des_dir)

    mse_per_step = []
    momentum_abs_per_step = []
    momentum_rel_per_step = []
    momentum_axis_per_step = []
    gt_momentum_abs_per_step = []
    gt_momentum_rel_per_step = []
    gt_momentum_axis_per_step = []

    # ground truth
    for step in range(args.time_step - 1):
        data_path = os.path.join(args.dataf, 'valid', str(infos[idx]), str(step) + '.h5')
        data_nxt_path = os.path.join(args.dataf, 'valid', str(infos[idx]), str(step + 1) + '.h5')

        data = load_data(data_names, data_path)
        data_nxt = load_data(data_names, data_nxt_path)
        velocities_nxt = data_nxt[1]

        if 'BoxBath' in args.env:
            positions, velocities, clusters = data
            if step == 0:
                n_shapes = 0
                scene_params = np.zeros(1)
        elif args.env == 'FluidFall':
            positions, velocities = data
            if step == 0:
                n_shapes = 0
                scene_params = np.zeros(1)
        elif args.env == 'RiceGrip':
            positions, velocities, shape_quats, clusters, scene_params = data
            if step == 0:
                n_shapes = shape_quats.shape[0]
        elif args.env == 'FluidShake':
            positions, velocities, shape_quats, scene_params = data
            if step == 0:
                n_shapes = shape_quats.shape[0]
        else:
            raise AssertionError("Unsupported env")

        if step == 0:
            count_nodes = positions.shape[0]
            n_particles = count_nodes - n_shapes
            print("n_particles", n_particles)
            print("n_shapes", n_shapes)

            p_gt = np.zeros((args.time_step - 1, n_particles + n_shapes, args.position_dim))
            s_gt = np.zeros((args.time_step - 1, n_shapes, args.shape_state_dim))
            v_nxt_gt = np.zeros((args.time_step - 1, n_particles + n_shapes, args.position_dim))

            p_pred = np.zeros((args.time_step - 1, n_particles + n_shapes, args.position_dim))

        # Use stored frame positions (not Euler integration) for faithful GT render/export.
        p_gt[step] = positions[:, -args.position_dim:]
        v_nxt_gt[step] = velocities_nxt[:, -args.position_dim:]

        # print(step, np.sum(np.abs(v_nxt_gt[step, :args.n_particles])))
        if args.env == 'RiceGrip' or args.env == 'FluidShake':
            s_gt[step, :, :3] = positions[n_particles:, :3]
            s_gt[step, :, 3:6] = p_gt[max(0, step-1), n_particles:, :3]
            s_gt[step, :, 6:10] = data[2]
            s_gt[step, :, 10:] = data[2]

    # model rollout
    data_path = os.path.join(args.dataf, 'valid', str(infos[idx]), '0.h5')
    data = load_data(data_names, data_path)

    for step in range(args.time_step - 1):

        t_start = time.perf_counter()

        if step % 10 == 0:
            print("Step %d / %d" % (step, args.time_step - 1))

        p_pred[step] = data[0]

        if args.env == 'RiceGrip' and step == 0:
            data[0] = p_gt[step + 1].copy()
            data[1] = np.concatenate([v_nxt_gt[step]] * (args.n_his + 1), 1)
            continue

        # st_time = time.time()
        attr, state, rels, n_particles, n_shapes, instance_idx = \
                prepare_input(data, stat, args, phases_dict, args.verbose_data, normalization='minmax', include_rigid_rels=True)

        Ra, node_r_idx, node_s_idx, pstep = rels[3], rels[4], rels[5], rels[6]

        Rr, Rs = [], []
        for j in range(len(rels[0])):
            Rr_idx, Rs_idx, values = rels[0][j], rels[1][j], rels[2][j]
            Rr.append(torch.sparse.FloatTensor(
                Rr_idx, values, torch.Size([node_r_idx[j].shape[0], Ra[j].size(0)])))
            Rs.append(torch.sparse.FloatTensor(
                Rs_idx, values, torch.Size([node_s_idx[j].shape[0], Ra[j].size(0)])))

        Rrj = Rr[0].coalesce()
        Rsj = Rs[0].coalesce()
        Rr_idx = Rrj.indices()
        Rs_idx = Rsj.indices()
        Rr_col = Rr_idx[1]
        Rs_col = Rs_idx[1]
        Rr_order = torch.argsort(Rr_col)
        Rs_order = torch.argsort(Rs_col)
        receivers = Rr_idx[0][Rr_order]
        senders   = Rs_idx[0][Rs_order]
        edge_index = torch.stack([senders, receivers], dim=0)
        x = torch.cat((attr, state), dim=-1)

        batch = Data(
            x=x[:n_particles],
            edge_index=edge_index,
            batch=torch.zeros(n_particles, dtype=torch.long),
            #y=label,
        )
        batch = batch.to(device)

        with torch.set_grad_enabled(False):
            
            vels = inference(n_particles, batch, step)

            if args.debug:
                data_nxt_path = os.path.join(args.dataf, 'valid', str(infos[idx]), str(step + 1) + '.h5')
                data_nxt = normalize(load_data(data_names, data_nxt_path), stat, args, type='minmax')
                label = Variable(torch.FloatTensor(data_nxt[1][:n_particles]).cuda())
                # print(label)
                loss = np.sqrt(criterionMSE(vels, label).item())
                print(loss)

        vels = denormalize(
            [vels.data.cpu().numpy(), vels.data.cpu().numpy()], 
            [stat[1], stat[1]], 
            args, 
            type='minmax')[1]

        if args.gate_rigid_contact:
            vels = gate_rigid_velocities_physical(
                vels, batch, instance_idx, phases_dict["material"])

        if args.env == 'RiceGrip' or args.env == 'FluidShake':
            vels = np.concatenate([vels, v_nxt_gt[step, n_particles:]], 0)

        cur_x = data[0]
        next_pos = data[0] + vels * args.dt

        NUM_RIG = 1
        for num_rigid in range(NUM_RIG):

            # Comment this to use the predicted positions for rigid body integration
            next_pos[(num_rigid * 64):(num_rigid * 64) + 64] = p_gt[step][(num_rigid * 64):(num_rigid * 64) + 64]
            
            R, T = calc_rigid_transform(
                cur_x[(num_rigid * 64):(num_rigid * 64) + 64], 
                next_pos[(num_rigid * 64):(num_rigid * 64) + 64]
            )
            next_pos[(num_rigid * 64):(num_rigid * 64) + 64] = (np.dot(R, cur_x[(num_rigid * 64):(num_rigid * 64) + 64].T) + T).T
        data[0] = next_pos
        
        if args.env == 'RiceGrip':
            data[1][:, args.position_dim:] = data[1][:, :-args.position_dim]
        data[1][:, :args.position_dim] = vels

        if args.debug:
            data[0] = p_gt[step + 1].copy()
            data[1][:, :args.position_dim] = v_nxt_gt[step]

        mse = np.sqrt(np.mean(p_gt[step][:n_particles] - data[0][:n_particles]) ** 2)
        mse_per_step.append(mse)
        print(f"MSE step {step}: {mse}")

        # === Momentum conservation evaluation ===
        gt_vels_particles = v_nxt_gt[step][:n_particles]   # GT velocities
        pred_vels_particles = vels[:n_particles]           # Predicted velocities
        mom_abs, mom_rel, mom_axis = momentum_error(
            pred_vels_particles,
            gt_vels_particles,
            masses=None  # set array here if you have per-particle masses
        )
        momentum_abs_per_step.append(mom_abs)
        momentum_rel_per_step.append(mom_rel)
        momentum_axis_per_step.append(mom_axis)
        print(f"Momentum step {step} | abs: {mom_abs:.6e} | rel: {mom_rel:.6e} | axis drift [x y z]: {mom_axis}")

        gt_vels_particles = v_nxt_gt[step - 1][:n_particles]   # GT velocities
        pred_vels_particles = v_nxt_gt[step][:n_particles]   # GT velocities
        mom_abs, mom_rel, mom_axis = momentum_error(
            pred_vels_particles,
            gt_vels_particles,
            masses=None  # set array here if you have per-particle masses
        )
        gt_momentum_abs_per_step.append(mom_abs)
        gt_momentum_rel_per_step.append(mom_rel)
        gt_momentum_axis_per_step.append(mom_axis)
        print(f"GT Momentum step {step} | abs: {mom_abs:.6e} | rel: {mom_rel:.6e} | axis drift [x y z]: {mom_axis}")

        wall_clock = time.perf_counter() - t_start
        list_wall_clock.append(wall_clock)
        print(
            f"wall clock timestep : {wall_clock:.6f}s | "
            f"mean {np.mean(list_wall_clock):.6f}s ± {np.std(list_wall_clock):.6f}s"
        )

    rollout_mse = np.mean(mse_per_step)
    rollout_std = np.std(mse_per_step)
    all_mse += mse_per_step
    print(f"MSE for rollout {idx}: {rollout_mse:.6f} ± {rollout_std:.6f}")
    all_rollout_mse = np.mean(all_mse)
    all_rollout_std = np.std(all_mse)
    print(f"MSE for all {idx}: {all_rollout_mse:.6f} ± {all_rollout_std:.6f}")
    rollout_mom_abs = np.mean(momentum_abs_per_step)
    rollout_mom_rel = np.mean(momentum_rel_per_step)
    rollout_mom_axis = np.mean(np.stack(momentum_axis_per_step), axis=0)
    print(f"Momentum | abs: {rollout_mom_abs:.6e} | rel: {rollout_mom_rel:.6e}")
    print(f"Momentum axis drift [x y z]: {rollout_mom_axis}")
    gt_rollout_mom_abs = np.mean(gt_momentum_abs_per_step)
    gt_rollout_mom_rel = np.mean(gt_momentum_rel_per_step)
    gt_rollout_mom_axis = np.mean(np.stack(gt_momentum_axis_per_step), axis=0)
    print(f"GT Momentum | abs: {gt_rollout_mom_abs:.6e} | rel: {gt_rollout_mom_rel:.6e}")
    print(f"GT Momentum axis drift [x y z]: {gt_rollout_mom_axis}")

    # Export rollout arrays for offline PyFleX rendering (separate process / env).
    if args.export_sim:
        sim_path = os.path.join(des_dir, "sim_data.npz")
        np.savez_compressed(
            sim_path,
            env=np.asarray(args.env),
            env_idx=np.int32(env_idx),
            n_particles=np.int32(n_particles),
            n_shapes=np.int32(n_shapes),
            position_dim=np.int32(args.position_dim),
            shape_state_dim=np.int32(args.shape_state_dim),
            time_step=np.int32(args.time_step),
            scene_params=np.asarray(scene_params, dtype=np.float64),
            p_gt=p_gt.astype(np.float32),
            p_pred=p_pred.astype(np.float32),
            s_gt=s_gt.astype(np.float32),
            height=np.float64(getattr(args, "fluid_height", 1.0)),
            border=np.float64(getattr(args, "fluid_border", 0.025)),
        )
        print(f"Exported simulation data: {sim_path}")

    # After all rollout computations (VisPy optional; PyFleX via render_particles_pyflex.py)

    if args.plot_vispy:
        import vispy.scene
        import vispy.io
        from vispy import app
        from vispy.visuals import transforms
        import imageio

        # MODIFIED: Increased particle size from 0.01 to 0.05 for better visibility
        particle_size = 0.05
        PLOT_WALL = True  # set False to hide back / left / right wall boxes in VisPy
        WALL_COLOR = [0.0, 0.0, 0.0, 0.0]  # RGBA for all wall box faces in VisPy
        FLOOR_COLOR = [0.75, 0.75, 0.78, 1.0]  # light floor for depth against soft bg
        border = 0.025
        height = 1.3
        y_rotate_deg = -45.0

        def y_rotate(obj, deg=y_rotate_deg):
            tr = vispy.visuals.transforms.MatrixTransform()
            tr.rotate(deg, (0, 1, 0))
            obj.transform = tr

        shift_z = 1.5

        def add_floor(v):
            floor_length = 3.0
            w, h, d = floor_length, floor_length, border
            b1 = vispy.scene.visuals.Box(width=w, height=h, depth=d,
                                        color=FLOOR_COLOR, edge_color='black')
            y_rotate(b1)
            v.add(b1)

            # adjust floor position
            mesh_b1 = b1.mesh.mesh_data
            v1 = mesh_b1.get_vertices()
            c1 = np.array([0., -particle_size - border + 0.08, shift_z], dtype=np.float32)
            mesh_b1.set_vertices(np.add(v1, c1))

            mesh_border_b1 = b1.border.mesh_data
            vv1 = mesh_border_b1.get_vertices()
            cc1 = np.array([0., -particle_size - border + 0.1, shift_z], dtype=np.float32)
            mesh_border_b1.set_vertices(np.add(vv1, cc1))

        def add_walls(v):
            wall_height = 1.5
            wall_thickness = border
            floor_length = 3.0
            
            # Back wall (perpendicular to Z axis)
            back_wall = vispy.scene.visuals.Box(
                width=floor_length,
                height=wall_thickness,
                depth=wall_height,
                color=WALL_COLOR,
                edge_color=WALL_COLOR,  # same as face to hide edge
            )
            y_rotate(back_wall)
            v.add(back_wall)

            mesh_back = back_wall.mesh.mesh_data
            v_back = mesh_back.get_vertices()

            # place it behind the particles at shift_z
            c_back = np.array([0.6, wall_height/2 - particle_size - border + 0.09, 0.06], dtype=np.float32)
            mesh_back.set_vertices(np.add(v_back, c_back))

            mesh_border_back = back_wall.border.mesh_data
            vv_back = mesh_border_back.get_vertices()
            mesh_border_back.set_vertices(np.add(vv_back, c_back))

            # Left wall (perpendicular to X axis)
            left_wall = vispy.scene.visuals.Box(
                width=wall_thickness, 
                height=floor_length, 
                depth=wall_height,
                color=WALL_COLOR, 
                edge_color='black'
            )
            y_rotate(left_wall)
            v.add(left_wall)
            
            mesh_left = left_wall.mesh.mesh_data
            v_left = mesh_left.get_vertices()
            #c_left = np.array([-floor_length/2, wall_height/2 - particle_size - border, 0.], dtype=np.float32)
            c_left = np.array([-0.02, wall_height/2 - particle_size - border + 0.11, shift_z], dtype=np.float32)
            mesh_left.set_vertices(np.add(v_left, c_left))
            
            mesh_border_left = left_wall.border.mesh_data
            vv_left = mesh_border_left.get_vertices()
            mesh_border_left.set_vertices(np.add(vv_left, c_left))
            
            # Right wall (perpendicular to X axis)
            right_wall = vispy.scene.visuals.Box(
                width=wall_thickness, 
                height=floor_length, 
                depth=wall_height,
                color=WALL_COLOR, 
                edge_color='black'
            )
            y_rotate(right_wall)
            v.add(right_wall)
            
            mesh_right = right_wall.mesh.mesh_data
            v_right = mesh_right.get_vertices()
            #c_right = np.array([floor_length/2, wall_height/2 - particle_size - border, 0.], dtype=np.float32)
            c_right = np.array([1.21, wall_height/2 - particle_size - border + 0.11, shift_z], dtype=np.float32)
            mesh_right.set_vertices(np.add(v_right, c_right))
            
            mesh_border_right = right_wall.border.mesh_data
            vv_right = mesh_border_right.get_vertices()
            mesh_border_right.set_vertices(np.add(vv_right, c_right))



        def add_box(v, w=0.1, h=0.1, d=0.1, x=0.0, y=0.0, z=0.0):
            b = vispy.scene.visuals.Box(width=w, height=h, depth=d,
                                        color=[0.8, 0.8, 0.8, 1], edge_color='black')
            y_rotate(b)
            v.add(b)
            mesh_b = b.mesh.mesh_data
            vtx = mesh_b.get_vertices()
            shift = np.array([x, y, z], dtype=np.float32)
            mesh_b.set_vertices(np.add(vtx, shift))
            mesh_border_b = b.border.mesh_data
            vv = mesh_border_b.get_vertices()
            mesh_border_b.set_vertices(np.add(vv, shift))
            return b

        # set up VisPy canvas
        canvas = vispy.scene.SceneCanvas(keys='interactive', show=False, bgcolor='#e8e8e8', size=(800, 600))
        view = canvas.central_widget.add_view()
        view.camera = vispy.scene.cameras.TurntableCamera(fov=50, azimuth=45, elevation=15, distance=2.3, up='+y')
        view.camera.center = (0.8, 0.2, 0)

        # add floor / environment
        if PLOT_WALL:
            add_floor(view)
            add_walls(view)

        # initialize particle renderer
        p_vis = vispy.scene.visuals.Markers()
        p_vis.antialias = 0
        y_rotate(p_vis)
        view.add(p_vis)

        # directory setup
        vispy_dir = os.path.join(args.evalf, "vispy")
        os.makedirs(vispy_dir, exist_ok=True)

        vis_length = args.time_step - 1
        print(f"Rendering {vis_length} steps for VisPy...")

        gt_imgs, pred_imgs = [], []

        # render GT and prediction frames
        for step in range(vis_length):
            # --- Ground Truth ---
            p_curr_gt = p_gt[step, :n_particles, -3:] if args.env == 'RiceGrip' else p_gt[step, :n_particles]
            
            # MODIFIED: Create color array with red for rigid body (first 64 particles) and blue-gray for fluid
            colors_gt = np.ones((n_particles, 4))
            colors_gt[:64] = [1.0, 0.0, 0.0, 1.0]  # Red for rigid body cube
            colors_gt[64:] = [0.45, 0.55, 0.7, 1.0]  # Blue-gray for fluid particles
            
            p_vis.set_data(p_curr_gt, face_color=colors_gt, edge_color=None, size=6.0)
            img = canvas.render()
            gt_path = os.path.join(vispy_dir, f"gt_{idx}_{step}.png")
            vispy.io.write_png(gt_path, img)
            gt_imgs.append(imageio.imread(gt_path))

            # --- Prediction ---
            p_curr_pred = p_pred[step, :n_particles, -3:] if args.env == 'RiceGrip' else p_pred[step, :n_particles]
            
            # MODIFIED: Create color array with red for rigid body (first 64 particles) and blue-gray for fluid
            colors_pred = np.ones((n_particles, 4))
            colors_pred[:64] = [1.0, 0.0, 0.0, 1.0]  # Red for rigid body cube
            colors_pred[64:] = [0.45, 0.55, 0.7, 1.0]  # Blue-gray for fluid particles
            
            p_vis.set_data(p_curr_pred, face_color=colors_pred, edge_color=None, size=6.0)
            img = canvas.render()
            pred_path = os.path.join(vispy_dir, f"pred_{idx}_{step}.png")
            vispy.io.write_png(pred_path, img)
            pred_imgs.append(imageio.imread(pred_path))

            print(f"Rendered step {step + 1}/{vis_length}")

        print("All frames rendered. Creating GIFs...")

        def _to_rgb(frames):
            out = []
            for f in frames:
                f = np.asarray(f)
                if f.ndim == 3 and f.shape[2] == 4:
                    f = f[:, :, :3]
                out.append(f)
            return out

        gt_frames = _to_rgb(gt_imgs)
        pred_frames = _to_rgb(pred_imgs)

        gt_gif_path = os.path.join(args.evalf, f"rollout_{idx}_vispy_gt.gif")
        pred_gif_path = os.path.join(args.evalf, f"rollout_{idx}_vispy_pred.gif")
        imageio.mimsave(gt_gif_path, gt_frames, fps=20)
        imageio.mimsave(pred_gif_path, pred_frames, fps=20)

        # --- Create GIF side-by-side comparison ---
        combined_frames = []
        for gt, pred in zip(gt_frames, pred_frames):
            h = min(gt.shape[0], pred.shape[0])
            gt = gt[:h, :, :]
            pred = pred[:h, :, :]
            frame = np.concatenate([gt, pred], axis=1)
            combined_frames.append(frame)

        gif_path = os.path.join(args.evalf, f"rollout_{idx}_vispy.gif")
        imageio.mimsave(gif_path, combined_frames, fps=20)

        print(f"✅ VisPy GIFs saved: {gt_gif_path}, {pred_gif_path}, {gif_path}")