import os
import random
import time
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader

from comp_physics.data.data_particles_gnn import PhysicsFleXDataset
from comp_physics.utils_particles import count_parameters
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
from comp_physics.diffusion.composable_diffusion.model_creation import (
    Sampler_create_gaussian_diffusion,
)


options = {
    "learn_sigma": False,
    "noise_schedule": "linear",
}

parser = argparse.ArgumentParser()
parser.add_argument("--pstep", type=int, default=2)
parser.add_argument("--n_rollout", type=int, default=0)
parser.add_argument("--time_step", type=int, default=0)
parser.add_argument("--time_step_clip", type=int, default=0)
parser.add_argument("--dt", type=float, default=1.0 / 60.0)
parser.add_argument("--nf_relation", type=int, default=300)
parser.add_argument("--nf_particle", type=int, default=200)
parser.add_argument("--nf_effect", type=int, default=200)
parser.add_argument("--env", default="")
parser.add_argument("--train_valid_ratio", type=float, default=0.9)
parser.add_argument("--outf", default="files")
parser.add_argument("--dataf", default="data")
parser.add_argument("--num_workers", type=int, default=10)
parser.add_argument("--preload_num_workers", type=int, default=8)
parser.add_argument("--gen_data", type=int, default=0)
parser.add_argument("--gen_stat", type=int, default=0)
parser.add_argument("--preload_data", type=int, default=1)
parser.add_argument("--log_per_iter", type=int, default=250)
parser.add_argument("--ckp_per_iter", type=int, default=50000)
parser.add_argument("--eval", type=int, default=0)
parser.add_argument("--verbose_data", type=int, default=0)
parser.add_argument("--verbose_model", type=int, default=0)

parser.add_argument("--n_instance", type=int, default=0)
parser.add_argument("--n_stages", type=int, default=0)
parser.add_argument("--n_his", type=int, default=0)

parser.add_argument("--n_epoch", type=int, default=1000)
parser.add_argument("--beta1", type=float, default=0.9)
parser.add_argument("--lr", type=float, default=0.0001)
parser.add_argument("--batch_size", type=int, default=2)
parser.add_argument("--forward_times", type=int, default=1)

parser.add_argument("--model_type", default="dpi-comp+gn-ebm")
parser.add_argument(
    "--chk", default="",
    help="Path to dpi-gnn-ebm-comp checkpoint (.pth) to load into the DPI backbone before attaching the GNN",
)
parser.add_argument(
    "--pretrained", default="",
    help="Path to a full dpi-comp+gn-ebm checkpoint (.pth) to resume (loads Extended model after GNN is attached)",
)
parser.add_argument(
    "--freeze_dpi", type=int, default=1,
    help="1 = freeze loaded DPI weights (train GNN only); 0 = fine-tune DPI + GNN",
)

parser.add_argument("--shape_state_dim", type=int, default=14)
parser.add_argument("--attr_dim", type=int, default=0)
parser.add_argument("--state_dim", type=int, default=0)
parser.add_argument("--position_dim", type=int, default=0)
parser.add_argument("--relation_dim", type=int, default=0)

parser.add_argument("--num_steps", type=int, default=30)
parser.add_argument("--seed", type=int, default=42)

parser.add_argument("--model_num_layers", type=int, default=4)
parser.add_argument("--model_h_dim", type=int, default=128)
parser.add_argument("--model_emb_dim", type=int, default=128)
parser.add_argument("--model_widen", type=int, default=2)

parser.add_argument("--timestep_predict", type=int, default=1)
parser.add_argument("--contrastive", default=False)

parser.add_argument("--latent_size", type=int, default=128)
parser.add_argument("--mlp_hidden_size", type=int, default=128)
parser.add_argument("--mlp_num_hidden_layers", type=int, default=2)
parser.add_argument("--num_message_passing_steps", type=int, default=10)

args = parser.parse_args()

print("========================>", args.contrastive)

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True


phases_dict = dict()

if args.env == 'FluidFall':
    args.n_rollout = 3000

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

elif args.env == 'BoxBath':
    args.n_rollout = 1000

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

    args.norm_stats = [
        (np.array([-0.00478255, -0.00498875, -0.0133188]), np.array([1.2532773,  1.094787,   0.40462637])),
        (np.array([-3.29416728, -4.32553291, -4.90279722]), np.array([4.44181681, 4.43340874, 5.24827719]))
    ]

elif args.env == 'FluidShake':
    args.n_rollout = 2000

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

elif args.env == 'RiceGrip':
    args.n_rollout = 5000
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
    args.n_roots = 30

    args.neighbor_radius = 0.08

    phases_dict["root_num"] = [[args.n_roots]]
    phases_dict["root_sib_radius"] = [[5.0]]
    phases_dict["root_des_radius"] = [[0.2]]
    phases_dict["root_pstep"] = [[args.pstep]]
    phases_dict["instance"] = ["rice"]
    phases_dict["material"] = ["fluid"]

    args.outf = 'dump_RiceGrip/' + args.outf

else:
    raise AssertionError("Unsupported env")


args.outf = args.outf + '_' + args.env
args.dataf = args.dataf + '_' + args.env

os.system('mkdir -p ' + args.outf)
os.system('mkdir -p ' + args.dataf)

# generate data
datasets = {phase: PhysicsFleXDataset(
        args, phase, phases_dict, args.verbose_data, 
        preload_data=bool(args.preload_data), 
        normalization='minmax',
        include_rigid_rels=True
    ) for phase in ['train', 'valid']}

for phase in ['train', 'valid']:
    if args.gen_data:
        datasets[phase].gen_data(args.env)
    else:
        datasets[phase].load_data(args.env)

use_gpu = torch.cuda.is_available()


_loader_workers = max(2, args.num_workers)
dataloaders = {x: DataLoader(
    datasets[x], batch_size=args.batch_size,
    shuffle=True if x == 'train' else False,
    num_workers=_loader_workers,
    persistent_workers=_loader_workers > 0,
    pin_memory=use_gpu,
    )
    for x in ['train', 'valid']}



if args.model_type != "dpi-comp+gn-ebm":
    raise AssertionError(
        "fine_train only supports model_type='dpi-comp+gn-ebm' (got %r)."
        % (args.model_type,)
    )
if not args.chk and not args.pretrained:
    raise AssertionError(
        "Pass --chk /path/to/dpi-gnn-ebm-comp.pth and/or "
        "--pretrained /path/to/dpi-comp+gn-ebm.pth"
    )

diffusion = Sampler_create_gaussian_diffusion(
    steps=args.num_steps,
    learn_sigma=options["learn_sigma"],
    noise_schedule=options["noise_schedule"],
    timestep_respacing=str(args.num_steps),
)

# Build DPINetGNNEBMComp backbone (optionally warm-start from --chk).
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
dpi_base = DPINetGNNEBMComp(
    ebm_inter,
    ebm_self,
    ebm_rigid,
    ebm_wall,
    args,
    datasets["train"].stat,
    phases_dict,
    residual=True,
    use_gpu=use_gpu,
)
port_diff = PortableDiffusionModel(
    dpi_base,
    diffusion,
    None,
    annealed_landscape=False,
    contrastive=False,
)
model = DPIEBMWrapperBatch(diffusion, port_diff)

if args.chk:
    print("Loading DPI-comp backbone from --chk %s" % args.chk)
    model.load_state_dict(torch.load(args.chk, map_location="cpu"))
elif args.pretrained:
    print("No --chk given; DPI backbone stays random until --pretrained is loaded")

gn_ = GNN4DPI(
    args,
    datasets["train"].stat,
    phases_dict,
    hidden_dim=128,
    output_dim=3,
    residual=True,
    use_gpu=use_gpu,
    num_steps=args.num_steps,
    input_node_size=args.state_dim + args.attr_dim + (3 * args.timestep_predict),
)
gn_ = GNN4DPI_Wrapper(gn_)
ebm_comp_ = model.portable_diff.net

if args.freeze_dpi:
    for param in ebm_comp_.parameters():
        param.requires_grad = False
    print("Frozen DPI weights (training GNN only)")
else:
    print("DPI weights left trainable (fine-tuning DPI + GNN)")

base = Extended_DPINetGNNEBMComp(ebm_comp_, gn_)
port_diff = PortableDiffusionModel(
    base,
    diffusion,
    None,
    annealed_landscape=False,
    contrastive=args.contrastive == "True",
)
model = DPIEBMWrapperBatch(diffusion, port_diff)

if args.pretrained:
    print("Loading full dpi-comp+gn-ebm from --pretrained %s" % args.pretrained)
    model.load_state_dict(torch.load(args.pretrained, map_location="cpu"))
    # Re-apply freeze after full load so DPI stays frozen if requested.
    if args.freeze_dpi:
        for param in model.portable_diff.net.dpi_ebm_comp.parameters():
            param.requires_grad = False

print("Trainable parameters: %d" % count_parameters(model))

criterionMSE = nn.MSELoss()
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=args.lr,
    weight_decay=0,
)

if use_gpu:
    model = model.cuda()
    criterionMSE = criterionMSE.cuda()

st_epoch = 0
best_valid_loss = np.inf
epoch_times = []

for epoch in range(st_epoch, args.n_epoch):
    epoch_start_time = time.time()
    phases = ["train", "valid"] if args.eval == 0 else ["valid"]
    for phase in phases:
        model.train(phase == "train")
        losses = 0.0
        losses_mse = 0.0
        losses_energy = 0.0
        for i, data in enumerate(dataloaders[phase]):
            data = data.cuda(non_blocking=True)
            with torch.set_grad_enabled(phase == "train"):
                loss_mse, loss_energy = model.loss(data)
                loss = loss_mse + loss_energy

            losses += loss.item()
            losses_mse += loss_mse.item()
            losses_energy += loss_energy.item()

            if phase == "train":
                if i % args.forward_times == 0:
                    optimizer.zero_grad()
                scaled_loss = loss / args.forward_times
                scaled_loss.backward()
                if (i + 1) % args.forward_times == 0:
                    optimizer.step()

            if i % args.log_per_iter == 0:
                print(
                    "%s [%d/%d][%d/%d] Loss: %.6f, Agg: %.6f"
                    % (phase, epoch, args.n_epoch, i, len(dataloaders[phase]),
                       loss.item(), losses / (i + 1))
                )
                print(
                    "    Loss MSE: %.6f, Loss Energy: %.6f"
                    % (loss_mse, loss_energy)
                )
                epoch_duration = time.time() - epoch_start_time
                epoch_times.append(epoch_duration)
                print(
                    "Epoch %d/%d completed in %.2f seconds"
                    % (epoch, args.n_epoch, epoch_duration)
                )
                avg_epoch_time = sum(epoch_times) / len(epoch_times)
                print("Average epoch time so far: %.2f seconds" % avg_epoch_time)
                epoch_start_time = time.time()

            if phase == "train" and i > 0 and i % args.ckp_per_iter == 0:
                torch.save(
                    model.state_dict(),
                    "%s/net_%s_freeze%s_epoch_%d_iter_%d.pth"
                    % (args.outf, args.model_type, args.freeze_dpi, epoch, i),
                )

        losses /= len(dataloaders[phase])
        print(
            "%s [%d/%d] Loss: %.4f, Best valid: %.4f"
            % (phase, epoch, args.n_epoch, losses, best_valid_loss)
        )

        if phase == "valid" and losses < best_valid_loss:
            best_valid_loss = losses
            torch.save(
                model.state_dict(),
                "%s/net_%s_%s_%s_%s_freeze%s_best.pth"
                % (
                    args.outf,
                    args.model_type,
                    str(args.timestep_predict),
                    str(args.contrastive),
                    str(args.num_message_passing_steps),
                    str(args.freeze_dpi),
                ),
            )
