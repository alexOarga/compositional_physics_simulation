import os
import random
import logging

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from comp_physics.config_rf import gen_args
from comp_physics.data.data_rf import PhysicsFleXDataset
from comp_physics.models_rf_build import (
    RF_DIFFUSION_OPTIONS,
    build_rf_model,
    is_gns,
    make_rf_diffusion,
)
from comp_physics.utils_rf import set_seed, AverageMeter, get_lr, Tee, count_parameters

# Diffusion options
options = RF_DIFFUSION_OPTIONS
diffusion = make_rf_diffusion(options)


args = gen_args()
set_seed(args.random_seed)

os.makedirs(args.dataf, exist_ok=True)
os.makedirs(args.outf, exist_ok=True)

tee = Tee(os.path.join(args.outf, 'train.log'), 'w')


def get_logger(save_dir):
    logger = logging.getLogger(__name__)
    logger.setLevel(level=logging.INFO)
    handler = logging.FileHandler(save_dir + "/log.txt")
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


### training
logger = get_logger(args.outf)


def generate_negatives(data, args, model, method='random'):
    if method == 'none':
        x_neg = data.y.clone()
    elif method == 'random':
        x = data.y.clone()
        sigma = random.choice([0.01, 0.02, 0.05])
        x_neg = x + sigma * torch.randn_like(x)
    else:
        raise AssertionError("unknown negative generation method: %s" % method)
    return x_neg


# load training data
phases = ['train', 'valid'] if args.eval == 0 else ['valid']
if args.env in ['RigidFall']:
    datasets = {phase: PhysicsFleXDataset(args, phase) for phase in phases}
else:
    raise AssertionError("unsupported env for RF training: %s (only RigidFall)" % args.env)

for phase in phases:
    if args.gen_data:
        datasets[phase].gen_data(args.env)
    else:
        datasets[phase].load_data(args.env)

dataloaders = {phase: DataLoader(
    datasets[phase],
    batch_size=args.batch_size,
    shuffle=True if phase == 'train' else False,
    num_workers=args.num_workers,
    pin_memory=True,
    persistent_workers=args.num_workers > 0) for phase in phases}


# create model and train
use_gpu = torch.cuda.is_available()

# model type is already normalized to CPM / GNS by gen_args()
model = build_rf_model(args, datasets, diffusion, options, use_gpu)

print("Model type: %s" % args.model_type)
print("Using contrastive loss: ", args.contrastive == 1)
print("model #params: %d" % count_parameters(model))
logger.info("model #params: %d" % count_parameters(model))


# resume training of a saved model (if given)
if args.resume == 0:
    print("Randomly initialize the model's parameters")
    logger.info("Randomly initialize the model's parameters")

if args.resume_epoch > 0:
    model.load_state_dict(torch.load(args.chk))

# optimizer
if args.stage == 'dy':
    params = model.parameters()
else:
    raise AssertionError("unknown stage: %s" % args.stage)

if args.optimizer == 'Adam':
    optimizer = torch.optim.Adam(
        params, lr=args.lr)
elif args.optimizer == 'AdamW':
    optimizer = torch.optim.AdamW(
        params, lr=args.lr)
elif args.optimizer == 'SGD':
    optimizer = torch.optim.SGD(
        params, lr=args.lr, momentum=0.9)
else:
    raise AssertionError("unknown optimizer: %s" % args.optimizer)

# reduce learning rate when a metric has stopped improving
#scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.8, patience=3, verbose=True)

# define loss
particle_dist_loss = torch.nn.L1Loss()

if use_gpu:
    model = model.cuda()

# log args
print(args)
logger.info(args)

# start training
st_epoch = args.resume_epoch if args.resume_epoch > 0 else 0
best_valid_loss = np.inf
cur_best_epoch = -1

dev = torch.device('cuda' if use_gpu else 'cpu')
mean_p = torch.FloatTensor(args.mean_p).to(dev)
std_p = torch.FloatTensor(args.std_p).to(dev)
mean_d = torch.FloatTensor(args.mean_d).to(dev)
std_d = torch.FloatTensor(args.std_d).to(dev)

for epoch in range(st_epoch, args.n_epoch):

    for phase in phases:

        model.train(phase == 'train')

        meter_loss = AverageMeter()
        meter_loss_raw = AverageMeter()

        meter_loss_cn = AverageMeter()
        meter_loss_cn_raw = AverageMeter()

        meter_loss_ref = AverageMeter()
        meter_loss_nxt = AverageMeter()

        meter_loss_param = AverageMeter()

        # bar = ProgressBar(max_value=len(dataloaders[phase]))
        for i, data in enumerate(dataloaders[phase]):
            # each "data" is a trajectory of sequence_length time steps

            if args.stage == 'dy':

                if use_gpu:
                    data = data.cuda()

                B = args.batch_size
                attrs = data.x
                particles = data.particles
                edge_index_inner = data.edge_index_inner
                edge_index_inter = data.edge_index_inter
                obj_id = data.obj_id

                with torch.set_grad_enabled(phase == 'train'):
                    particles = particles.reshape(
                        -1, 
                        args.sequence_length, 
                        particles.shape[1],
                        particles.shape[2])

                    # state_cur (unnormalized): B x n_his x (n_p + n_s) x state_dim
                    state_cur = particles[:, :args.n_his]

                    # Use same normalization for input velocity and target ([-1, 1]) when available
                    # so the model sees consistent scales and learns correct motion magnitude.
                    if hasattr(args, 'motion_min') and hasattr(args, 'motion_max'):
                        device = state_cur.device
                        dtype = state_cur.dtype
                        if isinstance(args.motion_min, torch.Tensor):
                            m_min = args.motion_min.to(device=device, dtype=dtype)
                            m_max = args.motion_max.to(device=device, dtype=dtype)
                        else:
                            m_min = torch.tensor(args.motion_min, device=device, dtype=dtype)
                            m_max = torch.tensor(args.motion_max, device=device, dtype=dtype)
                        motion_range = (m_max - m_min).clamp(min=1e-8)  # avoid div by zero with few rollouts
                        delta = state_cur[:, 1:] - state_cur[:, :-1]
                        v_norm = (delta - m_min) / motion_range * 2.0 - 1.0
                        v_norm = v_norm.clamp(-1.0, 1.0)  # keep in [-1,1] if delta outside range
                    else:
                        v_norm = (state_cur[:, 1:] - state_cur[:, :-1] - mean_d) / std_d
                    x_norm = (state_cur[:, -1:] - mean_p) / std_p
                    x_norm = x_norm.squeeze(1)
                    v_norm = v_norm.squeeze(1)  # [B, N, 3]
                    h = attrs

                    data.h = attrs
                    data.x_norm = x_norm.reshape(-1, 3)
                    data.v_norm = v_norm.reshape(-1, 3)

                    n_particle = 64 * 3  # RigidFall: 3 instances x 64 particles
                    # gt_motion_norm (normalized): B x (n_p + n_s) x state_dim
                    # pred_motion_norm (normalized): B x (n_p + n_s) x state_dim
                    gt_motion = particles[:, args.n_his] - particles[:, args.n_his - 1]
                    #gt_motion_norm = (gt_motion - mean_d) / std_d
                    if hasattr(args, 'motion_min') and hasattr(args, 'motion_max'):
                        if isinstance(args.motion_min, torch.Tensor):
                            m_min = args.motion_min.to(device=gt_motion.device, dtype=gt_motion.dtype)
                            m_max = args.motion_max.to(device=gt_motion.device, dtype=gt_motion.dtype)
                        else:
                            m_min = torch.tensor(args.motion_min, device=gt_motion.device, dtype=gt_motion.dtype)
                            m_max = torch.tensor(args.motion_max, device=gt_motion.device, dtype=gt_motion.dtype)
                        motion_range = (m_max - m_min).clamp(min=1e-8)
                        gt_motion_norm = (gt_motion - m_min) / motion_range * 2.0 - 1.0
                        gt_motion_norm = gt_motion_norm.clamp(-1.0, 1.0)
                    else:
                        gt_motion_norm = (gt_motion - mean_d) / std_d
                    data.y = gt_motion_norm[:, :n_particle]
                    if is_gns(args.model_type):
                        # GNS: node features = [x_norm, v_norm, attr], single graph (inner + inter edges)
                        data.x = torch.cat([data.x_norm, data.v_norm, data.h], dim=-1)
                        data.edge_index = torch.cat([edge_index_inner, edge_index_inter], dim=-1)
                        data.edge_attr = torch.ones((data.edge_index.shape[1], 1), device=data.x.device)

                    data.y = data.y.reshape(-1, 3)
                    if is_gns(args.model_type):
                        # GNS (GNN4DPI) has a plain regression loss; no contrastive term
                        loss_mse, loss_cn = model.loss(data)
                    else:
                        if not args.contrastive == 1:
                            x_0_neg = None
                        else:
                            x_0_neg = generate_negatives(data, args, model, method=args.contrastive_samples)
                        loss_mse, loss_cn = model.loss(data, x_0_neg=x_0_neg)
                    loss = loss_mse + (args.contrastive_weight * loss_cn)
                    loss_raw_mse = loss_mse
                    loss_raw_cn = (args.contrastive_weight * loss_cn)

                    if not torch.isfinite(loss):
                        logger.warning(
                            'Non-finite loss at epoch[%d/%d] iter[%d/%d]: loss_mse=%.6f loss_cn=%.6f - skipping step',
                            epoch, args.n_epoch, i, len(dataloaders[phase]),
                            loss_mse.item() if torch.isfinite(loss_mse) else float('nan'),
                            loss_cn.item() if torch.isfinite(loss_cn) else float('nan'),
                        )
                        if phase == 'train':
                            optimizer.zero_grad()
                        continue

                    meter_loss.update(loss.item(), B)
                    meter_loss_raw.update(loss_raw_mse.item(), B)
                    meter_loss_cn.update(loss_raw_cn.item(), B)
                    meter_loss_cn_raw.update(loss_raw_cn.item(), B)

                if i % args.log_per_iter == 0:
                    print()
                    print('%s epoch[%d/%d] iter[%d/%d] LR: %.6f, loss: %.6f (%.6f), loss_mse: %.8f (%.8f), loss_cn: %.6f (%.6f)' % (
                        phase, epoch, args.n_epoch, i, len(dataloaders[phase]), get_lr(optimizer),
                        loss.item(), meter_loss.avg, loss_raw_mse.item(), meter_loss_raw.avg, meter_loss_cn.avg, meter_loss_cn_raw.avg))
                    logger.info('%s epoch[%d/%d] iter[%d/%d] LR: %.6f, loss: %.6f (%.6f), loss_raw: %.8f (%.8f), loss_cn: %.6f (%.6f)' % (
                        phase, epoch, args.n_epoch, i, len(dataloaders[phase]), get_lr(optimizer),
                        loss.item(), meter_loss.avg, loss_raw_mse.item(), meter_loss_raw.avg, meter_loss_cn.avg, meter_loss_cn_raw.avg))


            # update model parameters
            if phase == 'train' and torch.isfinite(loss):
                optimizer.zero_grad()
                loss.backward()
                if getattr(args, 'max_grad_norm', 0) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

            if phase == 'train' and i > 0 and i % args.ckp_per_iter == 0:
                model_path = '%s/net_epoch_%d_iter_%d.pth' % (args.outf, epoch, i)
                torch.save(model.state_dict(), model_path)


        print('%s epoch[%d/%d] Loss: %.6f, Best valid: %.6f' % (
            phase, epoch, args.n_epoch, meter_loss.avg, best_valid_loss))
        logger.info('%s epoch[%d/%d] Loss: %.6f, Best valid: %.6f' % (
            phase, epoch, args.n_epoch, meter_loss.avg, best_valid_loss))

        if phase == 'valid' and not args.eval:
            #scheduler.step(meter_loss.avg)
            if meter_loss.avg < best_valid_loss:
                best_valid_loss = meter_loss.avg
                # args.model_type is normalized (CPM / GNS)
                torch.save(model.state_dict(), os.path.join(args.outf, 'net_%s_best.pth' % args.model_type))
                cur_best_epoch = epoch
