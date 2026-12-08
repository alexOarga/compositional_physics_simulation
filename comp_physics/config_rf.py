import argparse
import numpy as np
import torch

from comp_physics.models_rf_build import normalize_model_type


### build arguments
parser = argparse.ArgumentParser()
parser.add_argument('--env', default='RigidFall')
parser.add_argument('--stage', default='dy', help="dy: dynamics model")
parser.add_argument('--pstep', type=int, default=2)
parser.add_argument('--random_seed', type=int, default=42)

parser.add_argument('--time_step', type=int, default=0)
parser.add_argument('--dt', type=float, default=1. / 60.)
parser.add_argument('--n_instance', type=int, default=-1)

parser.add_argument('--nf_relation', type=int, default=150)
parser.add_argument('--nf_particle', type=int, default=150)
parser.add_argument('--nf_pos', type=int, default=150)
parser.add_argument('--nf_memory', type=int, default=150)
parser.add_argument('--mem_nlayer', type=int, default=2)
parser.add_argument('--nf_effect', type=int, default=150)

parser.add_argument('--outf', default='comp_physics/out/rf/')
parser.add_argument('--evalf', default='comp_physics/out/rf_eval/')
parser.add_argument('--dataf', default='comp_physics/data/rigidFall/')

parser.add_argument('--eval', type=int, default=0)
parser.add_argument('--verbose_data', type=int, default=0)
parser.add_argument('--verbose_model', type=int, default=0)
parser.add_argument('--eps', type=float, default=1e-6)

# for ablation study
parser.add_argument('--neighbor_radius', type=float, default=-1)
parser.add_argument('--neighbor_k', type=float, default=-1)

# use a flexible number of frames for each training iteration
parser.add_argument('--n_his', type=int, default=4)
parser.add_argument('--sequence_length', type=int, default=0)

# shape state:
# [x, y, z, x_last, y_last, z_last, quat(4), quat_last(4)]
parser.add_argument('--shape_state_dim', type=int, default=14)

# object attributes:
parser.add_argument('--attr_dim', type=int, default=0)

# object state:
parser.add_argument('--state_dim', type=int, default=0)

# relation attr:
parser.add_argument('--relation_dim', type=int, default=1)

# physics parameter
parser.add_argument('--physics_param_range', type=float, nargs=2, default=None)

# width and height for storing vision
parser.add_argument('--vis_width', type=int, default=160)
parser.add_argument('--vis_height', type=int, default=120)


'''
train
'''

parser.add_argument('--n_rollout', type=int, default=-1)
parser.add_argument('--train_valid_ratio', type=float, default=0.9)
parser.add_argument('--num_workers', type=int, default=10)
parser.add_argument('--log_per_iter', type=int, default=50)
parser.add_argument('--ckp_per_iter', type=int, default=1000)

parser.add_argument('--n_epoch', type=int, default=1000)
parser.add_argument('--beta1', type=float, default=0.9)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--optimizer', default='Adam', help='Adam|SGD')
parser.add_argument('--max_grad_norm', type=float, default=1.0)
parser.add_argument('--batch_size', type=int, default=1)

# data generation
parser.add_argument('--gen_data', type=int, default=0)
parser.add_argument('--gen_stat', type=int, default=0)
parser.add_argument('--gen_vision', type=int, default=0)

parser.add_argument('--resume', type=int, default=0)
parser.add_argument('--resume_epoch', type=int, default=-1)
parser.add_argument('--resume_iter', type=int, default=-1)

# data augmentation
parser.add_argument('--augment_ratio', type=float, default=0.)

# diffusion params
parser.add_argument('--num_steps', type=int, default=100)

# model params
parser.add_argument(
    '--model_type', default='CPM',
    help="CPM | GNS")
parser.add_argument('--num_message_passing_steps', type=int, default=1, help='GNS only')
parser.add_argument('--model_num_layers', type=int, default=6)
parser.add_argument('--model_h_dim', type=int, default=128)
parser.add_argument('--model_emb_dim', type=int, default=128)
parser.add_argument('--model_widen', type=int, default=1)

def none_or_str(value):
    if value == 'None':
        return None
    return value

parser.add_argument("--path-type", type=str, default="Linear", choices=["Linear", "GVP", "VP"])
parser.add_argument("--prediction", type=str, default="velocity", choices=["velocity", "score", "noise"])
parser.add_argument("--loss-weight", type=none_or_str, default=None, choices=[None, "velocity", "likelihood"])
parser.add_argument("--sample-eps", type=float)
parser.add_argument("--train-eps", type=float)

'''
eval
'''
parser.add_argument('--modelf', default='', help='Path to checkpoint .pth (required for eval)')
parser.add_argument('--eval_epoch', type=int, default=-1, help='pretrained model')
parser.add_argument('--eval_iter', type=int, default=-1, help='pretrained model')
parser.add_argument('--eval_set', default='demo')
parser.add_argument('--eval_episodes', type=int, nargs='+', default=[15, 17, 19, 26, 37, 39],
                    help='valid rollout indices to evaluate (single-rollout eval_rf only)')
parser.add_argument(
    '--eval-inference-batch-size',
    type=int,
    default=1,
    help='Number of rollouts to run in parallel on the GPU (batched PyG graph per diffusion call).',
)

# visualization flog
parser.add_argument('--pyflex', type=int, default=1)
parser.add_argument('--vispy', type=int, default=1)

parser.add_argument('--cfg_scale', type=float, default=4.0)
parser.add_argument('--num_sampling_steps', type=int, default=250)
parser.add_argument('--sampling', type=str, default='gd', choices=['gd', 'ngd', 'adam'])
parser.add_argument('--stepsize', type=float, default=0.0017)
parser.add_argument('--mu', type=float, default=0.3)


parser.add_argument('--chk', type=str)
parser.add_argument('--contrastive', type=int, default=0)
parser.add_argument('--contrastive_weight', type=float, default=1.0)
parser.add_argument('--contrastive_samples', type=str, default='random')
parser.add_argument('--energy_eval', type=int, default=0)
parser.add_argument('--gd_steps', type=int, default=5)

def gen_args(argv=None):
    args = parser.parse_args(argv)

    args.model_type = normalize_model_type(args.model_type)

    args.data_names = ['positions', 'shape_quats', 'scene_params']

    if args.env != 'RigidFall':
        raise AssertionError("Unsupported env %r: only RigidFall is supported by comp_physics.*_rf" % args.env)

    args.env_idx = 3

    #args.n_rollout = 500  # The number of training trajectories
    args.time_step = 121

    # object states:
    # [x, y, z]
    args.state_dim = 3

    # object attr:
    # [particle, floor]
    args.attr_dim = 2

    args.neighbor_radius = 0.08
    args.neighbor_k = 20

    suffix = ''
    if args.n_instance == -1:
        args.n_instance = 3
    else:
        suffix += '_nIns_' + str(args.n_instance)

    args.physics_param_range = (-15., -5.)

    args.outf = args.outf + '_' + args.stage + suffix
    args.evalf = args.evalf + '_' + args.stage + suffix

    args.mean_p = np.array([0.14778039, 0.15373468, 0.10396217])
    args.std_p = np.array([0.27770899, 0.13548609, 0.15006677])
    args.mean_d = np.array([-1.91248869e-05, -2.05043765e-03, 2.10580908e-05])
    args.std_d = np.array([0.00468072, 0.00703023, 0.00304786])

    # kept on CPU; moved to the right device at use sites
    args.motion_min = torch.tensor([-0.0554, -0.0626, -0.0564])
    args.motion_max = torch.tensor([0.0595, 0.0396, 0.0525])

    # path to data
    args.dataf = args.dataf + 'data_' + args.env

    # n_his
    args.outf += '_nHis%d' % args.n_his
    args.evalf += '_nHis%d' % args.n_his

    # data augmentation
    if args.augment_ratio > 0:
        args.outf += '_aug%.2f' % args.augment_ratio
        args.evalf += '_aug%.2f' % args.augment_ratio

    # evaluation checkpoints
    if args.stage in ['dy']:
        if args.eval_epoch > -1:
            args.evalf += '_dyEpoch_' + str(args.eval_epoch)
            args.evalf += '_dyIter_' + str(args.eval_iter)
        else:
            args.evalf += '_dyEpoch_best'

        args.evalf += '_%s' % args.eval_set

    return args
