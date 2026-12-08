"""DPI models and the Graph Network Simulator used by bouncing-ball SPH."""
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
from torch.nn import functional as F
from torch_scatter import scatter_mean, scatter_add

from comp_physics.models import TimestepEmbedder, EBMDiffModel, timestep_embedding


def boxbath_wall_position_mask(pos, threshold):
    """BoxBath / PyFleX: x,z horizontal side walls; y vertical floor."""
    mask = torch.zeros_like(pos, dtype=torch.bool)
    mask[:, 0] = pos[:, 0].abs() > threshold
    mask[:, 1] = pos[:, 1] < -threshold
    mask[:, 2] = pos[:, 2].abs() > threshold
    return mask


def boxbath_wall_relative_features(pos, threshold):
    """Wall-local features instead of absolute scene coordinates.

    Absolute positions leak layout (e.g. bottom-right), so the wall MLP can learn
    spurious positional motion. Relative features are translation-symmetric across
    mirrored walls:

      x,z side walls: signed overshoot past threshold (sign = outward)
      y floor:        (y + threshold), negative when penetrating the floor

    Inactive axes are zero. Returns (feat [N,3], mask [N,3] bool).
    """
    mask = boxbath_wall_position_mask(pos, threshold)
    feat = torch.zeros_like(pos)

    overshoot_x = (pos[:, 0].abs() - threshold).clamp(min=0)
    feat[:, 0] = torch.where(mask[:, 0], pos[:, 0].sign() * overshoot_x, feat[:, 0])

    feat[:, 1] = torch.where(mask[:, 1], pos[:, 1] + threshold, feat[:, 1])

    overshoot_z = (pos[:, 2].abs() - threshold).clamp(min=0)
    feat[:, 2] = torch.where(mask[:, 2], pos[:, 2].sign() * overshoot_z, feat[:, 2])

    return feat, mask


class DPINetGNNEBMComp(nn.Module):
    """Composable DPI EBM with a single rigid head (mlp_rigid).
    """

    def __init__(self, mlp_interaction, mlp_self, mlp_rigid, mlp_wall, args, stat, phases_dict, residual=False, use_gpu=False):

        super(DPINetGNNEBMComp, self).__init__()

        self.args = args

        state_dim = args.state_dim + 3 # we extend it to include the generated data
        attr_dim = args.attr_dim
        relation_dim = args.relation_dim
        nf_particle = args.nf_particle
        nf_relation = args.nf_relation
        nf_effect = args.nf_effect

        self.nf_effect = args.nf_effect

        self.stat = stat
        self.use_gpu = use_gpu
        self.residual = residual

        if use_gpu:
            self.pi = Variable(torch.FloatTensor([np.pi])).cuda()
            self.dt = Variable(torch.FloatTensor([args.dt])).cuda()
            self.mean_v = Variable(torch.FloatTensor(stat[1][:, 0])).cuda()
            self.std_v = Variable(torch.FloatTensor(stat[1][:, 1])).cuda()
            self.mean_p = Variable(torch.FloatTensor(stat[0][:3, 0])).cuda()
            self.std_p = Variable(torch.FloatTensor(stat[0][:3, 1])).cuda()
        else:
            self.pi = Variable(torch.FloatTensor([np.pi]))
            self.dt = Variable(torch.FloatTensor([args.dt]))
            self.mean_v = Variable(torch.FloatTensor(stat[1][:, 0]))
            self.std_v = Variable(torch.FloatTensor(stat[1][:, 1]))
            self.mean_p = Variable(torch.FloatTensor(stat[0][:3, 0]))
            self.std_p = Variable(torch.FloatTensor(stat[0][:3, 1]))

        self.mlp_interaction = mlp_interaction
        self.mlp_self = mlp_self
        self.mlp_rigid = mlp_rigid
        self.mlp_wall = mlp_wall

    def neg_logp_unnorm(self, x, timestep, x_initial):

        energy = torch.zeros((x.shape[0], ), device=x.device)
        data = x_initial
        x_info = data.x # x_info: 0-3: rigid/non rigid, 3-6: pos, 6-9: vel

        edge_index = data.edge_index

        # Make edge_index undirected
        from torch_geometric.utils import to_undirected
        edge_index_undirected = to_undirected(edge_index)
        # remove self edges
        mask = edge_index_undirected[0] != edge_index_undirected[1]
        edge_index_undirected = edge_index_undirected[:, mask]
        senders = edge_index_undirected[0]
        receivers = edge_index_undirected[1]
        
        x_sender = x[senders]
        x_receivers = x[receivers]
        x_init_sender = x_info[senders].clone()
        x_init_receivers = x_info[receivers].clone()

        # compute relative positions
        x_init_receivers[:, 3:6] = x_init_receivers[:, 3:6] - x_init_sender[:, 3:6]
        # remove entreis 3:6 from x_init_sender since it is now zero (relative position)
        x_init_sender = torch.cat((x_init_sender[:, :3], x_init_sender[:, 6:]), dim=-1)
        x_initial_inner = torch.cat((x_receivers, x_init_sender, x_init_receivers), dim=-1)

        out_inner = self.mlp_interaction.neg_logp_unnorm(x_sender, t=timestep[senders], x_initial=x_initial_inner)
        assert out_inner.shape[0] == senders.shape[0]
        out = scatter_add(out_inner, senders, dim=0, dim_size=x.shape[0])
        energy += out

        rigid_mask = data.x[:, 0] == 1
        senders_rigid_mask = rigid_mask[senders]
        receivers_rigid_mask = rigid_mask[receivers]
        # keep edges where exactly one endpoint is rigid
        edge_mask = senders_rigid_mask ^ receivers_rigid_mask
        senders_rigid = senders[edge_mask]
        receivers_rigid = receivers[edge_mask]
        edge_index_rigid = torch.stack([senders_rigid, receivers_rigid], dim=0)
        edge_index_rigid = to_undirected(edge_index_rigid)

        # if len of edge_index_rigid is 0, skip
        if edge_index_rigid.size(1) > 0:
            out = self.mlp_rigid.neg_logp_unnorm(x, timestep, x_initial=(edge_index_rigid, x_info.clone(), rigid_mask, data.batch))
            energy[rigid_mask] += out

        vels = x_info[:, 6:9]
        out = self.mlp_self.neg_logp_unnorm(x, timestep, x_initial=vels)
        energy += out

        pos = x_info[:, 3:6]
        vels = x_info[:, 6:9]
        threshold = 0.8
        # BoxBath / PyFleX: x,z side walls; y floor (not bak's xy / z convention).
        mask = boxbath_wall_position_mask(pos, threshold)
        pos_filtered = pos * mask
        mask_wall_interact = mask.any(dim=1)
        # Note: we exclude rigid particles because wall interaction is handled in mlp_rigid
        mask_wall_interact[rigid_mask] = False
        x_initial_wall = torch.cat([pos_filtered, vels], dim=-1)
        out = self.mlp_wall.neg_logp_unnorm(x[mask_wall_interact], timestep[mask_wall_interact], x_initial=x_initial_wall[mask_wall_interact])
        energy[mask_wall_interact] += out

        # scatter add on batch
        energy = scatter_add(energy, data.batch, dim=0)
        return energy

    def forward(self, x, timestep, x_initial):

        '''
        attr: [n_particles, attr_dim] particles discrete attributes
        state: [n_particles, state_dim] particles continuous states: position, velocity, quaternion?
        Rr, Rs: list of len 4:
            1.  [..., YYY] sparse matrix
            2.  [8, 216] 
            3.  [8, 64]
            4.  [216, 216]
        Ra: list of len 4:
            1. [YYY]
            2. [216]
            3. [64]
            4. [216]
        node_r_idx, node_s_idx: list of len 4:
            1. [n_particles]
            2. [8]
            3. [8]
            4. [216]
        pstep: [2,1,2,1]
        instance_idx: [0, 215, num_particles]
        '''
        grad = torch.zeros_like(x)
        data = x_initial
        x_info = data.x # x_info: 0-3: rigid/non rigid, 3-6: pos, 6-9: vel

        edge_index = data.edge_index

        # Make edge_index undirected
        from torch_geometric.utils import to_undirected
        edge_index_undirected = to_undirected(edge_index)
        # remove self edges
        mask = edge_index_undirected[0] != edge_index_undirected[1]
        edge_index_undirected = edge_index_undirected[:, mask]
        senders = edge_index_undirected[0]
        receivers = edge_index_undirected[1]
        
        x_sender = x[senders]
        x_receivers = x[receivers]
        x_init_sender = x_info[senders].clone()
        x_init_receivers = x_info[receivers].clone()

        # compute relative positions
        x_init_receivers[:, 3:6] = x_init_receivers[:, 3:6] - x_init_sender[:, 3:6]
        # remove entreis 3:6 from x_init_sender since it is now zero (relative position)
        x_init_sender = torch.cat((x_init_sender[:, :3], x_init_sender[:, 6:]), dim=-1)
        x_initial_inner = torch.cat((x_receivers, x_init_sender, x_init_receivers), dim=-1)

        out_inner = self.mlp_interaction(x_sender, t=timestep[senders], x_initial=x_initial_inner)
        assert out_inner.shape[0] == senders.shape[0]
        out = scatter_add(out_inner, senders, dim=0, dim_size=x.shape[0])
        grad += out

        rigid_mask = data.x[:, 0] == 1
        senders_rigid_mask = rigid_mask[senders]
        receivers_rigid_mask = rigid_mask[receivers]
        # keep edges where exactly one endpoint is rigid
        edge_mask = senders_rigid_mask ^ receivers_rigid_mask
        senders_rigid = senders[edge_mask]
        receivers_rigid = receivers[edge_mask]
        edge_index_rigid = torch.stack([senders_rigid, receivers_rigid], dim=0)
        edge_index_rigid = to_undirected(edge_index_rigid)

        # if len of edge_index_rigid is 0, skip
        if edge_index_rigid.size(1) > 0:
            out = self.mlp_rigid(x, timestep, x_initial=(edge_index_rigid, x_info.clone(), rigid_mask, data.batch))
            grad += out

        vels = x_info[:, 6:9]
        out = self.mlp_self(x, timestep, x_initial=vels)
        grad += out

        pos = x_info[:, 3:6]
        vels = x_info[:, 6:9]

        threshold = 0.8
        # BoxBath / PyFleX: x,z side walls; y floor (not bak's xy / z convention).
        mask = boxbath_wall_position_mask(pos, threshold)
        pos_filtered = pos * mask
        mask_wall_interact = mask.any(dim=1)
        # Note: we exclude rigid particles because wall interaction is handled in mlp_rigid
        mask_wall_interact[rigid_mask] = False
        x_initial_wall = torch.cat([pos_filtered, vels], dim=-1)
        out = self.mlp_wall(x[mask_wall_interact], timestep[mask_wall_interact], x_initial=x_initial_wall[mask_wall_interact])
        grad[mask_wall_interact] += out

        return grad


class _MLPModelRigidBase(nn.Module):
    def __init__(self,
                 n_steps,
                 n_steps_annealed,
                 n_layers,
                 x_dim,
                 h_dim,
                 out_dim,
                 emb_dim,
                 widen=2,
                 emb_type='learned',
                 annealed_landscape=False):
        super(_MLPModelRigidBase, self).__init__()

        assert emb_type in ('learned', 'sinusoidal', 'interpolated', 'none'), "emb_type must be 'learned' or 'sinusoidal'"

        self.n_layers = n_layers
        self.n_steps = n_steps
        self.x_dim = x_dim
        self.h_dim = h_dim
        self.emb_dim = emb_dim
        self.widen = widen
        self.emb_type = emb_type
        self.annealed_landscape = annealed_landscape

        if emb_type == 'learned':
            self.embedding = nn.Embedding(n_steps, emb_dim)
            if n_steps_annealed is not None:
                self.embedding_annealed = nn.Embedding(n_steps_annealed, emb_dim)
            else:
                self.embedding_annealed = None
        elif emb_type == 'interpolated':
            self.embedding = TimestepEmbedder(emb_dim)
        elif emb_type == 'sinusoidal':
            self.embedding = None
            self.embedding_annealed = None
        elif emb_type == 'none':
            self.embedding = None
            self.embedding_annealed = None
        else:
            raise ValueError("emb_type must be 'learned', 'sinusoidal', or 'none'")

        self.initial_linear = nn.Linear(x_dim, h_dim)
        self.layers_h = nn.ModuleList([nn.Linear(h_dim, h_dim * widen) for _ in range(n_layers)])
        self.layers_emb = nn.ModuleList([nn.Linear(emb_dim, h_dim * widen) for _ in range(n_layers)])
        self.layers_emb_ann = nn.ModuleList([nn.Linear(emb_dim, h_dim * widen) for _ in range(n_layers)])
        self.layers_int = nn.ModuleList([nn.Linear(h_dim * widen, h_dim * widen) for _ in range(n_layers)])
        self.layers_out = nn.ModuleList([nn.Linear(h_dim * widen, h_dim) for _ in range(n_layers)])
        self.final_linear = nn.Linear(h_dim, out_dim)

    def _center_rigid_positions(self, x_info, rigid_mask, batch):
        rigid_batch = batch[rigid_mask]
        num_graphs = batch.max().item() + 1
        rigid_pos_mean = scatter_mean(
            x_info[rigid_mask][:, 3:6], rigid_batch, dim=0, dim_size=num_graphs)
        x_info = x_info.clone()
        x_info[:, 3:6] = x_info[:, 3:6] - rigid_pos_mean[batch]
        return x_info

    def _forward_trunk(self, x, t=None, t_annealed=None):
        if t is not None:
            if self.emb_type == 'learned':
                emb = self.embedding(t)
                emb_ann = self.embedding_annealed(t_annealed) if (self.annealed_landscape and t_annealed is not None) else None
            elif self.emb_type == 'interpolated':
                emb = self.embedding(t)
                emb_ann = self.embedding_annealed(t_annealed) if (self.annealed_landscape and t_annealed is not None) else None
            elif self.emb_type == 'sinusoidal':
                emb = timestep_embedding(t, self.emb_dim)
                emb_ann = timestep_embedding(t_annealed, self.emb_dim) if (self.annealed_landscape and t_annealed is not None) else None
        else:
            emb, emb_ann = None, None

        x = self.initial_linear(x)

        for i in range(self.n_layers):
            h = x
            h = F.layer_norm(x, normalized_shape=(self.h_dim,), eps=1e-5)
            h = F.relu(h)
            h = self.layers_h[i](h)

            if emb is not None:
                if self.annealed_landscape and emb_ann is not None:
                    h = h + self.layers_emb[i](emb) + self.layers_emb_ann[i](emb_ann)
                else:
                    h = h + self.layers_emb[i](emb)

            h = F.relu(h)
            h = self.layers_int[i](h)
            h = F.relu(h)
            h = self.layers_out[i](h)
            x = x + h

        return self.final_linear(x)


class MLPModelRigidWall(_MLPModelRigidBase):
    def __init__(self,
                 n_steps,
                 n_steps_annealed,
                 n_layers,
                 x_dim,
                 h_dim,
                 out_dim,
                 emb_dim,
                 widen=2,
                 emb_type='learned',
                 annealed_landscape=False,
                 wall_input_dim=9):
        super(MLPModelRigidWall, self).__init__(
            n_steps, n_steps_annealed, n_layers, x_dim, h_dim, out_dim, emb_dim, widen, emb_type, annealed_landscape)

        self.wall_effect_encoder = nn.Sequential(
            nn.Linear(wall_input_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim)
        )

    def forward(self, x, t=None, t_annealed=None, x_initial=None):
        x_info, rigid_mask, batch = x_initial

        x_info_mask = x_info[rigid_mask].clone()
        info = x_info_mask[:, 0:3]
        pos = x_info_mask[:, 3:6]
        vel = x_info_mask[:, 6:9]
        rigid_batch = batch[rigid_mask]
        num_graphs = batch.max().item() + 1

        # Relative wall features (same dim as absolute pos) to avoid layout bias
        wall_feat, _ = boxbath_wall_relative_features(pos, threshold=0.8)
        wall_effect = self.wall_effect_encoder(torch.cat([info, wall_feat, vel], dim=-1))
        wall_effect = scatter_add(wall_effect, rigid_batch, dim=0, dim_size=num_graphs)

        x_info = self._center_rigid_positions(x_info, rigid_mask, batch)
        x = x[rigid_mask]
        x_info = x_info[rigid_mask]
        t = t[rigid_mask]
        wall_effect = wall_effect[batch][rigid_mask]
        x = torch.cat((x, x_info, wall_effect), dim=-1)
        return self._forward_trunk(x, t, t_annealed)


class MLPModelRigidCoupling(_MLPModelRigidBase):
    def __init__(self,
                 n_steps,
                 n_steps_annealed,
                 n_layers,
                 x_dim,
                 x_effect_dim,
                 h_dim,
                 out_dim,
                 emb_dim,
                 widen=2,
                 emb_type='learned',
                 annealed_landscape=False):
        super(MLPModelRigidCoupling, self).__init__(
            n_steps, n_steps_annealed, n_layers, x_dim, h_dim, out_dim, emb_dim, widen, emb_type, annealed_landscape)

        self.particle_effect_encoder = nn.Sequential(
            nn.Linear(x_effect_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim)
        )

    def forward(self, x, t=None, t_annealed=None, x_initial=None):
        edge_index, x_info, rigid_mask, batch = x_initial
        num_nodes = x_info.size(0)

        x_info = self._center_rigid_positions(x_info, rigid_mask, batch)

        particle_effect_all = torch.zeros(num_nodes, self.h_dim, device=x.device, dtype=x.dtype)
        if edge_index.size(1) > 0:
            senders = edge_index[0]
            receivers = edge_index[1]

            x_sender = x_info[senders].clone()
            x_receiver = x_info[receivers].clone()
            x_receiver[:, 3:6] = x_receiver[:, 3:6] - x_sender[:, 3:6]
            x_sender = torch.cat((x_sender[:, :3], x_sender[:, 6:9]), dim=-1)

            x_sr = torch.cat((x_sender, x_receiver), dim=-1)
            particle_effect_edges = self.particle_effect_encoder(x_sr)

            # Pool only onto rigid endpoints of each interface edge (not graph-wide).
            rigid_s = rigid_mask[senders]
            rigid_r = rigid_mask[receivers]
            rigid_nodes = torch.where(rigid_s, senders, receivers)
            particle_effect_all = scatter_mean(
                particle_effect_edges, rigid_nodes, dim=0, dim_size=num_nodes)

        x = x[rigid_mask]
        x_info = x_info[rigid_mask]
        t = t[rigid_mask]
        particle_effect = particle_effect_all[rigid_mask]
        x = torch.cat((x, x_info, particle_effect), dim=-1)
        return self._forward_trunk(x, t, t_annealed)


class MLPModelRigidMasked(nn.Module):
    """Single rigid head used by bak DPINetGNNEBMComp (particle + wall effects)."""

    def __init__(self,
                 n_steps,
                 n_steps_annealed,
                 n_layers,
                 x_dim,
                 x_effect_dim,
                 h_dim,
                 out_dim,
                 emb_dim,
                 widen=2,
                 emb_type='learned',
                 annealed_landscape=False):
        super(MLPModelRigidMasked, self).__init__()

        assert emb_type in ('learned', 'sinusoidal', 'interpolated', 'none'), "emb_type must be 'learned' or 'sinusoidal'"

        self.n_layers = n_layers
        self.n_steps = n_steps
        self.x_dim = x_dim
        self.h_dim = h_dim
        self.emb_dim = emb_dim
        self.widen = widen
        self.emb_type = emb_type
        self.annealed_landscape = annealed_landscape

        if emb_type == 'learned':
            self.embedding = nn.Embedding(n_steps, emb_dim)
            if n_steps_annealed is not None:
                self.embedding_annealed = nn.Embedding(n_steps_annealed, emb_dim)
            else:
                self.embedding_annealed = None
        elif emb_type == 'interpolated':
            self.embedding = TimestepEmbedder(emb_dim)
        elif emb_type == 'sinusoidal':
            self.embedding = None
            self.embedding_annealed = None
        elif emb_type == 'none':
            self.embedding = None
            self.embedding_annealed = None
        else:
            raise ValueError("emb_type must be 'learned', 'sinusoidal', or 'none'")

        self.initial_linear = nn.Linear(x_dim, h_dim)
        self.layers_h = nn.ModuleList([nn.Linear(h_dim, h_dim * widen) for _ in range(n_layers)])
        self.layers_emb = nn.ModuleList([nn.Linear(emb_dim, h_dim * widen) for _ in range(n_layers)])
        self.layers_emb_ann = nn.ModuleList([nn.Linear(emb_dim, h_dim * widen) for _ in range(n_layers)])
        self.layers_int = nn.ModuleList([nn.Linear(h_dim * widen, h_dim * widen) for _ in range(n_layers)])
        self.layers_out = nn.ModuleList([nn.Linear(h_dim * widen, h_dim) for _ in range(n_layers)])
        self.final_linear = nn.Linear(h_dim, out_dim)

        self.particle_effect_encoder = nn.Sequential(
            nn.Linear(x_effect_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim)
        )

        self.wall_effect_encoder = nn.Sequential(
            nn.Linear(x_effect_dim // 2, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim)
        )

    def forward(self, x, t=None, t_annealed=None, x_initial=None):
        edge_index, x_info, rigid_mask, batch = x_initial

        x_info_mask = x_info[rigid_mask].clone()
        info = x_info_mask[:, 0:3]
        pos = x_info_mask[:, 3:6]
        vel = x_info_mask[:, 6:9]
        num_graphs = int(batch.max().item()) + 1
        wall_effect = self.wall_effect_encoder(torch.cat([info, pos, vel], dim=-1))
        wall_effect = scatter_add(wall_effect, batch[rigid_mask], dim=0, dim_size=num_graphs)

        # Per-graph rigid center (not a global mean across the batch).
        rigid_batch = batch[rigid_mask]
        rigid_pos_mean = scatter_mean(
            x_info[rigid_mask][:, 3:6], rigid_batch, dim=0, dim_size=num_graphs)
        x_info = x_info.clone()
        x_info[:, 3:6] = x_info[:, 3:6] - rigid_pos_mean[batch]

        senders = edge_index[0]
        receivers = edge_index[1]
        x_sender = x_info[senders]
        x_receivers = x_info[receivers]
        x_sr = torch.cat((x_sender, x_receivers), dim=-1)
        particle_effect = self.particle_effect_encoder(x_sr)
        particle_effect = scatter_mean(particle_effect, batch[senders], dim=0, dim_size=num_graphs)

        x = x[rigid_mask]
        x_info = x_info[rigid_mask]
        t = t[rigid_mask]
        particle_effect = particle_effect[batch][rigid_mask]
        wall_effect = wall_effect[batch][rigid_mask]
        x = torch.cat((x, x_info, particle_effect, wall_effect), dim=-1)

        if t is not None:
            if self.emb_type == 'learned':
                emb = self.embedding(t)
                emb_ann = self.embedding_annealed(t_annealed) if (self.annealed_landscape and t_annealed is not None) else None
            elif self.emb_type == 'interpolated':
                emb = self.embedding(t)
                emb_ann = self.embedding_annealed(t_annealed) if (self.annealed_landscape and t_annealed is not None) else None
            elif self.emb_type == 'sinusoidal':
                emb = timestep_embedding(t, self.emb_dim)
                emb_ann = timestep_embedding(t_annealed, self.emb_dim) if (self.annealed_landscape and t_annealed is not None) else None
        else:
            emb, emb_ann = None, None

        x = self.initial_linear(x)

        for i in range(self.n_layers):
            h = x
            h = F.layer_norm(x, normalized_shape=(self.h_dim,), eps=1e-5)
            h = F.relu(h)
            h = self.layers_h[i](h)

            if emb is not None:
                if self.annealed_landscape and emb_ann is not None:
                    h = h + self.layers_emb[i](emb) + self.layers_emb_ann[i](emb_ann)
                else:
                    h = h + self.layers_emb[i](emb)

            h = F.relu(h)
            h = self.layers_int[i](h)
            h = F.relu(h)
            h = self.layers_out[i](h)
            x = x + h

        x = self.final_linear(x)
        return x


def create_rigid_ebm(args, **kwargs):
    """Build the single rigid EBMDiffModel used by DPINetGNNEBMComp."""
    tp = args.timestep_predict
    h = args.model_h_dim
    common = dict(
        n_steps=args.num_steps,
        n_steps_annealed=None,
        n_layers=args.model_num_layers,
        x_dim=(3 * tp) + 9 + h + h,
        x_effect_dim=9 + 9,
        h_dim=h,
        out_dim=(3 * tp) + 9,
        emb_dim=args.model_emb_dim,
        widen=args.model_widen,
        annealed_landscape=None,
    )
    common.update(kwargs)
    return EBMDiffModel(MLPModelRigidMasked(**common))


def create_rigid_ebm_pair(args, **kwargs):
    """Build EBMDiffModel pair for rigid wall + rigid-fluid coupling."""
    tp = args.timestep_predict
    h = args.model_h_dim
    common = dict(
        n_steps=args.num_steps,
        n_steps_annealed=None,
        n_layers=args.model_num_layers,
        h_dim=h,
        out_dim=(3 * tp) + 9,
        emb_dim=args.model_emb_dim,
        widen=args.model_widen,
        annealed_landscape=None,
    )
    common.update(kwargs)
    mlp_rigid_wall = MLPModelRigidWall(x_dim=(3 * tp) + 9 + h, **common)
    mlp_rigid_coupling = MLPModelRigidCoupling(
        x_dim=(3 * tp) + 9 + h,
        x_effect_dim=6 + 9,  # sender(attrs,vel) + receiver(attrs, rel_pos, vel)
        **common,
    )
    return EBMDiffModel(mlp_rigid_wall), EBMDiffModel(mlp_rigid_coupling)


class DPIEBMWrapperBatch(nn.Module):
    
    def __init__(self, diffusion, portable_diff):
        super(DPIEBMWrapperBatch, self).__init__()
        self.diffusion = diffusion
        self.portable_diff = portable_diff

    def loss(self, batch, x_0_neg=None):

        target = batch.y.float()
        num_batches = batch.batch.max().item() + 1
        timesteps = torch.randint(0, len(self.diffusion.betas) - 1, (num_batches,), device=batch.y.device)

        if timesteps.shape[0] != target.shape[0]:
            timesteps = timesteps[batch.batch]

        ########################### TEMPORARY CODE ##################################
        #timesteps = timesteps.reshape(num_batches, -1)
        #timesteps = timesteps[:, 64:]
        #timesteps = timesteps.reshape(-1)
        #############################################################################

        loss_mse, loss_energy = self.portable_diff.graph_loss(
            batch.y.float(), 
            timesteps, 
            None,
            x_initial=batch, 
            x_0_neg=x_0_neg,
        )

        return loss_mse, loss_energy




# Graph Network Simulator used by bouncing-ball SPH training

def build_mlp(hidden_size: int, num_hidden_layers: int, output_size: int) -> nn.Module:
    """Builds an MLP matching the TF implementation."""
    layers = []
    for i in range(num_hidden_layers):
        layers.extend([
            nn.Linear(hidden_size if i > 0 else hidden_size, hidden_size),
            nn.ReLU()
        ])
    layers.append(nn.Linear(hidden_size, output_size))
    return nn.Sequential(*layers)


def build_mlp_with_layer_norm(input_size: int, hidden_size: int, num_hidden_layers: int, output_size: int) -> nn.Module:
    """Builds MLP with LayerNorm matching TF implementation."""
    mlp = build_mlp_input_aware(input_size, hidden_size, num_hidden_layers, output_size)
    return nn.Sequential(mlp, nn.LayerNorm(output_size))


def build_mlp_input_aware(input_size: int, hidden_size: int, num_hidden_layers: int, output_size: int) -> nn.Module:
    """Builds MLP with proper input size handling."""
    if num_hidden_layers == 0:
        return nn.Linear(input_size, output_size)
    
    layers = [nn.Linear(input_size, hidden_size), nn.ReLU()]
    for _ in range(num_hidden_layers - 1):
        layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
    layers.append(nn.Linear(hidden_size, output_size))
    return nn.Sequential(*layers)


class GraphIndependent(nn.Module):
    """Independent encoding of nodes and edges, matching TF GraphIndependent."""
    
    def __init__(self, node_model_fn, edge_model_fn):
        super().__init__()
        self.node_model = node_model_fn
        self.edge_model = edge_model_fn
    
    def forward(self, nodes, edges):
        encoded_nodes = self.node_model(nodes) if nodes is not None else None
        encoded_edges = self.edge_model(edges) if edges is not None else None
        return encoded_nodes, encoded_edges


def build_gnn():
    from torch_geometric.nn import MessagePassing
    class InteractionNetwork(MessagePassing):
        """
        PyTorch Geometric implementation of InteractionNetwork matching TF version.
        This combines message passing with edge updates.
        """
        
        def __init__(self, edge_model_fn, node_model_fn, latent_size):
            super().__init__(aggr='add')
            self.latent_size = latent_size
            
            # Edge model processes [sender_features, receiver_features, edge_features]
            self.edge_model = edge_model_fn
            
            # Node model processes [node_features, aggregated_messages]
            self.node_model = node_model_fn
        
        def forward(self, x, edge_index, edge_attr):
            # Propagate messages and update both nodes and edges
            updated_x, updated_edge_attr = self.propagate(
                edge_index, x=x, edge_attr=edge_attr, return_updated_edges=True
            )
            return updated_x, updated_edge_attr
        
        def message(self, x_i, x_j, edge_attr):
            # x_i: receiver features, x_j: sender features
            # Concatenate sender, receiver, and edge features
            if edge_attr is not None:
                edge_input = torch.cat([x_j, x_i, edge_attr], dim=-1)
            else:
                edge_input = torch.cat([x_j, x_i], dim=-1)
            
            # Update edge features (these become the messages)
            updated_edges = self.edge_model(edge_input)
            return updated_edges
        
        def update(self, aggr_out, x):
            # Combine original node features with aggregated messages
            node_input = torch.cat([x, aggr_out], dim=-1)
            updated_nodes = self.node_model(node_input)
            return updated_nodes
        
        def propagate(self, edge_index, x, edge_attr, return_updated_edges=False):
            # Custom propagate to handle edge updates
            row, col = edge_index
            
            # Compute messages (which are the updated edge features)
            messages = self.message(x[col], x[row], edge_attr)
            
            # Aggregate messages
            aggr_out = self.aggregate(messages, row, dim_size=x.size(0))
            
            # Update nodes
            updated_x = self.update(aggr_out, x)
            
            if return_updated_edges:
                return updated_x, messages
            return updated_x
    return InteractionNetwork


class GNS(nn.Module):
    """
    Modified GNN4DPI to match the TF EncodeProcessDecode architecture.
    """
    
    def __init__(self, input_node_size, input_edge_size, latent_size, mlp_hidden_size, mlp_num_hidden_layers, num_message_passing_steps, output_dim, num_steps=None):
        super(GNS, self).__init__()
        
        # Create the EncodeProcessDecode model
        self.epd_model = EncodeProcessDecode(
            input_node_size=input_node_size,
            input_edge_size=input_edge_size,
            latent_size=latent_size,
            mlp_hidden_size=mlp_hidden_size,
            mlp_num_hidden_layers=mlp_num_hidden_layers,
            num_message_passing_steps=num_message_passing_steps,
            output_size=output_dim,
            num_steps=num_steps
        )
    
    def forward(self, batch, t=None):
        # Forward pass through EncodeProcessDecode
        batch.edge_attr = torch.ones((batch.edge_index.shape[1], 1), device=batch.x.device)
        output = self.epd_model(batch.x, batch.edge_attr, batch.edge_index, t=t)
        
        return output

    def graph_loss(self, batch):
        pred = self.forward(batch)
        loss_fn = nn.MSELoss()
        pred = pred.reshape(-1)
        label = batch.y.reshape(-1)
        loss = loss_fn(pred, label)
        return loss, torch.tensor(0.0)


class EncodeProcessDecode(nn.Module):
    """
    PyTorch implementation of the TF EncodeProcessDecode model.
    """
    
    def __init__(
        self,
        input_node_size: int,
        input_edge_size: int,
        latent_size: int,
        mlp_hidden_size: int,
        mlp_num_hidden_layers: int,
        num_message_passing_steps: int,
        output_size: int,
        num_steps: int = None
    ):
        super().__init__()
        
        self.latent_size = latent_size
        self.mlp_hidden_size = mlp_hidden_size
        self.mlp_num_hidden_layers = mlp_num_hidden_layers
        self.num_message_passing_steps = num_message_passing_steps
        self.output_size = output_size
        
        # Build encoder network (GraphIndependent)
        node_encoder_fn = build_mlp_with_layer_norm(
            input_node_size, mlp_hidden_size, mlp_num_hidden_layers, latent_size
        )
        edge_encoder_fn = build_mlp_with_layer_norm(
            input_edge_size, mlp_hidden_size, mlp_num_hidden_layers, latent_size
        )
        self.encoder_network = GraphIndependent(node_encoder_fn, edge_encoder_fn)
        
        # Build processor networks (multiple InteractionNetworks)
        self.processor_networks = nn.ModuleList()
        for _ in range(num_message_passing_steps):
            # Edge model input: [sender_latent, receiver_latent, edge_latent]
            edge_model_fn = build_mlp_with_layer_norm(
                3 * latent_size, mlp_hidden_size, mlp_num_hidden_layers, latent_size
            )
            # Node model input: [node_latent, aggregated_messages]
            node_model_fn = build_mlp_with_layer_norm(
                2 * latent_size, mlp_hidden_size, mlp_num_hidden_layers, latent_size
            )
            
            processor = build_gnn()(edge_model_fn, node_model_fn, latent_size)
            self.processor_networks.append(processor)
        
        # Build decoder network
        self.decoder_network = build_mlp_input_aware(
            latent_size, mlp_hidden_size, mlp_num_hidden_layers, output_size
        )

        if num_steps is not None:
            self.num_steps = num_steps
            self.timestep_embedding = nn.Embedding(num_steps, latent_size)
    
    def _encode(self, nodes, edges):
        """Encode input graph into latent representation."""
        latent_nodes, latent_edges = self.encoder_network(nodes, edges)
        return latent_nodes, latent_edges
    
    def _process(self, latent_nodes, latent_edges, edge_index):
        """Process with multiple message passing steps."""
        current_nodes = latent_nodes
        current_edges = latent_edges
        
        for processor in self.processor_networks:
            # One step of message passing
            current_edges_copy = current_edges.clone()
            current_nodes_copy = current_nodes.clone()
            new_nodes, new_edges = processor(current_nodes, edge_index, current_edges)
            
            # Add residual connections (matching TF implementation)
            current_nodes = new_nodes + current_nodes_copy
            current_edges = new_edges + current_edges_copy
        
        return current_nodes, current_edges
    
    def _decode(self, latent_nodes):
        """Decode from latent graph."""
        return self.decoder_network(latent_nodes)
    
    def forward(self, nodes, edges, edge_index, t=None):
        """Forward pass matching TF implementation."""
        # Encode
        latent_nodes, latent_edges = self._encode(nodes, edges)

        if t is not None and hasattr(self, 'num_steps'):
            # Add timestep embedding to latent nodes
            t_emb = self.timestep_embedding(t)
            latent_nodes = latent_nodes + t_emb
        
        # Process
        processed_nodes, processed_edges = self._process(latent_nodes, latent_edges, edge_index)
        
        # Decode
        output = self._decode(processed_nodes)
        
        return output


class Extended_DPINetGNNEBMComp(nn.Module):

    def __init__(self, dpi_ebm_comp, gn_ebm):
        super(Extended_DPINetGNNEBMComp, self).__init__()
        self.dpi_ebm_comp = dpi_ebm_comp
        self.gn_ebm = gn_ebm

    def neg_logp_unnorm(self, x, timestep, x_initial):
        energy_dpi = self.dpi_ebm_comp.neg_logp_unnorm(x, timestep, x_initial)
        energy_gn = self.gn_ebm.neg_logp_unnorm(x, timestep, x_initial)
        energy = energy_dpi + energy_gn
        return energy

    def forward(self, x, timestep, x_initial):
        grad_dpi = self.dpi_ebm_comp(x, timestep, x_initial.clone())
        grad_gn = self.gn_ebm(x, timestep, x_initial.clone())
        grad = grad_dpi + grad_gn
        return grad


class GNN4DPI(nn.Module):
    """
    Modified GNN4DPI to match the TF EncodeProcessDecode architecture.
    """
    
    def __init__(self, args, stat, phases_dict, hidden_dim, output_dim, residual=False, use_gpu=False, num_steps=None, input_node_size=None):
        super(GNN4DPI, self).__init__()
        self.args = args
        self.stat = stat
        self.use_gpu = use_gpu
        
        # Extract dimensions from args
        state_dim = args.state_dim
        attr_dim = args.attr_dim
        relation_dim = args.relation_dim
        
        # Node feature dimension (concatenation of attr and state)
        if input_node_size is None:
            input_node_size = attr_dim + state_dim
        input_edge_size = relation_dim
        
        # Get parameters
        latent_size = getattr(args, 'latent_size', hidden_dim)
        mlp_hidden_size = getattr(args, 'mlp_hidden_size', hidden_dim) 
        mlp_num_hidden_layers = getattr(args, 'mlp_num_hidden_layers', 2)
        num_message_passing_steps = getattr(args, 'num_message_passing_steps', 1)
        
        # Create the EncodeProcessDecode model
        self.epd_model = EncodeProcessDecode(
            input_node_size=input_node_size,
            input_edge_size=input_edge_size,
            latent_size=latent_size,
            mlp_hidden_size=mlp_hidden_size,
            mlp_num_hidden_layers=mlp_num_hidden_layers,
            num_message_passing_steps=num_message_passing_steps,
            output_size=output_dim,
            num_steps=num_steps
        )
    
    def forward(self, batch, t=None):
        # Forward pass through EncodeProcessDecode
        batch.edge_attr = torch.ones((batch.edge_index.shape[1], 1), device=batch.x.device)
        output = self.epd_model(batch.x, batch.edge_attr, batch.edge_index, t=t)
        
        return output

    def loss(self, batch):
        pred = self.forward(batch)
        loss_fn = nn.MSELoss()
        pred = pred.reshape(-1)
        label = batch.y.reshape(-1)
        loss = loss_fn(pred, label)
        return loss, torch.tensor(0.0)


class GNN4DPI_Wrapper(nn.Module):
    def __init__(self,
                 net):
        super(GNN4DPI_Wrapper, self).__init__()
        self.net = net

    def neg_logp_unnorm(self, x, t, x_initial=None):
        data = x_initial
        data.x = torch.cat((data.x, x), dim=-1)
        energy_score = self.net(data, t=t)
        data.x = data.x[:, :data.x.shape[1] - x.shape[1]] # restore data.x to original
        res = torch.norm(energy_score, dim=-1)
        return res

    def forward(self, x, t, x_initial=None):
        torch.set_grad_enabled(True)

        if self.training:
            create_graph = True
        else:
            create_graph = False

        x.requires_grad_(requires_grad=True)
        out = self.neg_logp_unnorm(x, t, x_initial=x_initial)
        epsilon = torch.autograd.grad(outputs=out.sum(), inputs=x, create_graph=create_graph)
        return epsilon[0]


# ---- Classic DPI (ported from bak for eval_particles / train_particles) ----

class RelationEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(RelationEncoder, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
            nn.ReLU()
        )

    def forward(self, x):
        '''
        Args:
            x: [n_relations, input_size]
        Returns:
            [n_relations, output_size]
        '''
        return self.model(x)


class ParticleEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ParticleEncoder, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
            nn.ReLU()
        )

    def forward(self, x):
        '''
        Args:
            x: [n_particles, input_size]
        Returns:
            [n_particles, output_size]
        '''
        # print(x.size())
        return self.model(x)


class Propagator(nn.Module):
    def __init__(self, input_size, output_size, residual=False):
        super(Propagator, self).__init__()

        self.residual = residual

        self.linear = nn.Linear(input_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x, res=None):
        '''
        Args:
            x: [n_relations/n_particles, input_size]
        Returns:
            [n_relations/n_particles, output_size]
        '''
        if self.residual:
            x = self.relu(self.linear(x) + res)
        else:
            x = self.relu(self.linear(x))

        return x


class ParticlePredictor(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ParticlePredictor, self).__init__()

        self.linear_0 = nn.Linear(input_size, hidden_size)
        self.linear_1 = nn.Linear(hidden_size, hidden_size)
        self.linear_2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        '''
        Args:
            x: [n_particles, input_size]
        Returns:
            [n_particles, output_size]
        '''
        x = self.relu(self.linear_0(x))
        x = self.relu(self.linear_1(x))

        return self.linear_2(x)


class DPINet(nn.Module):
    def __init__(self, args, stat, phases_dict, residual=False, use_gpu=False):

        super(DPINet, self).__init__()

        self.args = args

        state_dim = args.state_dim
        attr_dim = args.attr_dim
        relation_dim = args.relation_dim
        nf_particle = args.nf_particle
        nf_relation = args.nf_relation
        nf_effect = args.nf_effect

        self.nf_effect = args.nf_effect

        self.stat = stat
        self.use_gpu = use_gpu
        self.residual = residual

        if use_gpu:
            self.pi = Variable(torch.FloatTensor([np.pi])).cuda()
            self.dt = Variable(torch.FloatTensor([args.dt])).cuda()
            self.mean_v = Variable(torch.FloatTensor(stat[1][:, 0])).cuda()
            self.std_v = Variable(torch.FloatTensor(stat[1][:, 1])).cuda()
            self.mean_p = Variable(torch.FloatTensor(stat[0][:3, 0])).cuda()
            self.std_p = Variable(torch.FloatTensor(stat[0][:3, 1])).cuda()
        else:
            self.pi = Variable(torch.FloatTensor([np.pi]))
            self.dt = Variable(torch.FloatTensor(args.dt))
            self.mean_v = Variable(torch.FloatTensor(stat[1][:, 0]))
            self.std_v = Variable(torch.FloatTensor(stat[1][:, 1]))
            self.mean_p = Variable(torch.FloatTensor(stat[0][:3, 0]))
            self.std_p = Variable(torch.FloatTensor(stat[0][:3, 1]))

        # (1) particle attr (2) state
        self.particle_encoder_list = nn.ModuleList()
        for i in range(args.n_stages):
            # print(attr_dim + state_dim * 2)
            self.particle_encoder_list.append(
                ParticleEncoder(attr_dim + state_dim * 2, nf_particle, nf_effect))

        # (1) sender attr (2) receiver attr (3) state receiver (4) state_diff (5) relation attr
        self.relation_encoder_list = nn.ModuleList()
        for i in range(args.n_stages):
            self.relation_encoder_list.append(RelationEncoder(
                2 * attr_dim + 4 * state_dim + relation_dim,
                nf_relation, nf_relation))

        # (1) relation encode (2) sender effect (3) receiver effect
        self.relation_propagator_list = nn.ModuleList()
        for i in range(args.n_stages):
            self.relation_propagator_list.append(Propagator(nf_relation + 2 * nf_effect, nf_effect))

        # (1) particle encode (2) particle effect
        self.particle_propagator_list = nn.ModuleList()
        for i in range(args.n_stages):
            self.particle_propagator_list.append(Propagator(2 * nf_effect, nf_effect, self.residual))

        # (1) set particle effect
        self.rigid_particle_predictor = ParticlePredictor(nf_effect, nf_effect, 7)  # predict rigid motion
        self.fluid_particle_predictor = ParticlePredictor(nf_effect, nf_effect, args.position_dim)

    def rotation_matrix_from_quaternion(self, params):
        # params dim - 4: w, x, y, z

        if self.use_gpu:
            one = Variable(torch.ones(1, 1)).cuda()
            zero = Variable(torch.zeros(1, 1)).cuda()
        else:
            one = Variable(torch.ones(1, 1))
            zero = Variable(torch.zeros(1, 1))

        # multiply the rotation matrix from the right-hand side
        # the matrix should be the transpose of the conventional one

        # Reference
        # http://www.euclideanspace.com/maths/geometry/rotations/conversions/quaternionToMatrix/index.htm

        params = params / torch.norm(params)
        w, x, y, z = params[0].view(1, 1), params[1].view(1, 1), params[2].view(1, 1), params[3].view(1, 1)

        rot = torch.cat((
            torch.cat((one-y*y*2-z*z*2, x*y*2+z*w*2, x*z*2-y*w*2), 1),
            torch.cat((x*y*2-z*w*2, one-x*x*2-z*z*2, y*z*2+x*w*2), 1),
            torch.cat((x*z*2+y*w*2, y*z*2-x*w*2, one-x*x*2-y*y*2), 1)), 0)

        return rot

    def forward(self, attr, state, Rr, Rs, Ra, n_particles, node_r_idx, node_s_idx, pstep,
                instance_idx, phases_dict, verbose=0):

        '''
        attr: [n_particles, attr_dim] particles discrete attributes
        state: [n_particles, state_dim] particles continuous states: position, velocity, quaternion?
        Rr, Rs: list of len 4:
            1.  [..., YYY] sparse matrix
            2.  [8, 216] 
            3.  [8, 64]
            4.  [216, 216]
        Ra: list of len 4:
            1. [YYY]
            2. [216]
            3. [64]
            4. [216]
        node_r_idx, node_s_idx: list of len 4:
            1. [n_particles]
            2. [8]
            3. [8]
            4. [216]
        pstep: [2,1,2,1]
        instance_idx: [0, 215, num_particles]
        '''

        # calculate particle encoding
        if self.use_gpu:
            particle_effect = Variable(torch.zeros((attr.size(0), self.nf_effect)).cuda())
        else:
            particle_effect = Variable(torch.zeros((attr.size(0), self.nf_effect)))

        # add offset to center-of-mass for rigids to attr
        if self.use_gpu:
            offset = Variable(torch.zeros((attr.size(0), state.size(1))).cuda())
        else:
            offset = Variable(torch.zeros((attr.size(0), state.size(1))))

        for i in range(len(instance_idx) - 1):
            st, ed = instance_idx[i], instance_idx[i + 1]
            if phases_dict['material'][i] == 'rigid':
                c = torch.mean(state[st:ed], dim=0)
                #offset[st:ed] = state[st:ed] - c
                offset = offset.clone()
                offset[st:ed] = state[st:ed] - c
        attr = torch.cat([attr, offset], 1)

        n_stage = len(Rr)
        for s in range(n_stage):
            if verbose:
                print("=== Stage", s)
            Rrp = Rr[s].t()
            Rsp = Rs[s].t()

            # receiver_attr, sender_attr
            attr_r = attr[node_r_idx[s]]
            attr_s = attr[node_s_idx[s]]
            attr_r_rel = Rrp.mm(attr_r)
            attr_s_rel = Rsp.mm(attr_s)

            # receiver_state, sender_state
            state_r = state[node_r_idx[s]]
            state_s = state[node_s_idx[s]]
            state_r_rel = Rrp.mm(state_r)
            state_s_rel = Rsp.mm(state_s)
            state_diff = state_r_rel - state_s_rel

            # particle encode
            if verbose:
                print('attr_r', attr_r.shape, 'state_r', state_r.shape)
            particle_encode = self.particle_encoder_list[s](torch.cat([attr_r, state_r], 1))

            # calculate relation encoding
            relation_encode = self.relation_encoder_list[s](
                torch.cat([attr_r_rel, attr_s_rel, state_r_rel, state_s_rel, Ra[s]], 1))
            if verbose:
                print("relation encode:", relation_encode.size())

            for i in range(pstep[s]):
                if verbose:
                    print("pstep", i)
                    print("Receiver index range", np.min(node_r_idx[s]), np.max(node_r_idx[s]))
                    print("Sender index range", np.min(node_s_idx[s]), np.max(node_s_idx[s]))

                effect_p_r = particle_effect[node_r_idx[s]]
                effect_p_s = particle_effect[node_s_idx[s]]

                receiver_effect = Rrp.mm(effect_p_r)
                sender_effect = Rsp.mm(effect_p_s)

                # calculate relation effect
                effect_rel = self.relation_propagator_list[s](
                    torch.cat([relation_encode, receiver_effect, sender_effect], 1))
                if verbose:
                    print("relation effect:", effect_rel.size())

                # calculate particle effect by aggregating relation effect
                effect_p_r_agg = Rr[s].mm(effect_rel)

                # calculate particle effect
                effect_p = self.particle_propagator_list[s](
                    torch.cat([particle_encode, effect_p_r_agg], 1),
                    res=effect_p_r)
                if verbose:
                    print("particle effect:", effect_p.size())

                #particle_effect[node_r_idx[s]] = effect_p
                new_particle_effect = particle_effect.clone()
                new_particle_effect[node_r_idx[s]] = effect_p
                particle_effect = new_particle_effect

        pred = []
        for i in range(len(instance_idx) - 1):
            st, ed = instance_idx[i], instance_idx[i + 1]

            if phases_dict['material'][i] == 'rigid':
                t = self.rigid_particle_predictor(torch.mean(particle_effect[st:ed], 0)).view(-1)

                R = self.rotation_matrix_from_quaternion(t[:4])
                b = t[4:] * self.std_p

                p_0 = state[st:ed, :3] * self.std_p + self.mean_p
                c = torch.mean(p_0, dim=0)
                p_1 = torch.mm(p_0 - c, R) + b + c
                v = (p_1 - p_0) / self.dt
                pred.append((v - self.mean_v) / self.std_v)

            elif phases_dict['material'][i] == 'fluid':
                #pred.append(self.fluid_particle_predictor(particle_effect[st:ed]))
                pred.append(self.fluid_particle_predictor(particle_effect[st:ed].clone()).clone())

        pred = torch.cat(pred, 0)

        if verbose:
            print("pred:", pred.size())

        return pred

    def loss(
        self,
        target,
        attr,
        state,
        Rr,
        Rs,
        Ra,
        n_particles,
        node_r_idx,
        node_s_idx,
        pstep,
        instance_idx,
        phases_dict,
        verbose=0,
    ):
        """
        Compute prediction loss from a single forward pass.

        This mirrors the external criterion used in `train_particles.py`.
        """
        predicted = self.forward(
            attr,
            state,
            Rr,
            Rs,
            Ra,
            n_particles,
            node_r_idx,
            node_s_idx,
            pstep,
            instance_idx,
            phases_dict,
            verbose,
        )
        return F.mse_loss(predicted, target)


class DPINetEBM(nn.Module):

    def __init__(self, args, stat, phases_dict, residual=False, use_gpu=False):

        super(DPINetEBM, self).__init__()

        self.args = args

        state_dim = args.state_dim + 3 # we extend it to include the generated data
        attr_dim = args.attr_dim
        relation_dim = args.relation_dim
        nf_particle = args.nf_particle
        nf_relation = args.nf_relation
        nf_effect = args.nf_effect

        self.nf_effect = args.nf_effect

        self.stat = stat
        self.use_gpu = use_gpu
        self.residual = residual

        if use_gpu:
            self.pi = Variable(torch.FloatTensor([np.pi])).cuda()
            self.dt = Variable(torch.FloatTensor([args.dt])).cuda()
            self.mean_v = Variable(torch.FloatTensor(stat[1][:, 0])).cuda()
            self.std_v = Variable(torch.FloatTensor(stat[1][:, 1])).cuda()
            self.mean_p = Variable(torch.FloatTensor(stat[0][:3, 0])).cuda()
            self.std_p = Variable(torch.FloatTensor(stat[0][:3, 1])).cuda()
        else:
            self.pi = Variable(torch.FloatTensor([np.pi]))
            self.dt = Variable(torch.FloatTensor(args.dt))
            self.mean_v = Variable(torch.FloatTensor(stat[1][:, 0]))
            self.std_v = Variable(torch.FloatTensor(stat[1][:, 1]))
            self.mean_p = Variable(torch.FloatTensor(stat[0][:3, 0]))
            self.std_p = Variable(torch.FloatTensor(stat[0][:3, 1]))

        # (1) particle attr (2) state
        self.particle_encoder_list = nn.ModuleList()
        for i in range(args.n_stages):
            # print(attr_dim + state_dim * 2)
            self.particle_encoder_list.append(
                ParticleEncoder(attr_dim + state_dim * 2, nf_particle, nf_effect))

        # (1) sender attr (2) receiver attr (3) state receiver (4) state_diff (5) relation attr
        self.relation_encoder_list = nn.ModuleList()
        for i in range(args.n_stages):
            self.relation_encoder_list.append(RelationEncoder(
                2 * attr_dim + 4 * state_dim + relation_dim,
                nf_relation, nf_relation))

        # (1) relation encode (2) sender effect (3) receiver effect
        self.relation_propagator_list = nn.ModuleList()
        for i in range(args.n_stages):
            self.relation_propagator_list.append(Propagator(nf_relation + 2 * nf_effect, nf_effect))

        # (1) particle encode (2) particle effect
        self.particle_propagator_list = nn.ModuleList()
        for i in range(args.n_stages):
            self.particle_propagator_list.append(Propagator(2 * nf_effect, nf_effect, self.residual))

        # (1) set particle effect
        self.rigid_particle_predictor = MLPModel(
            n_steps=args.num_steps,
            n_steps_annealed=None,
            n_layers=5,
            x_dim=nf_effect + 3,
            h_dim=128,
            out_dim=7,
            emb_dim=128,
            widen=2)
        self.fluid_particle_predictor = MLPModel(
            n_steps=args.num_steps,
            n_steps_annealed=None,
            n_layers=5,
            x_dim=nf_effect + 3,
            h_dim=128,
            out_dim=7,
            emb_dim=128,
            widen=2)
        
    def rotation_matrix_from_quaternion(self, params):
        # params dim - 4: w, x, y, z

        if self.use_gpu:
            one = Variable(torch.ones(1, 1)).cuda()
            zero = Variable(torch.zeros(1, 1)).cuda()
        else:
            one = Variable(torch.ones(1, 1))
            zero = Variable(torch.zeros(1, 1))

        # multiply the rotation matrix from the right-hand side
        # the matrix should be the transpose of the conventional one

        # Reference
        # http://www.euclideanspace.com/maths/geometry/rotations/conversions/quaternionToMatrix/index.htm

        params = params / torch.norm(params)
        w, x, y, z = params[0].view(1, 1), params[1].view(1, 1), params[2].view(1, 1), params[3].view(1, 1)

        rot = torch.cat((
            torch.cat((one-y*y*2-z*z*2, x*y*2+z*w*2, x*z*2-y*w*2), 1),
            torch.cat((x*y*2-z*w*2, one-x*x*2-z*z*2, y*z*2+x*w*2), 1),
            torch.cat((x*z*2+y*w*2, y*z*2-x*w*2, one-x*x*2-y*y*2), 1)), 0)

        return rot

    def forward(self, x, timestep, x_initial):

        '''
        attr: [n_particles, attr_dim] particles discrete attributes
        state: [n_particles, state_dim] particles continuous states: position, velocity, quaternion?
        Rr, Rs: list of len 4:
            1.  [..., YYY] sparse matrix
            2.  [8, 216] 
            3.  [8, 64]
            4.  [216, 216]
        Ra: list of len 4:
            1. [YYY]
            2. [216]
            3. [64]
            4. [216]
        node_r_idx, node_s_idx: list of len 4:
            1. [n_particles]
            2. [8]
            3. [8]
            4. [216]
        pstep: [2,1,2,1]
        instance_idx: [0, 215, num_particles]
        '''

        attr, state, Rr, Rs, Ra, n_particles, node_r_idx, node_s_idx, pstep, instance_idx, phases_dict = x_initial
        verbose = False
        stage_num_nodes = node_r_idx[1].shape[0]
        x = torch.cat((x, torch.zeros((stage_num_nodes, x.shape[1]), device=x.device)), dim=0)

        state = torch.cat((state, x), dim=-1)

        # calculate particle encoding
        if self.use_gpu:
            particle_effect = Variable(torch.zeros((attr.size(0), self.nf_effect)).cuda())
        else:
            particle_effect = Variable(torch.zeros((attr.size(0), self.nf_effect)))

        # add offset to center-of-mass for rigids to attr
        if self.use_gpu:
            offset = Variable(torch.zeros((attr.size(0), state.size(1))).cuda())
        else:
            offset = Variable(torch.zeros((attr.size(0), state.size(1))))

        for i in range(len(instance_idx) - 1):
            st, ed = instance_idx[i], instance_idx[i + 1]
            if phases_dict['material'][i] == 'rigid':
                c = torch.mean(state[st:ed], dim=0)
                #offset[st:ed] = state[st:ed] - c
                offset = offset.clone()
                offset[st:ed] = state[st:ed] - c
        attr = torch.cat([attr, offset], 1)

        n_stage = len(Rr)
        for s in range(n_stage):
            if verbose:
                print("=== Stage", s)
            Rrp = Rr[s].t()
            Rsp = Rs[s].t()

            # receiver_attr, sender_attr
            attr_r = attr[node_r_idx[s]]
            attr_s = attr[node_s_idx[s]]
            attr_r_rel = Rrp.mm(attr_r)
            attr_s_rel = Rsp.mm(attr_s)

            # receiver_state, sender_state
            state_r = state[node_r_idx[s]]
            state_s = state[node_s_idx[s]]
            state_r_rel = Rrp.mm(state_r)
            state_s_rel = Rsp.mm(state_s)
            state_diff = state_r_rel - state_s_rel

            # particle encode
            if verbose:
                print('attr_r', attr_r.shape, 'state_r', state_r.shape)
            particle_encode = self.particle_encoder_list[s](torch.cat([attr_r, state_r], 1))

            # calculate relation encoding
            relation_encode = self.relation_encoder_list[s](
                torch.cat([attr_r_rel, attr_s_rel, state_r_rel, state_s_rel, Ra[s]], 1))
            if verbose:
                print("relation encode:", relation_encode.size())

            for i in range(pstep[s]):
                if verbose:
                    print("pstep", i)
                    print("Receiver index range", np.min(node_r_idx[s]), np.max(node_r_idx[s]))
                    print("Sender index range", np.min(node_s_idx[s]), np.max(node_s_idx[s]))

                effect_p_r = particle_effect[node_r_idx[s]]
                effect_p_s = particle_effect[node_s_idx[s]]

                receiver_effect = Rrp.mm(effect_p_r)
                sender_effect = Rsp.mm(effect_p_s)

                # calculate relation effect
                effect_rel = self.relation_propagator_list[s](
                    torch.cat([relation_encode, receiver_effect, sender_effect], 1))
                if verbose:
                    print("relation effect:", effect_rel.size())

                # calculate particle effect by aggregating relation effect
                effect_p_r_agg = Rr[s].mm(effect_rel)

                # calculate particle effect
                effect_p = self.particle_propagator_list[s](
                    torch.cat([particle_encode, effect_p_r_agg], 1),
                    res=effect_p_r)
                if verbose:
                    print("particle effect:", effect_p.size())

                #particle_effect[node_r_idx[s]] = effect_p
                new_particle_effect = particle_effect.clone()
                new_particle_effect[node_r_idx[s]] = effect_p
                particle_effect = new_particle_effect

        pred = []
        for i in range(len(instance_idx) - 1):
            st, ed = instance_idx[i], instance_idx[i + 1]

            if phases_dict['material'][i] == 'rigid':
                particle_effect_rigid = torch.mean(particle_effect[st:ed], 0, keepdim=True).repeat(ed - st, 1)
                t = self.rigid_particle_predictor(x[st:ed], timestep[st:ed], x_initial=particle_effect_rigid)
                pred.append(t.clone())
                '''
                R = self.rotation_matrix_from_quaternion(t[:4])
                b = t[4:] * self.std_p

                p_0 = state[st:ed, :3] * self.std_p + self.mean_p
                c = torch.mean(p_0, dim=0)
                p_1 = torch.mm(p_0 - c, R) + b + c
                v = (p_1 - p_0) / self.dt
                pred.append((v - self.mean_v) / self.std_v)
                '''

            elif phases_dict['material'][i] == 'fluid':
                #pred.append(self.fluid_particle_predictor(particle_effect[st:ed]))
                pred.append(self.fluid_particle_predictor(x[st:ed], timestep[st:ed], x_initial=particle_effect[st:ed]).clone())

        pred = torch.cat(pred, 0)

        if verbose:
            print("pred:", pred.size())

        return pred


class DPINetEBMComp(nn.Module):

    def __init__(self, diffusion, mlp_interaction, mlp_self, mlp_rigid, args, stat, phases_dict, residual=False, use_gpu=False):

        super(DPINetEBMComp, self).__init__()

        self.args = args
        self.diffusion = diffusion

        state_dim = args.state_dim + 3 # we extend it to include the generated data
        attr_dim = args.attr_dim
        relation_dim = args.relation_dim
        nf_particle = args.nf_particle
        nf_relation = args.nf_relation
        nf_effect = args.nf_effect

        self.nf_effect = args.nf_effect

        self.stat = stat
        self.use_gpu = use_gpu
        self.residual = residual

        if use_gpu:
            self.pi = Variable(torch.FloatTensor([np.pi])).cuda()
            self.dt = Variable(torch.FloatTensor([args.dt])).cuda()
            self.mean_v = Variable(torch.FloatTensor(stat[1][:, 0])).cuda()
            self.std_v = Variable(torch.FloatTensor(stat[1][:, 1])).cuda()
            self.mean_p = Variable(torch.FloatTensor(stat[0][:3, 0])).cuda()
            self.std_p = Variable(torch.FloatTensor(stat[0][:3, 1])).cuda()
        else:
            self.pi = Variable(torch.FloatTensor([np.pi]))
            self.dt = Variable(torch.FloatTensor(args.dt))
            self.mean_v = Variable(torch.FloatTensor(stat[1][:, 0]))
            self.std_v = Variable(torch.FloatTensor(stat[1][:, 1]))
            self.mean_p = Variable(torch.FloatTensor(stat[0][:3, 0]))
            self.std_p = Variable(torch.FloatTensor(stat[0][:3, 1]))

        self.mlp_interaction = mlp_interaction
        self.mlp_self = mlp_self
        self.mlp_rigid = mlp_rigid
        
    def rotation_matrix_from_quaternion(self, params):
        # params dim - 4: w, x, y, z

        if self.use_gpu:
            one = Variable(torch.ones(1, 1)).cuda()
            zero = Variable(torch.zeros(1, 1)).cuda()
        else:
            one = Variable(torch.ones(1, 1))
            zero = Variable(torch.zeros(1, 1))

        # multiply the rotation matrix from the right-hand side
        # the matrix should be the transpose of the conventional one

        # Reference
        # http://www.euclideanspace.com/maths/geometry/rotations/conversions/quaternionToMatrix/index.htm

        params = params / torch.norm(params)
        w, x, y, z = params[0].view(1, 1), params[1].view(1, 1), params[2].view(1, 1), params[3].view(1, 1)

        rot = torch.cat((
            torch.cat((one-y*y*2-z*z*2, x*y*2+z*w*2, x*z*2-y*w*2), 1),
            torch.cat((x*y*2-z*w*2, one-x*x*2-z*z*2, y*z*2+x*w*2), 1),
            torch.cat((x*z*2+y*w*2, y*z*2-x*w*2, one-x*x*2-y*y*2), 1)), 0)

        return rot

    def forward(self, x, timestep, x_initial):

        '''
        attr: [n_particles, attr_dim] particles discrete attributes
        state: [n_particles, state_dim] particles continuous states: position, velocity, quaternion?
        Rr, Rs: list of len 4:
            1.  [..., YYY] sparse matrix
            2.  [8, 216] 
            3.  [8, 64]
            4.  [216, 216]
        Ra: list of len 4:
            1. [YYY]
            2. [216]
            3. [64]
            4. [216]
        node_r_idx, node_s_idx: list of len 4:
            1. [n_particles]
            2. [8]
            3. [8]
            4. [216]
        pstep: [2,1,2,1]
        instance_idx: [0, 215, num_particles]
        '''

        attr, state, Rr, Rs, Ra, n_particles, node_r_idx, node_s_idx, pstep, instance_idx, phases_dict = x_initial
        verbose = False
        stage_num_nodes = node_r_idx[1].shape[0]
        
        x_info = torch.cat((attr[:n_particles], state[:n_particles]), dim=-1)
        grad = torch.zeros_like(x)

        Rrj = Rr[0].coalesce()
        Rsj = Rs[0].coalesce()

        Rr_idx = Rrj.indices()
        Rs_idx = Rsj.indices()

        # column index (edge id)
        Rr_col = Rr_idx[1]
        Rs_col = Rs_idx[1]

        # align sender and receiver by edge id
        # sorting ensures both are in matching edge order
        Rr_order = torch.argsort(Rr_col)
        Rs_order = torch.argsort(Rs_col)

        receivers = Rr_idx[0][Rr_order]
        senders   = Rs_idx[0][Rs_order]

        edge_index = torch.stack([senders, receivers], dim=0)

        # Make edge_index undirected
        from torch_geometric.utils import to_undirected
        edge_index_undirected = to_undirected(edge_index)
        senders = edge_index_undirected[0]
        receivers = edge_index_undirected[1]
        
        x_sender = x[senders]
        x_receivers = x[receivers]
        x_init_sender = x_info[senders]
        x_init_receivers = x_info[receivers]

        out_inner = self.mlp_interaction(x_sender, t=timestep[senders], x_initial=torch.cat((x_receivers, x_init_sender, x_init_receivers), dim=-1))
        from torch_scatter import scatter_add, scatter_mean
        out = scatter_add(out_inner, senders, dim=0, dim_size=x.shape[0])
        grad += out

        rigid_idx = instance_idx[1]
        # filter edge_index whose ids are equal or below rigid_idx
        edge_index_rigid = edge_index_undirected[:, edge_index_undirected[0] < rigid_idx]
        from torch_geometric.utils import to_undirected
        edge_index_rigid = to_undirected(edge_index_rigid)
        # if len of edge_index_rigid is 0, skip
        if edge_index_rigid.size(1) > 0:
            out = self.mlp_rigid(x, timestep, x_initial=(edge_index_rigid, x_info, rigid_idx))
            grad += out

        out = self.mlp_self(x, timestep, x_initial=x_info)
        grad += out

        '''
        tmp = torch.tensor(1.0 - self.diffusion.alphas_cumprod, dtype=torch.float, device=x.device)
        tmp = tmp[timestep]
        grad = grad * tmp[:, None]
        '''
        #grad = grad * 0.1

        #print(grad.min(), grad.max())
        
        #grad = torch.clamp(grad, -0.1, 0.1)

        return grad



class MLPModelRigid(nn.Module):
    def __init__(self,
                 n_steps,
                 n_steps_annealed,
                 n_layers,
                 x_dim,
                 x_effect_dim,
                 h_dim,
                 out_dim,
                 emb_dim,
                 widen=2,
                 emb_type='learned',
                 annealed_landscape=False):
        super(MLPModelRigid, self).__init__()

        assert emb_type in ('learned', 'sinusoidal', 'none'), "emb_type must be 'learned' or 'sinusoidal'"

        self.n_layers = n_layers
        self.n_steps = n_steps
        self.x_dim = x_dim
        self.h_dim = h_dim
        self.emb_dim = emb_dim
        self.widen = widen
        self.emb_type = emb_type
        self.annealed_landscape = annealed_landscape

        if emb_type == 'learned':
            self.embedding = nn.Embedding(n_steps, emb_dim)
            if n_steps_annealed is not None:
                self.embedding_annealed = nn.Embedding(n_steps_annealed, emb_dim)
            else:
                self.embedding_annealed = None
        elif emb_type == 'sinusoidal':
            # embeddings are generated on-the-fly
            self.embedding = None
            self.embedding_annealed = None
        elif emb_type == 'none':
            self.embedding = None
            self.embedding_annealed = None
        else:
            raise ValueError("emb_type must be 'learned', 'sinusoidal', or 'none'")

        self.initial_linear = nn.Linear(x_dim, h_dim)
        self.layers_h = nn.ModuleList([nn.Linear(h_dim, h_dim * widen) for _ in range(n_layers)])
        self.layers_emb = nn.ModuleList([nn.Linear(emb_dim, h_dim * widen) for _ in range(n_layers)])
        self.layers_emb_ann = nn.ModuleList([nn.Linear(emb_dim, h_dim * widen) for _ in range(n_layers)])
        self.layers_int = nn.ModuleList([nn.Linear(h_dim * widen, h_dim * widen) for _ in range(n_layers)])
        self.layers_out = nn.ModuleList([nn.Linear(h_dim * widen, h_dim) for _ in range(n_layers)])
        self.final_linear = nn.Linear(h_dim, out_dim)

        self.particle_effect_encoder = nn.Sequential(
            nn.Linear(x_effect_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, h_dim)
        )

    def forward(self, x, t=None, t_annealed=None, x_initial=None):
        edge_index, x_info, idx_rigid = x_initial
        senders = edge_index[0]
        receivers = edge_index[1]
        x_sender = x_info[senders]
        x_receivers = x_info[receivers]
        x_sr = torch.cat((x_sender, x_receivers), dim=-1)
        particle_effect = self.particle_effect_encoder(x_sr)
        particle_effect = torch.mean(particle_effect, keepdim=True, dim=0)

        x = x[0:idx_rigid]
        x_info = x_info[0:idx_rigid]
        t = t[0:idx_rigid]
        particle_effect = particle_effect.repeat(x.shape[0], 1)
        x = torch.cat((x, x_info, particle_effect), dim=-1)

        # --- Embedding selection ---
        if t is not None:
            if self.emb_type == 'learned':
                emb = self.embedding(t)
                emb_ann = self.embedding_annealed(t_annealed) if (self.annealed_landscape and t_annealed is not None) else None
            elif self.emb_type == 'interpolated':
                emb = self.embedding(t)
                emb_ann = self.embedding_annealed(t_annealed) if (self.annealed_landscape and t_annealed is not None) else None
            elif self.emb_type == 'sinusoidal':
                emb = timestep_embedding(t, self.emb_dim)
                emb_ann = timestep_embedding(t_annealed, self.emb_dim) if (self.annealed_landscape and t_annealed is not None) else None
        else:
            emb, emb_ann = None, None

        # --- Network forward ---
        x = self.initial_linear(x)

        for i in range(self.n_layers):
            h = x
            h = F.layer_norm(x, normalized_shape=(self.h_dim,), eps=1e-5)
            h = F.relu(h)
            h = self.layers_h[i](h)

            if emb is not None:
                if self.annealed_landscape and emb_ann is not None:
                    h = h + self.layers_emb[i](emb) + self.layers_emb_ann[i](emb_ann)
                else:
                    h = h + self.layers_emb[i](emb)

            h = F.relu(h)
            h = self.layers_int[i](h)
            h = F.relu(h)
            h = self.layers_out[i](h)
            x = x + h  # residual

        x = self.final_linear(x)
        return x



class DPIEBMWrapper(nn.Module):
    
    def __init__(self, diffusion, portable_diff):
        super(DPIEBMWrapper, self).__init__()
        self.diffusion = diffusion
        self.portable_diff = portable_diff

    def loss(self, target, attr, state, Rr, Rs, Ra, n_particles, node_r_idx, node_s_idx, pstep,
                instance_idx, phases_dict, verbose=0):

        # NOTE: we only generate one timestep because there is only one batch. We use the same timestep for all samples
        timesteps = torch.randint(0, len(self.diffusion.betas) - 1, (1,), device=target.device)
        timesteps = torch.repeat_interleave(timesteps, target.shape[0])

        x_initial = (attr, state, Rr, Rs, Ra, n_particles, node_r_idx, node_s_idx, pstep, instance_idx, phases_dict)

        loss_mse, loss_energy = self.portable_diff.loss(
            target.float(), 
            timesteps, 
            None,
            x_initial=x_initial, 
            x_0_neg=None,
        )

        return loss_mse + loss_energy

