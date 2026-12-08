"""Model building blocks for DPI and bouncing-ball training."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing
from torch_scatter import scatter


def timestep_embedding(timesteps, dim, max_period=1000):
    """
    Create sinusoidal timestep embeddings.
    timesteps: (batch,) tensor of timesteps
    dim: embedding dimension
    """
    half = dim // 2
    # compute frequencies
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(timesteps.device)
    # outer product: batch x half
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    # concat sin and cos
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:  # if dim is odd, pad one column
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class MLPModel(nn.Module):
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
        super(MLPModel, self).__init__()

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
            self.embedding = TimestepEmbedder(hidden_size=emb_dim)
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

    def forward(self, x, t=None, t_annealed=None, x_initial=None):

        if x_initial is not None:
            x = torch.cat((x, x_initial), dim=-1)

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


class EBMDiffModel(nn.Module):
    def __init__(self,
                 net):
        super(EBMDiffModel, self).__init__()
        self.net = net

    def neg_logp_unnorm(self, x, t, x_initial=None):
        energy_score = self.net(x, t, x_initial=x_initial)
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




# CPM (plain edge EBM)

class GraphPygEdgeEMBs(nn.Module):
    '''
    Similar to InteractingGNNs but with Pyg data
    '''
    def __init__(self,
                 net,
                 net_inter,
                 num_balls):
        super(GraphPygEdgeEMBs, self).__init__()
        self.net = net
        self.net_inter = net_inter
        self.num_balls = num_balls

    def neg_logp_unnorm(self, x, t, x_initial, **kwargs):
        batch = x_initial#.clone() # clone otherwise it will modify the original data
        num_nodes = batch.x.shape[0]
        if t.shape[0] != x.shape[0]:
            # We got batched data. We need to repeat t for each node
            t = t[batch.batch]

        initial_shape = x.shape
        x = x.reshape((num_nodes, -1))  # Reshape x to match node features
        if t.shape[0] != x.shape[0]:
            # We got batched data. We need to repeat t for each node
            t = t[batch.batch]
        energy = torch.zeros((x.shape[0],), device=x.device)

        # self energy
        energy += self.net.neg_logp_unnorm(x, t, x_initial=batch.x, **kwargs)

        # edges energy
        edge_index = batch.edge_index
        source = edge_index[0]
        target = edge_index[1]
        edge_attr = x[source] # differentiable variable (source position)
        edge_attr_init = torch.cat((x[target], batch.x[source], batch.x[target]), dim=-1)
        if batch.edge_attr is not None:
            edge_attr_init = torch.cat((edge_attr_init, batch.edge_attr), dim=-1)
        edge_grad = self.net_inter.neg_logp_unnorm(edge_attr, t[source], x_initial=edge_attr_init, **kwargs)
        out = scatter(edge_grad, source, dim=0, reduce="sum", dim_size=num_nodes)
        energy += out

        return energy

    def forward(self, x, t, x_initial, **kwargs):
        batch = x_initial#.clone() # clone otherwise it will modify the original data
        num_nodes = batch.x.shape[0]
        if t.shape[0] != x.shape[0]:
            # We got batched data. We need to repeat t for each node
            t = t[batch.batch]

        initial_shape = x.shape
        x = x.reshape((num_nodes, -1))  # Reshape x to match node features
        if t.shape[0] != x.shape[0]:
            # We got batched data. We need to repeat t for each node
            t = t[batch.batch]
        grad = torch.zeros_like(x)

        # self energy
        grad += self.net(x, t, x_initial=batch.x, **kwargs)

        # edges energy
        edge_index = batch.edge_index
        source = edge_index[0]
        target = edge_index[1]
        edge_attr = x[source] # differentiable variable (source position)
        edge_attr_init = torch.cat((x[target], batch.x[source], batch.x[target]), dim=-1)
        if batch.edge_attr is not None:
            edge_attr_init = torch.cat((edge_attr_init, batch.edge_attr), dim=-1)
        edge_grad = self.net_inter(edge_attr, t[source], x_initial=edge_attr_init, **kwargs)
        out = scatter(edge_grad, source, dim=0, reduce="sum", dim_size=num_nodes)
        grad += out

        return grad.reshape(initial_shape)


# CPM-high-order (self + pairwise + 3-body neighbor interactions)

class GraphPygEdgeEMBsHighOrder(nn.Module):
    '''
    Compositional EBM with:
      - per-node self term
      - pairwise edge term
      - high-order term over unordered pairs of neighbors (i, j, k) when deg(i) > 1
    '''
    def __init__(self, net, net_inter, num_balls, net_high):
        super(GraphPygEdgeEMBsHighOrder, self).__init__()
        self.net = net
        self.net_inter = net_inter
        self.net_high = net_high
        self.num_balls = num_balls

    @staticmethod
    def neighbor_triplets(edge_index, num_nodes):
        """
        For each node i with at least 2 distinct neighbors, emit (i, j, k) for every
        unordered neighbor pair {j, k} (self-loops excluded).
        Returns (center, n1, n2) LongTensors, or None if no such triplets exist.
        """
        src, dst = edge_index[0], edge_index[1]
        mask = src != dst
        src, dst = src[mask], dst[mask]
        if src.numel() == 0:
            return None

        order = torch.argsort(src * num_nodes + dst)
        src, dst = src[order], dst[order]

        deg = scatter(
            torch.ones(src.size(0), device=src.device, dtype=torch.long),
            src, dim=0, dim_size=num_nodes, reduce="sum",
        )
        ptr = torch.zeros(num_nodes + 1, device=src.device, dtype=torch.long)
        ptr[1:] = torch.cumsum(deg, 0)

        nodes = torch.where(deg >= 2)[0]
        if nodes.numel() == 0:
            return None

        centers, n1s, n2s = [], [], []
        for i in nodes.tolist():
            start = int(ptr[i])
            end = int(ptr[i + 1])
            neigh = torch.sort(dst[start:end]).values
            d = end - start
            # triu_indices is not implemented on MPS; build on CPU then move.
            idx_a, idx_b = torch.triu_indices(d, d, offset=1)
            idx_a = idx_a.to(device=src.device)
            idx_b = idx_b.to(device=src.device)
            centers.extend([i] * idx_a.numel())
            n1s.extend(neigh[idx_a].tolist())
            n2s.extend(neigh[idx_b].tolist())

        if not centers:
            return None
        device = src.device
        return (
            torch.tensor(centers, device=device, dtype=torch.long),
            torch.tensor(n1s, device=device, dtype=torch.long),
            torch.tensor(n2s, device=device, dtype=torch.long),
        )

    def energy_terms(self, x, t, x_initial, **kwargs):
        """
        Decompose the compositional energy into (self, pairwise, high_order).

        Returns a dict of per-node energy tensors:
          - ``self``: unary term
          - ``pairwise``: edge interaction term
          - ``high_order``: 3-body neighbor-pair term
          - ``total``: sum of the three
        """
        batch = x_initial
        num_nodes = batch.x.shape[0]
        if t.shape[0] != x.shape[0]:
            t = t[batch.batch]

        x = x.reshape((num_nodes, -1))
        if t.shape[0] != x.shape[0]:
            t = t[batch.batch]

        e_self = self.net.neg_logp_unnorm(x, t, x_initial=batch.x, **kwargs)

        edge_index = batch.edge_index
        source = edge_index[0]
        target = edge_index[1]
        edge_attr = x[source]
        edge_attr_init = torch.cat((x[target], batch.x[source], batch.x[target]), dim=-1)
        if batch.edge_attr is not None:
            edge_attr_init = torch.cat((edge_attr_init, batch.edge_attr), dim=-1)
        edge_energy = self.net_inter.neg_logp_unnorm(
            edge_attr, t[source], x_initial=edge_attr_init, **kwargs
        )
        e_pair = scatter(edge_energy, source, dim=0, reduce="sum", dim_size=num_nodes)

        e_high = torch.zeros((num_nodes,), device=x.device)
        triplets = self.neighbor_triplets(edge_index, num_nodes)
        if triplets is not None:
            center, n1, n2 = triplets
            high_attr = x[center]
            high_attr_init = torch.cat(
                (x[n1], x[n2], batch.x[center], batch.x[n1], batch.x[n2]),
                dim=-1,
            )
            high_energy = self.net_high.neg_logp_unnorm(
                high_attr, t[center], x_initial=high_attr_init, **kwargs
            )
            e_high = scatter(high_energy, center, dim=0, reduce="sum", dim_size=num_nodes)

        return {
            "self": e_self,
            "pairwise": e_pair,
            "high_order": e_high,
            "total": e_self + e_pair + e_high,
        }

    def neg_logp_unnorm(self, x, t, x_initial, **kwargs):
        return self.energy_terms(x, t, x_initial, **kwargs)["total"]

    def forward(self, x, t, x_initial, **kwargs):
        batch = x_initial
        num_nodes = batch.x.shape[0]
        if t.shape[0] != x.shape[0]:
            t = t[batch.batch]

        initial_shape = x.shape
        x = x.reshape((num_nodes, -1))
        if t.shape[0] != x.shape[0]:
            t = t[batch.batch]
        grad = torch.zeros_like(x)

        # self energy
        grad += self.net(x, t, x_initial=batch.x, **kwargs)

        # pairwise edges
        edge_index = batch.edge_index
        source = edge_index[0]
        target = edge_index[1]
        edge_attr = x[source]
        edge_attr_init = torch.cat((x[target], batch.x[source], batch.x[target]), dim=-1)
        if batch.edge_attr is not None:
            edge_attr_init = torch.cat((edge_attr_init, batch.edge_attr), dim=-1)
        edge_grad = self.net_inter(edge_attr, t[source], x_initial=edge_attr_init, **kwargs)
        out = scatter(edge_grad, source, dim=0, reduce="sum", dim_size=num_nodes)
        grad += out

        # high-order: center i with neighbor pair (j, k)
        triplets = self.neighbor_triplets(edge_index, num_nodes)
        if triplets is not None:
            center, n1, n2 = triplets
            high_attr = x[center]
            high_attr_init = torch.cat(
                (x[n1], x[n2], batch.x[center], batch.x[n1], batch.x[n2]),
                dim=-1,
            )
            high_grad = self.net_high(high_attr, t[center], x_initial=high_attr_init, **kwargs)
            out_h = scatter(high_grad, center, dim=0, reduce="sum", dim_size=num_nodes)
            grad += out_h

        return grad.reshape(initial_shape)


# CPM-pressure

class GraphPygEdgeEMBsPressure(nn.Module):
    '''
    Estimates a per-particle density with a small DeepSet over neighbors,
    then runs a pressure edge MLP that also takes (density_i, density_j).
    '''
    def __init__(self,
                 net,
                 net_inter,
                 num_balls,
                 net_pressure,
                 density_hidden: int = 64,
                 pos_dim: int = 2):
        super(GraphPygEdgeEMBsPressure, self).__init__()
        self.net = net
        self.net_inter = net_inter
        self.num_balls = num_balls
        self.net_pressure = net_pressure

        # DeepSet over neighbors: φ(rel_pos) → sum → ρ → density scalar
        self.density_phi = nn.Sequential(
            nn.Linear(pos_dim, density_hidden),
            nn.ReLU(),
            nn.Linear(density_hidden, density_hidden),
            nn.ReLU(),
        )
        self.density_rho = nn.Sequential(
            nn.Linear(density_hidden, density_hidden),
            nn.ReLU(),
            nn.Linear(density_hidden, 1),
        )

    def estimate_density(self, batch):
        """DeepSet density for each node from neighbor relative positions."""
        num_nodes = batch.x.shape[0]
        pos = batch.x[:, :2]
        edge_index = batch.edge_index
        source = edge_index[0]
        target = edge_index[1]

        rel = pos[target] - pos[source]
        h = self.density_phi(rel)
        agg = scatter(h, source, dim=0, reduce="sum", dim_size=num_nodes)

        # Self contribution (SPH kernels include W(0))
        h_self = self.density_phi(torch.zeros(num_nodes, pos.shape[-1], device=pos.device, dtype=pos.dtype))
        density = self.density_rho(agg + h_self)
        return density  # [num_nodes, 1]

    def neg_logp_unnorm(self, x, t, x_initial, **kwargs):
        batch = x_initial#.clone() # clone otherwise it will modify the original data
        num_nodes = batch.x.shape[0]
        if t.shape[0] != x.shape[0]:
            # We got batched data. We need to repeat t for each node
            t = t[batch.batch]

        initial_shape = x.shape
        x = x.reshape((num_nodes, -1))  # Reshape x to match node features
        if t.shape[0] != x.shape[0]:
            # We got batched data. We need to repeat t for each node
            t = t[batch.batch]
        energy = torch.zeros((x.shape[0],), device=x.device)

        # self energy
        energy += self.net.neg_logp_unnorm(x, t, x_initial=batch.x, **kwargs)

        density = self.estimate_density(batch)

        # edges energy (pairwise, unchanged)
        edge_index = batch.edge_index
        source = edge_index[0]
        target = edge_index[1]
        edge_attr = x[source] # differentiable variable (source position)
        edge_attr_init = torch.cat((x[target], batch.x[source], batch.x[target]), dim=-1)
        if batch.edge_attr is not None:
            edge_attr_init = torch.cat((edge_attr_init, batch.edge_attr), dim=-1)
        edge_grad = self.net_inter.neg_logp_unnorm(edge_attr, t[source], x_initial=edge_attr_init, **kwargs)
        out = scatter(edge_grad, source, dim=0, reduce="sum", dim_size=num_nodes)
        energy += out

        # pressure edges energy (same as above, plus density_i / density_j)
        edge_attr_init_p = torch.cat(
            (x[target], batch.x[source], batch.x[target], density[source], density[target]),
            dim=-1,
        )
        if batch.edge_attr is not None:
            edge_attr_init_p = torch.cat((edge_attr_init_p, batch.edge_attr), dim=-1)
        edge_grad_p = self.net_pressure.neg_logp_unnorm(
            edge_attr, t[source], x_initial=edge_attr_init_p, **kwargs
        )
        out_p = scatter(edge_grad_p, source, dim=0, reduce="sum", dim_size=num_nodes)
        energy += out_p

        return energy

    def forward(self, x, t, x_initial, **kwargs):
        batch = x_initial#.clone() # clone otherwise it will modify the original data
        num_nodes = batch.x.shape[0]
        if t.shape[0] != x.shape[0]:
            # We got batched data. We need to repeat t for each node
            t = t[batch.batch]

        initial_shape = x.shape
        x = x.reshape((num_nodes, -1))  # Reshape x to match node features
        if t.shape[0] != x.shape[0]:
            # We got batched data. We need to repeat t for each node
            t = t[batch.batch]
        grad = torch.zeros_like(x)

        # self energy
        grad += self.net(x, t, x_initial=batch.x, **kwargs)

        density = self.estimate_density(batch)

        # edges energy (pairwise, unchanged)
        edge_index = batch.edge_index
        source = edge_index[0]
        target = edge_index[1]
        edge_attr = x[source] # differentiable variable (source position)
        edge_attr_init = torch.cat((x[target], batch.x[source], batch.x[target]), dim=-1)
        if batch.edge_attr is not None:
            edge_attr_init = torch.cat((edge_attr_init, batch.edge_attr), dim=-1)
        edge_grad = self.net_inter(edge_attr, t[source], x_initial=edge_attr_init, **kwargs)
        out = scatter(edge_grad, source, dim=0, reduce="sum", dim_size=num_nodes)
        grad += out

        # pressure edges (same computation, density added to MLP input)
        edge_attr_init_p = torch.cat(
            (x[target], batch.x[source], batch.x[target], density[source], density[target]),
            dim=-1,
        )
        if batch.edge_attr is not None:
            edge_attr_init_p = torch.cat((edge_attr_init_p, batch.edge_attr), dim=-1)
        edge_grad_p = self.net_pressure(edge_attr, t[source], x_initial=edge_attr_init_p, **kwargs)
        out_p = scatter(edge_grad_p, source, dim=0, reduce="sum", dim_size=num_nodes)
        grad += out_p

        return grad.reshape(initial_shape)



# CPM-magnetic

class GraphPygEdgeEMBsMagnetic(nn.Module):
    '''
    Like GraphPygEdgeEMBs, but for magnetic bouncing balls.

    Node state:  [x, y, vx, vy, θ, ω]          (state_dim=6)
    Denoised y:  [Δvx, Δvy, Δθ, Δω]            (out_dim=4)

    Self / edge MLPs must be sized accordingly, e.g.:
        mlp_self  x_dim = state_dim + out_dim = 10,  out_dim = 4
        mlp_inter x_dim = 2*state_dim + 2*out_dim = 20, out_dim = 8
    '''
    def __init__(self,
                 net,
                 net_inter,
                 num_balls,
                 state_dim: int = 6,
                 out_dim: int = 4):
        super(GraphPygEdgeEMBsMagnetic, self).__init__()
        self.net = net
        self.net_inter = net_inter
        self.num_balls = num_balls
        self.state_dim = state_dim
        self.out_dim = out_dim

    def neg_logp_unnorm(self, x, t, x_initial, **kwargs):
        batch = x_initial
        num_nodes = batch.x.shape[0]
        if t.shape[0] != x.shape[0]:
            t = t[batch.batch]

        x = x.reshape((num_nodes, -1))
        if t.shape[0] != x.shape[0]:
            t = t[batch.batch]
        energy = torch.zeros((x.shape[0],), device=x.device)

        # self energy (uses full [x,y,vx,vy,θ,ω] as conditioning)
        energy += self.net.neg_logp_unnorm(x, t, x_initial=batch.x, **kwargs)

        # pairwise edge energy
        edge_index = batch.edge_index
        source = edge_index[0]
        target = edge_index[1]
        edge_attr = x[source]
        edge_attr_init = torch.cat((x[target], batch.x[source], batch.x[target]), dim=-1)
        if batch.edge_attr is not None:
            edge_attr_init = torch.cat((edge_attr_init, batch.edge_attr), dim=-1)
        edge_grad = self.net_inter.neg_logp_unnorm(
            edge_attr, t[source], x_initial=edge_attr_init, **kwargs
        )
        out = scatter(edge_grad, source, dim=0, reduce="sum", dim_size=num_nodes)
        energy += out

        return energy

    def forward(self, x, t, x_initial, **kwargs):
        batch = x_initial
        num_nodes = batch.x.shape[0]
        if t.shape[0] != x.shape[0]:
            t = t[batch.batch]

        initial_shape = x.shape
        x = x.reshape((num_nodes, -1))
        if t.shape[0] != x.shape[0]:
            t = t[batch.batch]
        grad = torch.zeros_like(x)

        # self score (grad w.r.t. [Δvx, Δvy, Δθ, Δω])
        grad += self.net(x, t, x_initial=batch.x, **kwargs)

        # pairwise edge score
        edge_index = batch.edge_index
        source = edge_index[0]
        target = edge_index[1]
        edge_attr = x[source]
        edge_attr_init = torch.cat((x[target], batch.x[source], batch.x[target]), dim=-1)
        if batch.edge_attr is not None:
            edge_attr_init = torch.cat((edge_attr_init, batch.edge_attr), dim=-1)
        edge_grad = self.net_inter(edge_attr, t[source], x_initial=edge_attr_init, **kwargs)
        out = scatter(edge_grad, source, dim=0, reduce="sum", dim_size=num_nodes)
        grad += out

        return grad.reshape(initial_shape)


class EBMDiffGNNWrapper(nn.Module):
    def __init__(self,
                 net):
        super(EBMDiffGNNWrapper, self).__init__()
        self.net = net

    def neg_logp_unnorm(self, x, t, x_initial):
        batch = x_initial.clone() # clone otherwise it will modify the original data
        num_nodes = batch.x.shape[0]
        # Graph-level x: (num_graphs, num_nodes_per_graph * feat)
        # Node-level x:  (num_nodes, feat)  — used in training
        has_batched_dim = num_nodes != x.shape[0]

        x = x.reshape((num_nodes, -1))  # Reshape x to match node features
        if t.shape[0] != num_nodes:
            t = t[batch.batch]

        batch.x = torch.cat((batch.x, x), dim=-1)  # Concatenate x to the initial features
        energy_score = self.net(batch, t=t)
        # Always use per-node energy ||f_i|| so train/eval scores match.
        # (Previously we did ||sum_i f_i|| for graph-level x, which changed the score.)
        res = torch.norm(energy_score, dim=-1)
        if has_batched_dim:
            res = scatter(res, batch.batch, dim=0, reduce="sum", dim_size=batch.num_graphs)
        return res

    def forward(self, x, t, x_initial):
        torch.set_grad_enabled(True)

        if self.training:
            create_graph = True
        else:
            create_graph = False

        x.requires_grad_(requires_grad=True)
        out = self.neg_logp_unnorm(x, t, x_initial=x_initial)
        epsilon = torch.autograd.grad(outputs=out.sum(), inputs=x, create_graph=create_graph)
        return epsilon[0]
    



# NPE

def build_mlp(input_dim, hidden_dims, output_dim,
              activation='relu', dropout=0.0,
              emb_dim=32, n_steps=100, n_steps_annealed=100,
              emb_type='learned', annealed_landscape=False,
              widen=2) -> nn.Module:

    # Derive h_dim from hidden_dims: if multiple, pick the last one
    if len(hidden_dims) == 0:
        raise ValueError("hidden_dims must have at least one element.")
    h_dim = hidden_dims[-1]
    n_layers = len(hidden_dims)

    return MLPModel(
        n_steps=n_steps,
        n_steps_annealed=n_steps_annealed,
        n_layers=n_layers,
        x_dim=input_dim,
        h_dim=h_dim,
        out_dim=output_dim,
        emb_dim=emb_dim,
        widen=widen,
        emb_type=emb_type,
        annealed_landscape=annealed_landscape,
    )


class InteractingNetworkLayer(MessagePassing):
    """PyTorch Geometric implementation of Interacting Networks layer."""
    
    def __init__(self, input_dim, message_mlp_dims, 
                 update_mlp_dims, output_dim, aggr='sum'):
        super().__init__(aggr=aggr)  # Sum aggregation
        
        # MLP that processes messages (concatenated source + target features)
        self.message_mlp = build_mlp(input_dim * 2, message_mlp_dims, message_mlp_dims[-1])
        
        # MLP that processes updated node features (aggregated + original)
        self.update_mlp = build_mlp(input_dim + message_mlp_dims[-1], update_mlp_dims, output_dim)
        
        self.reset_parameters()

    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch = None, t_emb=None):
        """
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge connectivity [2, num_edges]
            batch: Batch vector [num_nodes] (for batched graphs)
        """
        # Propagate messages
        out = self.propagate(edge_index, x=x)

        # Concatenate original features with aggregated messages
        updated_features = torch.cat([x, out], dim=1)

        if t_emb is not None:
            updated_features = updated_features + t_emb

        # Apply update MLP
        return self.update_mlp(updated_features)
    
    def message(self, x_i: torch.Tensor, x_j: torch.Tensor):
        """
        Create messages. x_i are target features, x_j are source features.
        """
        # Concatenate source and target features
        edge_features = torch.cat([x_j, x_i], dim=1)  # [num_edges, 2 * input_dim]
        
        # Apply message MLP
        return self.message_mlp(edge_features)


class InteractingNetworkGNN(nn.Module):
    """PyTorch Geometric version of Interacting Networks GNN."""
    
    def __init__(self, input_dim, message_mlp_dims, 
                 update_mlp_dims, output_dim, num_steps=None, aggr='sum'):
        """
        Args:
            input_dim: Dimension of each node's input features
            message_mlp_dims: Hidden dimensions for the message MLP
            update_mlp_dims: Hidden dimensions for the update MLP
            output_dim: Final output dimension for each node
        """
        super().__init__()
        
        # Single message passing layer
        self.gnn_layer = InteractingNetworkLayer(
            input_dim, message_mlp_dims, update_mlp_dims, output_dim, aggr=aggr
        )
        
        self.loss_fn = nn.MSELoss()

        # set timesteps if num_steps is provided
        if num_steps is not None:
            self.timestep_embedding = nn.Embedding(num_steps, input_dim + update_mlp_dims[0])    

    
    def forward(self, data: Data, t=None) -> torch.Tensor:
        """
        Forward pass on a single graph or batched graphs.
        Uses precomputed edges from the Data object.
        
        Args:
            data: PyTorch Geometric Data object with x (node features) and edge_index
        
        Returns:
            Node predictions [num_nodes, output_dim]
        """
        x = data.x
        edge_index = data.edge_index
        batch = getattr(data, 'batch', None)

        if t is not None:
            timestep_emb = self.timestep_embedding(t)
        else:
            timestep_emb = None

        # Apply single GNN layer using precomputed edges
        if edge_index.size(1) == 0:
            # No edges - create zero messages
            zero_messages = torch.zeros(x.size(0), self.gnn_layer.message_mlp.final_linear.out_features, 
                                      device=x.device, dtype=x.dtype)
            updated_features = torch.cat([x, zero_messages], dim=1)
            if t is not None:
                updated_features = updated_features + timestep_emb
            x = self.gnn_layer.update_mlp(updated_features)
        else:
            x = self.gnn_layer(x, edge_index, batch, t_emb=timestep_emb)
        
        return x
    
    def loss(self, x_0, t, t_annealed, x_initial, x_0_neg=None, mask=None, negative_mask=None, **kwargs):
        '''
        batch_size = x_0.shape[0]
        target = x_0.reshape(batch_size, self.num_nodes, -1)  # Reshape to (batch_size, num_nodes, features)
        x_initial = x_initial.reshape(batch_size, self.num_nodes, -1)  # Reshape to (batch_size, num_nodes, features)
        pred = self.forward(x_initial)
        target = target.reshape(batch_size, -1)  # Flatten to (batch_size, features * num_nodes)
        pred = pred.reshape(batch_size, -1)  # Flatten to (batch_size, features * num_nodes)
        loss = F.mse_loss(pred, target)
        return loss.mean(), torch.tensor(0.0, device=loss.device)  # Return loss and a dummy value for the second return value
        '''
        batch_size = x_0.shape[0]
        target = x_0
        batch = x_initial
        pred = self.forward(batch)
        target = target.reshape(batch_size, -1)  # Flatten to (batch_size, features * num_nodes)
        pred = pred.reshape(batch_size, -1)  # Flatten to (batch_size, features * num_nodes)
        loss = F.mse_loss(pred, target)
        return loss.mean(), torch.tensor(0.0, device=loss.device)  # Return loss and a dummy value for the second return value

