import torch
import torch.nn as nn
import numpy as np
from torch.nn.functional import scaled_dot_product_attention
from manifolds.manifold import Manifold
from settings.settings import (
    HyperbolicPoint, NodeType, ActivationFunction, TriageLogits,
    GraphAttrNames, EuclideanEmbedding, InvCurvature
)
from constants.constants import TriageProbGraphModuleStr
from utils.utils import import_from_module_by_str
from graphs.graph import Graph


NodeOrdering = import_from_module_by_str(name=TriageProbGraphModuleStr + GraphAttrNames.NodeOrdering.value)
NodeConnectivity = import_from_module_by_str(name=TriageProbGraphModuleStr + GraphAttrNames.NodeConnectivity.value)


class InverseCurvature(nn.Module):
    def __init__(self):
        super().__init__()
        self.k = nn.Parameter(torch.tensor([1.0], dtype=torch.float), requires_grad=True)
        self.act = nn.Sigmoid()

    def forward(self):
        return 1e-6 + 10 * self.act(self.k)


class InitialEmbedding(nn.Module):
    def __init__(self, num_embs: int, emb_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=num_embs, embedding_dim=emb_dim)

    def forward(self, x: torch.Tensor) -> EuclideanEmbedding:
        return self.embedding(x)


class HypLinear(nn.Module):
    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            manifold: Manifold,
            use_bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.ln = nn.LayerNorm(out_dim)
        self.use_bias = use_bias
        if use_bias:
            self.bias = nn.Parameter(torch.zeros(1, out_dim, dtype=torch.float), requires_grad=True)
        self.manifold = manifold

    def forward(self, x: HyperbolicPoint, k: InvCurvature) -> HyperbolicPoint:
        v = self.ln(self.linear(self.manifold.log_map0(x, k)))
        y = self.manifold.exp_map0(v, k)
        if self.use_bias:
            reps = int(np.prod(y.shape[:-1]))
            bias_rep = (torch.cat(tuple(self.ln(self.bias) for _ in range(reps)), dim=0)).view(y.shape[:-1]+(-1,))
            p_transport_bias = self.manifold.parallel_transport0(y, bias_rep, k)
            return self.manifold.exp_map(y, p_transport_bias, k)
        return y


class LogitsLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, manifold: Manifold):
        super().__init__()
        self.manifold = manifold
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: HyperbolicPoint, k: InvCurvature) -> TriageLogits:
        return self.linear(self.manifold.log_map0(x, k))


class HypActivation(nn.Module):
    def __init__(
            self,
            act: ActivationFunction,
            manifold: Manifold,
    ):
        super().__init__()
        self.act = act
        self.manifold = manifold

    def forward(self, x: HyperbolicPoint, kin: InvCurvature, kout: InvCurvature) -> HyperbolicPoint:
        act_log_0_x = self.act(self.manifold.log_map0(x, kin))
        return self.manifold.exp_map(x=x, u=act_log_0_x, k=kout)


class AttentionUpdate(nn.Module):
    def __init__(
            self,
            in_dim: int,
            manifold: Manifold,
            target_node: NodeType,
    ):
        super().__init__()
        self.manifold = manifold
        self.target_node = target_node
        self.source_nodes = NodeConnectivity[target_node]
        self.ln = nn.LayerNorm(in_dim)
        self.key_values = nn.Linear(in_dim, 2*in_dim)
        self.query = nn.Linear(in_dim, in_dim)

    def _compute_dot_product_att_agg(
            self,
            log_0_target: EuclideanEmbedding,
            x: HyperbolicPoint,
            graph: Graph,
            k: InvCurvature,
    ):
        adj_mat = graph.adj_mat_dict[self.target_node]
        adj_mask = graph.adj_mask_dict[self.target_node]
        n_idxs = graph.node_indices
        d = log_0_target.shape[-1]
        x_source = torch.cat(tuple(x[n_idxs[s_node]] for s_node in self.source_nodes), dim=0)
        log_0_source = self.ln(self.manifold.log_map0(y=x_source, k=k))
        key, v = self.key_values(log_0_source).split(d, dim=-1)  # have shape (n_source_nodes, d)
        q = self.query(log_0_target)
        att_mask = torch.cat(
            tuple(adj_mask[s_node] for s_node in self.source_nodes),
            dim=1  # concatenate along source nodes
        )  # has shape (n_target_nodes, n_source_nodes)
        return scaled_dot_product_attention(query=q, key=key, value=v, attn_mask=att_mask)

    def forward(
            self,
            x: HyperbolicPoint,
            graph: Graph,
            k: InvCurvature,
    ) -> HyperbolicPoint:
        target_node_idxs = graph.node_indices[self.target_node]
        target_hyp_embs = x[target_node_idxs, :]  # has shape (num_target_nodes, d)
        log_0_target = self.ln(self.manifold.log_map0(y=target_hyp_embs, k=k))
        agg = self._compute_dot_product_att_agg(log_0_target, x, graph, k)  # has shape (n_target_nodes, d)
        return self.manifold.exp_map(
            x=target_hyp_embs,
            u=agg,
            k=k
        )


class AttentionBlock(nn.Module):
    def __init__(
            self,
            in_out_dims: tuple[int, int],
            manifold: Manifold,
            act: ActivationFunction,
            block_idx: int,
    ):
        super().__init__()
        in_dim, out_dim = in_out_dims
        self.block_idx = block_idx
        self.hyp_linear = HypLinear(in_dim=in_dim, out_dim=out_dim, manifold=manifold, use_bias=True)
        self.att_update = nn.ModuleDict(
            {
                target_node.value: AttentionUpdate(
                    in_dim=out_dim,
                    manifold=manifold,
                    target_node=target_node
                ) for target_node in NodeOrdering
            }
        )
        self.hyp_act = HypActivation(act=act, manifold=manifold)

    def forward(
            self,
            input: tuple[HyperbolicPoint, Graph, list[InverseCurvature]],
    ) -> tuple[HyperbolicPoint, Graph, list[InvCurvature]]:
        x, graph, ks = input
        kin = ks[self.block_idx]
        kout = ks[self.block_idx + 1]
        out = self.hyp_linear(x, kin)
        update_hyp_embs = torch.cat(
            tuple(self.att_update[n_type.value](out, graph, kin) for n_type in NodeOrdering)
            , dim=0
        )
        return self.hyp_act(update_hyp_embs, kin, kout), graph, ks

