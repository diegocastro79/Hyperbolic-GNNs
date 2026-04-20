import torch
import torch.nn as nn
from abc import ABC

from dataset.dataset import MedicalKB
from layers.layers import AttentionBlock, LogitsLayer, InitialEmbedding, InverseCurvature
from typing import TypeAlias
from graphs.graph import Graph
from settings.settings import EncoderArgKeys, TriageLogits, ArgKeys, KBEmbeddingIndicesDict, NodeType
from manifolds.manifold import Manifold
from constants.constants import NumTriageLevels


NodeMapping: TypeAlias = dict[NodeType, int]  # Mapping of nodes to indices


class Encoder(ABC):
    @classmethod
    def compute_sex_age_initial_embeddings(cls):
        raise NotImplementedError

    @classmethod
    def compute_kb_initial_embeddings(cls):
        raise NotImplementedError

    @classmethod
    def forward(cls, graph: Graph, args: dict[ArgKeys, torch.Tensor]):
        raise NotImplementedError


class TriageProbEncoder(Encoder, nn.Module):
    def __init__(
            self,
            args: dict[EncoderArgKeys, any],
            manifold: Manifold,
            mapping: MedicalKB,
    ):
        super().__init__()
        self.manifold = manifold
        self.mapping = mapping
        dims = args[EncoderArgKeys.ListEmbeddingDimensions]
        act_funcs = args[EncoderArgKeys.ListActivationFunctions]
        self.kb_embedding_idxs: KBEmbeddingIndicesDict = args[EncoderArgKeys.KBEmbeddingIndices]
        self.init_kb_emb = InitialEmbedding(
            num_embs=args[EncoderArgKeys.NumberKBEmbeddings],
            emb_dim=dims[0]
        )
        self.init_age_group_emb = InitialEmbedding(
            num_embs=len(self.mapping.map_ag_to_idx),
            emb_dim=dims[0]
        )
        self.init_sex_embedding = InitialEmbedding(
            num_embs=2,
            emb_dim=dims[0]
        )
        num_blocks = len(act_funcs)
        if not (len(dims) == num_blocks + 1):
            raise ValueError(f"Incongruent number of feature dimensions\n"
                             f"for a number of blocks: {num_blocks}.\n"
                             f"Expected {num_blocks+1}, but got {len(dims)} instead.")
        self.inv_curvs = nn.ModuleList(
            [InverseCurvature() for _ in range(num_blocks+1)]
        )
        hgnn_blocks = nn.ModuleList(
            [
                AttentionBlock(
                    in_out_dims=(dims[i], dims[i+1]),
                    manifold=self.manifold,
                    act=act_funcs[i],
                    block_idx=i
                )
                for i in range(num_blocks)
            ]
        )
        self.att_blocks = nn.Sequential(*hgnn_blocks)
        self.last_layer = LogitsLayer(
            in_dim=dims[-1], out_dim=NumTriageLevels, manifold=self.manifold
        )

    def compute_sex_age_initial_embeddings(self):
        sex_embs = {
            s: torch.squeeze(self.init_sex_embedding(torch.tensor([[index]]).long()), dim=0)
            for s, index in self.mapping.map_sex_to_idx.items()
        }
        ag_embs = {
            ag: torch.squeeze(self.init_age_group_emb(torch.tensor([[index]])), dim=0)
            for ag, index in self.mapping.map_ag_to_idx.items()
        }
        return sex_embs, ag_embs

    def compute_kb_initial_embeddings(self):
        return {ag: torch.squeeze(self.init_kb_emb(t), dim=0) for ag, t in self.kb_embedding_idxs.items()}

    def forward(self, graph: Graph, args: dict[ArgKeys, torch.Tensor]) -> TriageLogits:
        # compute inverse curvatures:
        ks = [ic() for ic in self.inv_curvs]
        num_patients = graph.adj_mat_dict[NodeType.Patient][NodeType.Symptom].shape[0]
        kb_euc_emb = args[ArgKeys.InitialKBEmbeddings]  # has shape (num_kb_nodes, emb_dim)
        sex_emb = args[ArgKeys.InitialSexEmbedding]  # has shape (num_patients, emb_dim)
        ag_emb = args[ArgKeys.InitialAgeGroupEmbedding]  # has shape (1, emb_dim)
        kb_euc_emb += sex_emb + ag_emb if num_patients == 1 else sex_emb.sum(dim=0, keepdim=True) + ag_emb
        patient_euc_emb = sex_emb + ag_emb
        euc_emb = torch.cat((kb_euc_emb, patient_euc_emb), dim=0)
        hyp_emb = self.manifold.exp_map0(u=euc_emb, k=ks[0])
        att_blocks_input = (hyp_emb, graph, ks)
        hyp_emb, _, _ = self.att_blocks(att_blocks_input)  # hyp_emb has shape (num_kb_nodes+num_patients, emb_dim)
        # select hyperbolic embeddings of the patients
        hyp_emb = hyp_emb[graph.node_indices[NodeType.Patient], :]  # has shape (num_patients, emd_dim)
        return self.last_layer(hyp_emb, ks[-1])
