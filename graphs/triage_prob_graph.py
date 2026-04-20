import numpy as np
import torch
from itertools import chain
from settings.settings import NodeType
from graphs.graph import Graph, KBAdjacencyMatrixPerAgeGroup, PatientAdjacencyMatrix


# TODO: can we instead simply use NodeType enum?
NodeOrdering = NodeType

NodeConnectivity = {
    NodeType.RiskFactor: [NodeType.Disease, NodeType.Patient],
    NodeType.Disease: [NodeType.Symptom, NodeType.Patient],
    NodeType.Symptom: [NodeType.Patient],
    NodeType.Patient: [node for node in NodeType if node != NodeType.Patient],
}


class TriageProbGraph(Graph):
    def __init__(
            self,
            kb_adj_mat_dict_per_ag: KBAdjacencyMatrixPerAgeGroup,
            patient_adj_mat: PatientAdjacencyMatrix,
            age_group: str,
            device: torch.device,
    ):
        super().__init__()
        self.device = device
        self.patient_adj_mat = self._initialize_patient_adj_mat(patient_adj_mat)
        self.adj_mat_dict = self._initialize_adj_mat_dict(kb_adj_mat_dict_per_ag, age_group)
        self.number_of_nodes = self._initialize_number_of_nodes()
        # TODO why unique node indices are required?
        self.node_indices = self._get_node_indices()
        self.source_nodes_indices = self._get_source_node_indices()
        self.adj_mask_dict = self._initialize_adj_mask_dict()

    def _initialize_adj_mat_dict(self, kb_adj_mat_dict_per_ag: KBAdjacencyMatrixPerAgeGroup, age_group: str):
        adj_mat_dict = {
            s_node: {
                t_node: t.to(self.device) for t_node, t in d.items()
            } for s_node, d in kb_adj_mat_dict_per_ag[age_group].items()
        }
        adj_mat_dict[NodeType.Patient] = self.patient_adj_mat
        adj_mat_dict[NodeType.Symptom] = {NodeType.Patient: self.patient_adj_mat[NodeType.Symptom].t()}
        for node_type in [NodeType.Disease, NodeType.RiskFactor]:
            adj_mat_dict[node_type][NodeType.Patient] = self.patient_adj_mat[node_type].t()
        return adj_mat_dict

    def _initialize_patient_adj_mat(self, patient_adj_mat: PatientAdjacencyMatrix):
        return {n_type: t.to(self.device) for n_type, t in patient_adj_mat.items()}

    def _initialize_number_of_nodes(self):
        return {
            NodeType.Patient: self.patient_adj_mat[NodeType.Disease].shape[0],
            NodeType.Disease: self.patient_adj_mat[NodeType.Disease].shape[1],
            NodeType.Symptom: self.patient_adj_mat[NodeType.Symptom].shape[1],
            NodeType.RiskFactor: self.patient_adj_mat[NodeType.RiskFactor].shape[1],
        }

    def _initialize_adj_mask_dict(self):
        return {
            n_type: {
                source_type: (
                    adj_mat.masked_fill(adj_mat.logical_not(), float("-inf"))
                ).to(self.device) for source_type, adj_mat in d.items()
            }
            for n_type, d in self.adj_mat_dict.items()
        }

    def _get_node_indices(self):
        d = dict()
        start = 0
        for node in NodeOrdering:
            d[node] = list(range(start, self.number_of_nodes[node] + start))
            start += self.number_of_nodes[node]
        return d

    def _get_node_slicing(self, node: NodeType, idx: int) -> list[int]:
        start = int(np.sum([self.number_of_nodes[n_type] for n_type in NodeOrdering[:idx]]))
        return list(range(start, self.number_of_nodes[node] + start))

    def _gather_source_node_idxs(self, node: NodeType) -> list[int]:
        return list(
            chain.from_iterable([self.node_indices[n_type] for n_type in NodeConnectivity[node]])
        )

    def _get_source_node_indices(self):
        return {
            n_type: self._gather_source_node_idxs(n_type) for n_type in NodeOrdering
        }


