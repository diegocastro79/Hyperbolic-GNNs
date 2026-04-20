from __future__ import annotations

import torch
from settings.settings import NodeType, InputDict
from typing import TypeAlias

NumberOfNodesDict: TypeAlias = dict[NodeType, int]  # number of nodes per node type

AdjacencyMatrixDict: TypeAlias = dict[NodeType, dict[NodeType, torch.Tensor]]
# Dictionary containing the adjacency matrices
# with structure: {"source_node_type": {"target_node_type": torch.tensor(idx_source_nodes, idx_target_nodes)}}

KBAdjacencyMatrixPerAgeGroup: TypeAlias = dict[any, AdjacencyMatrixDict]
PatientAdjacencyMatrix: TypeAlias = dict[NodeType, torch.Tensor]
PatientAdjacencyMatrixPerAgeGroup: TypeAlias = dict[str, PatientAdjacencyMatrix]


class Graph:
    """
    Abstract class for graphs
    """
    def __init__(self):
        # Influencing node types, for each node type
        self.node_indices: dict[NodeType, torch.Tensor] | None = None
        # Consecutive indices (according to node ordering)
        # for each node type
        self.source_nodes_indices: dict[NodeType, torch.Tensor] | None = None
        # Consecutive indices of influential nodes per each target node
        self.adj_mat_dict: AdjacencyMatrixDict | None = None
        # Adjacency matrix per node type
        self.adj_mask_dict: AdjacencyMatrixDict | None = None
        # Boolean adjacency matrix per node type (adj_mat != 0)


TrainTestList: TypeAlias = list[tuple[InputDict, Graph]]
ListOfBatches: TypeAlias = list[TrainTestList]
GradientArgsList: TypeAlias = ListOfBatches
