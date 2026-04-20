import torch
import random
import numpy as np
import torch.nn.functional as F
from typing import TypeAlias
from collections import defaultdict
import numpy.typing as npt
from sklearn.model_selection import train_test_split
from sklearn.utils import gen_batches
from tqdm import tqdm
from utils.utils import import_from_module_by_str, slice_list_by_indices
from settings.settings import (
    ArgKeys, GraphClassNames, NodeType, GraphAttrNames, PatientDescriptionKeys
)
from graphs.graph import ListOfBatches, KBAdjacencyMatrixPerAgeGroup, PatientAdjacencyMatrixPerAgeGroup

from constants.constants import TriageProbGraphModuleStr, NumTriageLevels
from graphs.graph import TrainTestList, Graph
from dataclasses import dataclass

WorkingGraph = import_from_module_by_str(TriageProbGraphModuleStr + GraphClassNames.TriageProbGraph.value)
NodeOrdering = import_from_module_by_str(name=TriageProbGraphModuleStr + GraphAttrNames.NodeOrdering.value)

NumberKBNodes: TypeAlias = dict[NodeType, int]  # number of nodes of NodeType across all age groups in KB


@dataclass
class TriageMap:
    level_to_int = {"t"+str(i): i for i in range(NumTriageLevels)}
    int_to_level = {i: lvl for lvl, i in level_to_int.items()}


class PenaltyMatrix:
    def __init__(self):
        self.penalties = None # TODO: Introduce here your matrix of penalties for mistriaging
                              #       with the structure penalties[ground_truth_level, predicted_level] = penalty

class Nodes:
    def __init__(
            self,
            node_ids: list[str], # ids of all nodes
            children_nodes: dict[str, list[str]], # ids of all children nodes for each node in nodes
    ):
        self.node_ids = node_ids
        self.children_nodes = children_nodes




class MedicalKB:
    def __init__(
            self,
            ages: list[str], # medically relevant age groups

    ):
        self.node_structure_ag = self._initialize_medical_kb(ages)
        self.get_global_node_indices()
        self.get_local_mappings()
        self.map_ag_to_idx = {ag: i for i, ag in enumerate(self.node_structure_ag)}
        self.map_sex_to_idx = {"f": 0, "m": 1}

    @staticmethod
    def _initialize_medical_kb(ages):
        # TODO: insert here your medical knowledge-base structure
        return {
            ag: {
                node_type: Nodes(node_ids=[], children_nodes={},)
                for node_type in NodeType if node_type != NodeType.Patient
            }
            for ag in ages
        }

    def get_global_node_indices(self):
        node_ids_to_global_idx = defaultdict(set)
        for ag, d in self.node_structure_ag.items():
            for n_t, node in d.items():
                node_ids_to_global_idx[n_t].update(node.node_ids)
        self.node_ids_to_global_idx = {
            n_t: {id: i for i, id in enumerate(sorted(list(ids)))} for n_t, ids in node_ids_to_global_idx.items()
        }
        self.global_node_indices_ag = {
            ag: {
                n_type: np.array([i for id, i in ids_map.items() if id in d[n_type].node_ids])
                for n_type, ids_map in self.node_ids_to_global_idx.items()
            }
            for ag, d in self.node_structure_ag.items()
        }

    def get_local_mappings(self):
        self.local_idx_to_id = {
            ag: {
                n_type: {i: id for i, id in enumerate(sorted(d[n_type].node_ids))}
                for n_type in d.keys()
            }
            for ag, d in self.node_structure_ag.items()
        }
        self.id_to_local_idx = {
            ag: {
                n_type: {id: i for i, id in d_v}
                for n_type, d_v in d.items()
            }
            for ag, d in self.local_idx_to_id.items()
        }



class HGNNTriageDataset:
    def __init__(
            self,
            medical_kb: MedicalKB,
            device: torch.device,
    ):
        self.device = device
        self.dtype = torch.float
        self.penalty_mat = PenaltyMatrix()
        self.global_indices_per_node_type = medical_kb.node_ids_to_global_idx
        self.kb_global_indices = medical_kb.global_node_indices_ag
        self.id_to_local_idx, self.local_idx_to_id = medical_kb.id_to_local_idx, medical_kb.local_idx_to_id
        self.node_structure = medical_kb.node_structure_ag
        self.num_kb_nodes = self._calculate_global_node_count()
        self.patient_adj_mat = self._initialize_patient_adj_mat() # TODO
        self.input_data = self._initialize_input_data()  # TODO
        self.kb_embedding_idxs = self._initialize_kb_emb_indices()  # TODO
        self.kb_adj_mat_ag = self._compute_kb_adj_mat_ag() # TODO
        self.num_kb_embeddings = np.sum([n for n in self.num_kb_nodes.values()])
        self.training_list, self.test_list = self.generate_train_test_sets()

    def _initialize_input_data(self):
        return {
            ag: {
                ArgKeys.TriageTarget: torch.tensor([]),
                ArgKeys.PatientSex: [],
                ArgKeys.Penalties: torch.tensor([]),
            }
            for ag in self.kb_global_indices.keys()
        }

    def _compute_kb_adj_mat_ag(self) -> KBAdjacencyMatrixPerAgeGroup:
        """
        Compute Adjacency(D, S), Adjacency(R, D) per age group
        """
        adj_mat_dict = {}
        for ag in self.kb_global_indices.keys():
            # R -> D
            adj_mat_dict[ag] = self._compute_local_adj_mat(NodeType.RiskFactor, NodeType.Disease, ag)

            # D -> S
            adj_mat_dict[ag].update(self._compute_local_adj_mat(NodeType.Disease, NodeType.Symptom, ag))
        return adj_mat_dict


    def _compute_local_adj_mat(self, source_type: NodeType, target_type: NodeType, ag: str):
        idx_to_id_map_source = self.local_idx_to_id[ag][source_type]
        idx_to_id_map_target = self.local_idx_to_id[ag][target_type]
        id_to_idx_map_target = self.id_to_local_idx[ag][target_type]
        target_nodes = self.node_structure[ag][source_type].children_nodes
        adj_mat = torch.zeros(len(idx_to_id_map_source), len(idx_to_id_map_target))
        for source_idx in range(len(idx_to_id_map_source)):
            source_id = idx_to_id_map_source[source_idx]
            for target_id in target_nodes[source_id]:
                target_idx = id_to_idx_map_target[target_id]
                adj_mat[source_idx, target_idx] = 1

        return {source_type: {target_type: adj_mat}}



    def _initialize_patient_adj_mat(self) -> PatientAdjacencyMatrixPerAgeGroup:
        """
        Compute
        - Adjacency(P, D): float  //  conditions rank
        - Adjacency(P, R): int    // 1 (present), -1 (absent), 0 (otherwise)
        - Adjacency(P, S): int    // 1 (present), -1 (absent), 0 (otherwise)
        """
        raise NotImplementedError

    def _initialize_kb_emb_indices(self):
        return {
            ag: torch.tensor([]) for ag in self.kb_global_indices.keys()
        }

    def _create_input_data(self):
        """
                We expect the provided dataset to be a tuple:
                    (
                        dict[int, dict] where each internal dictionary has the structure
                        {
                            "evidence": {
                                NodeType.Symptom: list[int] # over indexing of symptoms. 1 for present, -1 for absent, 0 for unknown
                                NodeType.RiskFactor: list[int] # over indexing of risk-factors. 1 for present, -1 for absent, 0 for unknown
                            },
                            "ranking": list[float] # over indexing of conditions.
                                                   # Normalized posterior prob for the topk conditions. 0 for those not in topk
                            "sex": Sex #  sex of patient
                            "age_group": Ages # patient's age group
                            "ground_truth_triage": int # patient expected triage, 0:5
                        },
                        dict[Ages, any], with the structure
                        {
                         Ages:
                            {
                                NodeType.Symptom: np.array # vector of (global) indices of KB symptoms for patient's age group
                                                      # (according to symptoms indexing),
                                NodeType.RiskFactor: np.array # vector of (global) indices of KB risk-factors for patient's age group
                                                      # (according to risk-factor indexing),
                                NodeType.Disease: np.array # vector of (global) indices of KB diseases for patient's age group
                                                      # (according to diseases indexing)
                            }
                        }
                    )
        """
        # Provided dataset
        patient_dict: dict[int, dict[PatientDescriptionKeys, any]] = dict() # TODO: input information of patients here

        #  Fill embedding indices for KB nodes
        nodes = [n_type for n_type in NodeOrdering if n_type != NodeType.Patient]
        for ag, kb_indices in self.kb_global_indices.items():
            num_nodes = 0
            for node_type in nodes:
                self.kb_embedding_idxs[ag] = torch.cat(
                    [self.kb_embedding_idxs[ag], torch.tensor(kb_indices[node_type] + num_nodes, dtype=self.dtype)]
                )
                num_nodes += self.num_kb_nodes[node_type]
            self.kb_embedding_idxs[ag] = self.kb_embedding_idxs[ag].long().view(1, -1)
        for patient_case in tqdm(patient_dict.values(), desc="Creating input dataset for all patient cases"):
            ag = patient_case[PatientDescriptionKeys.Age]
            # update input dataset
            d = self.input_data[ag]
            triage_level_int = TriageMap.level_to_int[patient_case[PatientDescriptionKeys.GroundTruthTriage]]
            d[ArgKeys.TriageTarget] = torch.cat(
                [d[ArgKeys.TriageTarget], torch.tensor([triage_level_int], dtype=self.dtype)]
            )
            d[ArgKeys.PatientSex].append(patient_case[PatientDescriptionKeys.Sex])
            d[ArgKeys.Penalties] = torch.cat(
                [
                    d[ArgKeys.Penalties],
                    torch.tensor(
                        self.penalty_mat.penalties[patient_case[PatientDescriptionKeys.GroundTruthTriage]],
                        dtype=self.dtype
                    ).view(1, -1)
                ],
                dim=0
            )
            # update patient connections
            d = self.patient_adj_mat[ag]
            for node_type in [NodeType.Symptom, NodeType.RiskFactor]:
                d[node_type] = torch.cat(
                    [
                        d[node_type],
                        torch.tensor(
                            patient_case[PatientDescriptionKeys.Evidence][node_type],
                            dtype=self.dtype
                        ).view(1, -1)
                    ],
                    dim=0
                )
            d[NodeType.Disease] = torch.cat(
                [
                    d[NodeType.Disease],
                    torch.tensor(patient_case[PatientDescriptionKeys.Ranking], dtype=self.dtype).view(1, -1)
                ],
                dim=0
            )

    def generate_train_test_sets(self, patient_batch_size: int = 1, split_frac: float = 0.7):
        self._create_input_data()
        training_list = []
        test_list = []

        for ag in self.input_data:
            train_idxs, test_idxs, train_data, test_data = self.get_train_test_idxs_data(ag, split_frac=split_frac)
            # update train batch
            self._aggregate_patients_and_update(
                patient_batch_size=patient_batch_size,
                num_data_points=len(train_idxs),
                data=train_data,
                ag=ag,
                current_patient_batch=training_list,
                device=self.device,
            )
            # update test batch
            self._aggregate_patients_and_update(
                patient_batch_size=1,
                num_data_points=len(test_idxs),
                data=test_data,
                ag=ag,
                current_patient_batch=test_list,
                device=self.device,
            )

        random.shuffle(training_list)
        random.shuffle(test_list)
        return training_list, test_list

    def get_train_test_idxs_data(self, ag: str, split_frac: float = 0.7):
        idx_list = list(range(len(self.input_data[ag][ArgKeys.PatientSex])))
        if idx_list:
            split_tokens = self.input_data[ag][ArgKeys.TriageTarget]
            idx_list, split_tokens = self._discard_idxs_with_unique_token(idx_list, split_tokens)
            train_idxs, test_idxs = self._split_indices(
                indices_list=idx_list,
                split_tokens=split_tokens,
                split_frac=split_frac
            )
            train_data = self._slice_data(self.input_data[ag], self.patient_adj_mat[ag], train_idxs, ag)
            test_data = self._slice_data(self.input_data[ag], self.patient_adj_mat[ag], test_idxs, ag)
            return train_idxs, test_idxs, train_data, test_data
        return [], [], {}, {}

    @staticmethod
    def _discard_idxs_with_unique_token(idx_list, split_tokens):
        multiplicity = defaultdict(int)
        for token in split_tokens:
            multiplicity[int(token)] += 1
        idxs_to_discard = [idx for idx, token in enumerate(split_tokens) if multiplicity[int(token)] == 1]
        if idxs_to_discard:
            return (
                [idx for idx in idx_list if idx not in idxs_to_discard],
                [int(split_tokens[idx]) for idx in idx_list if idx not in idxs_to_discard]
            )
        return idx_list, [int(v) for v in split_tokens]

    @staticmethod
    def _split_indices(indices_list: list[int], split_tokens: list[int], split_frac: float = 0.7):
        train_idxs, test_idxs, _, _ = train_test_split(
            indices_list,
            split_tokens,
            test_size=1-split_frac,
            stratify=split_tokens,
            random_state=358,
        )
        return train_idxs, test_idxs

    @staticmethod
    def _slice_data(input_data, patient_adj_mat, idxs, ag):
        return {
            "input": {
                ArgKeys.PatientSex: [input_data[ArgKeys.PatientSex][idx] for idx in idxs],
                ArgKeys.TriageTarget: input_data[ArgKeys.TriageTarget][idxs],
                ArgKeys.InputAgeGroup: ag,
                ArgKeys.Penalties: input_data[ArgKeys.Penalties][idxs, :]
            },
            "patient_adj_mat": {
                node_type: adj_mat[idxs, :]
                for node_type, adj_mat in patient_adj_mat.items()
            }
        }

    @staticmethod
    def _collect_input_data(data, ind, ag, device):
        return {
            ArgKeys.TriageTarget: F.one_hot(
                data["input"][ArgKeys.TriageTarget][ind].long(),
                num_classes=NumTriageLevels
            ).to(device),
            ArgKeys.Penalties: data["input"][ArgKeys.Penalties][ind].to(device),
            ArgKeys.InputAgeGroup: ag,
            ArgKeys.PatientSex: (
                [data["input"][ArgKeys.PatientSex][idx] for idx in ind] if isinstance(ind, list)
                else data["input"][ArgKeys.PatientSex][ind]
            )
        }

    def _create_graph(self, data, ind, ag, device):
        patient_adj_mat = {
            node_type: mat[ind, :]
            for node_type, mat in data["patient_adj_mat"].items()
        }
        return WorkingGraph(
            kb_adj_mat_dict_per_ag=self.kb_adj_mat_ag,
            patient_adj_mat=patient_adj_mat,
            age_group=ag,
            device=device,
        )

    def _aggregate_patients_and_update(
            self, patient_batch_size, num_data_points, data, ag, current_patient_batch, device,
    ):
        """
        Aggregates patients by patient_batch_size in a single tuple (input_data, graph)
        and updates the training list with the tuple
        """
        if num_data_points:
            # update batch only if there are new items to add
            if patient_batch_size == 1:
                for s in range(num_data_points):
                    graph = self._create_graph(data=data, ind=[s], ag=ag, device=device)
                    input_data = self._collect_input_data(data=data, ind=[s], ag=ag, device=device)
                    current_patient_batch.append((input_data, graph))
            else:  # patient_batch_size > 1
                indices = list(range(num_data_points))
                random.shuffle(indices)
                for s in gen_batches(num_data_points, patient_batch_size):
                    graph = self._create_graph(data=data, ind=indices[s], ag=ag, device=device)
                    input_data = self._collect_input_data(data=data, ind=indices[s], ag=ag, device=device)
                    current_patient_batch.append((input_data, graph))

    def create_train_val_batches(
            self,
            train_idxs: list[int],
            val_idxs: list[int],
            batch_size: int
    ) -> tuple[ListOfBatches, ListOfBatches]:
        train_batches: ListOfBatches = []
        val_batches: ListOfBatches = []
        for s in gen_batches(len(train_idxs), batch_size=batch_size):
            train_batches.append(
                slice_list_by_indices(input_list=self.training_list, inds_list=train_idxs[s])
            )
        for s in gen_batches(len(val_idxs), batch_size=batch_size):
            val_batches.append(
                slice_list_by_indices(input_list=self.training_list, inds_list=val_idxs[s])
            )
        return train_batches, val_batches

    def _calculate_global_node_count(self):
        return {
            NodeType.Symptom: len(self.global_indices_per_node_type[NodeType.Symptom]),
            NodeType.RiskFactor: len(self.global_indices_per_node_type[NodeType.RiskFactor]),
            NodeType.Disease: len(self.global_indices_per_node_type[NodeType.Disease]),
        }
