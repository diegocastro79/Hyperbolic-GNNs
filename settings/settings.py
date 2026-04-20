from enum import Enum
from typing import TypeAlias
import torch


InvCurvature: TypeAlias = torch.Tensor  # Inverse of hyperbolic space scalar curvature

HyperbolicPoint: TypeAlias = torch.Tensor  # Point in a generic hyperbolic space.
#  Has shape (num_nodes, d+1) for hyperboloid model and (num_nodes, d) for other models

TangentVector: TypeAlias = torch.Tensor  # Tangent vector to a generic hyperbolic point.
#  Has shape (num_nodes, d+1) for hyperboloid model and (num_nodes, d) for other models

EuclideanEmbedding: TypeAlias = torch.Tensor  # Tangent tensor to the hyperbolic origin
#  Has shape (num_nodes, d) for ALL models

TriageLogits: TypeAlias = torch.Tensor  # Tensor of logits encoding the triage probability
#  for each patient node. Has shape (num_patient_nodes, num_triage_levels)

TriageLevelProbs: TypeAlias = torch.Tensor  # Tensor of triage level probabilities
#  Has shape (num_patient_nodes, num_triage_levels)

ActivationFunction: TypeAlias = torch.nn.functional


class ManifoldNames(Enum):
    Hyperboloid = "Hyperboloid"
    Poincare = "Poincare"


class NodeType(Enum):
    RiskFactor = "risk_factor"
    Disease = "disease"
    Symptom = "symptom"
    Patient = "patient"


class EncoderArgKeys(Enum):
    ListEmbeddingDimensions = "embedding_dimensions"
    ListInverseCurvatures = "inverse_curvatures"
    ListActivationFunctions = "activation_functions"
    NumberKBEmbeddings = "number_of_bn_embeddings"
    EmbeddingDim = "embedding_dim"
    KBEmbeddingIndices = "kb_embedding_idxs"


class EncoderNames(Enum):
    TriageProbability = "TriageProbEncoder"
    ExplicitTriageNodes = ""


class LossFunctionNames(Enum):
    EntropyLoss = "entropy_loss"


class GraphClassNames(Enum):
    TriageProbGraph = "TriageProbGraph"


class GraphAttrNames(Enum):
    NodeOrdering = "NodeOrdering"
    NodeConnectivity = "NodeConnectivity"


class ArgKeys(Enum):
    Penalties = "penalties"
    PatientSex = "patient_sex"
    InputAgeGroup = "input_age_group"
    InputLoss = "input_loss"
    TriageTarget = "triage_target"
    TriageWeights = "triage_weights"
    InitialKBEmbeddings = "init_kb_embs"
    InitialSexEmbedding = "init_sex_emb"
    InitialAgeGroupEmbedding = "age_group_emb"


class MetricsNames(Enum):
    Loss = "loss"
    TriageAccuracy = "triage_accuracy"
    AccuracyT0 = "accuracy_t0"
    AccuracyT1 = "accuracy_t1"
    AccuracyT2 = "accuracy_t2"
    AccuracyT3 = "accuracy_t3"
    AccuracyT4 = "accuracy_t4"
    AccuracyPerTriageLevel = "accuracy_per_triage_level"
    UnderTriagePenalty = "under_triage_penalty"
    OverTriagePenalty = "over_triage_penalty"

class PatientDescriptionKeys(Enum):
    Age = "age"
    Sex = "sex"
    GroundTruthTriage = "ground_truth_triage"
    Evidence = "evidence"
    Ranking = "ranking"



GradientArgsDict: TypeAlias = dict[ArgKeys, TriageLogits | TriageLevelProbs | torch.Tensor]

InputDict: TypeAlias = dict[ArgKeys, torch.LongTensor | TriageLevelProbs]  # Input of encoder

PatientEvidences: TypeAlias = dict[NodeType, torch.LongTensor]
#  with the structure {node_type: t[a, b]} where a ranges over patient indexig and b ranges over indexing of
#  evidence of type node_type
#  t[a, b] = 1 if evidence b is present, -1 if it is absent and 0 if it is unknown


PatientRanking: TypeAlias = torch.Tensor
#  t[a, b] a ranging over patient indexing and b ranging over conditions indexing
#  t[a, :] contains topk non-zero entries corresponding to the topk conditions in the
#  patient's ranking, such that t[a, b] \propto P(condition with index b | evidences)
#  and t[a, :].sum() = 1

KBEmbeddingIndicesDict: TypeAlias = dict[str, torch.LongTensor]





