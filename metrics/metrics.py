import torch
from settings.settings import TriageLogits, ArgKeys, MetricsNames
from graphs.graph import ListOfBatches
from encoder.encoder import Encoder
from constants.constants import NumTriageLevels
from losses.loss_functions import entropy_loss, LossArgsDict
from enum import Enum


class MetricArgs(Enum):
    MetricVals = "metric_vals"
    NumCases = "num_cases"
    TrueLevels = "true_levels"
    PredictedLevels = "predicted_levels"
    FixedLevel = "fixed_level"


IntToTriageLevel = {i: "t"+str(i) for i in range(NumTriageLevels)}

TriageLevelsVect = torch.tensor(range(NumTriageLevels)).to(
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
)

MetricNameToTriageLevel = {
    MetricsNames.AccuracyT0: 0,
    MetricsNames.AccuracyT1: 1,
    MetricsNames.AccuracyT2: 2,
    MetricsNames.AccuracyT3: 3,
    MetricsNames.AccuracyT4: 4,
}

AllMetrics = [metric for metric in MetricsNames if metric not in [MetricsNames.AccuracyPerTriageLevel]]

MinimizeMaximize = {metric: "minimize" if "penalty" in metric.value else "maximize" for metric in AllMetrics}

metric_val_dict: dict[MetricsNames, any] = {
    name: {i: 0.0 for i in range(NumTriageLevels)} if "per_triage_level" in name.value else 0.0
    for name in MetricsNames
}
num_cases_dict: dict[MetricsNames, any] = {
    name: {i: 0 for i in range(NumTriageLevels)} if "per_triage_level" in name.value else 0
    for name in MetricsNames
}


def predict_triage_level(x: TriageLogits):
    return x.argmax(dim=1)


def compute_metric(batch: ListOfBatches, encoder: Encoder, metric_name: MetricsNames):
    metric_val = (
        metric_val_dict[metric_name].copy() if isinstance(metric_val_dict[metric_name], dict)
        else metric_val_dict[metric_name]
    )
    num_cases = (
        num_cases_dict[metric_name].copy() if isinstance(num_cases_dict[metric_name], dict)
        else num_cases_dict[metric_name]
    )
    with torch.no_grad():
        sex_embs, ag_embs = encoder.compute_sex_age_initial_embeddings()
        kb_embs = encoder.compute_kb_initial_embeddings()
        for data_list in batch:
            for args, graph in data_list:
                args[ArgKeys.InitialSexEmbedding] = torch.cat(
                    tensors=tuple(sex_embs[sex] for sex in args[ArgKeys.PatientSex]),
                    dim=0
                )
                args[ArgKeys.InitialAgeGroupEmbedding] = ag_embs[args[ArgKeys.InputAgeGroup]]
                args[ArgKeys.InitialKBEmbeddings] = kb_embs[args[ArgKeys.InputAgeGroup]]
                logits = encoder(graph=graph, args=args)
                predicted_levels = predict_triage_level(logits)
                true_levels = torch.einsum("ab,b->a", args[ArgKeys.TriageTarget], TriageLevelsVect).view_as(
                    predicted_levels
                )
                metric_args = {
                    MetricArgs.MetricVals: metric_val,
                    MetricArgs.NumCases: num_cases,
                    MetricArgs.TrueLevels: true_levels,
                    ArgKeys.TriageTarget: args[ArgKeys.TriageTarget],
                    MetricArgs.PredictedLevels: predicted_levels,
                    ArgKeys.InputLoss: logits,
                    MetricArgs.FixedLevel: MetricNameToTriageLevel.get(metric_name, 0),
                }
                metric_val, num_cases = ComputeMetricDict[metric_name](metric_args)
    return format_final_accuracy_penalty_loss(metric_val, num_cases)


def compute_all_metrics(batch: ListOfBatches, encoder: Encoder):
    metric_val = {metric: 0.0 for metric in AllMetrics}
    num_cases = {metric: 0 for metric in AllMetrics}
    with torch.no_grad():
        sex_embs, ag_embs = encoder.compute_sex_age_initial_embeddings()
        kb_embs = encoder.compute_kb_initial_embeddings()
        for data_list in batch:
            for args, graph in data_list:
                args[ArgKeys.InitialSexEmbedding] = torch.cat(
                    tensors=tuple(sex_embs[sex] for sex in args[ArgKeys.PatientSex]),
                    dim=0
                )
                args[ArgKeys.InitialAgeGroupEmbedding] = ag_embs[args[ArgKeys.InputAgeGroup]]
                args[ArgKeys.InitialKBEmbeddings] = kb_embs[args[ArgKeys.InputAgeGroup]]
                logits = encoder(graph=graph, args=args)
                predicted_levels = predict_triage_level(logits)
                true_levels = torch.einsum("ab,b->a", args[ArgKeys.TriageTarget], TriageLevelsVect).view_as(
                    predicted_levels
                )
                for metric in AllMetrics:
                    metric_args = {
                        MetricArgs.MetricVals: metric_val[metric],
                        MetricArgs.NumCases: num_cases[metric],
                        MetricArgs.TrueLevels: true_levels,
                        ArgKeys.TriageTarget: args[ArgKeys.TriageTarget],
                        MetricArgs.PredictedLevels: predicted_levels,
                        ArgKeys.InputLoss: logits,
                        MetricArgs.FixedLevel: MetricNameToTriageLevel.get(metric, 0),
                    }
                    metric_val[metric], num_cases[metric] = ComputeMetricDict[metric](metric_args)
    return {
        metric: format_final_accuracy_penalty_loss(metric_val[metric], num_cases[metric])
        for metric in metric_val
    }


def compute_loss(args: dict[MetricArgs, any] | LossArgsDict):
    num_cases = args[MetricArgs.NumCases] + 1
    loss = args[MetricArgs.MetricVals]
    loss += entropy_loss(args).item()
    return loss, num_cases


def compute_triage_accuracy(args: dict[MetricArgs, any]):
    metric_val, num_cases, true_levels, predicted_levels = (
        args[MetricArgs.MetricVals],
        args[MetricArgs.NumCases],
        args[MetricArgs.TrueLevels],
        args[MetricArgs.PredictedLevels],
    )
    metric_val += true_levels.eq(predicted_levels).sum().item()
    num_cases += len(predicted_levels)
    return metric_val, num_cases


def compute_triage_level_accuracy(args: dict[MetricArgs, any]):
    metric_val, num_cases, true_levels, predicted_levels = (
        args[MetricArgs.MetricVals],
        args[MetricArgs.NumCases],
        args[MetricArgs.TrueLevels],
        args[MetricArgs.PredictedLevels],
    )
    for i, level in enumerate(true_levels):
        metric_val[level] += predicted_levels[i] == level
        num_cases[level] += 1
    return metric_val, num_cases


def compute_accuracy_fixed_triage_level(args: dict[MetricArgs, any]):
    metric_val, num_cases, true_levels, predicted_levels, fixed_level = (
        args[MetricArgs.MetricVals],
        args[MetricArgs.NumCases],
        args[MetricArgs.TrueLevels],
        args[MetricArgs.PredictedLevels],
        args[MetricArgs.FixedLevel],
    )
    fixed_level_cases = true_levels.eq(fixed_level)
    metric_val += (fixed_level_cases * predicted_levels.eq(fixed_level)).sum().item()
    num_cases += fixed_level_cases.sum().item()
    return metric_val, num_cases


def compute_under_triage_penalty(args: dict[MetricArgs | ArgKeys, any]):
    metric_val, num_cases, true_levels, predicted_levels, penalties = (
        args[MetricArgs.MetricVals],
        args[MetricArgs.NumCases],
        args[MetricArgs.TrueLevels],
        args[MetricArgs.PredictedLevels],
        args[ArgKeys.Penalties],
    )
    metric_val += (
            penalties[torch.arange(penalties.size(0)), predicted_levels]
            * predicted_levels.lt(true_levels)
    ).sum().item()
    num_cases += true_levels.gt(0.0).sum().item()
    return metric_val, num_cases


def compute_over_triage_penalty(args: dict[MetricArgs | ArgKeys, any]):
    metric_val, num_cases, true_levels, predicted_levels, penalties = (
        args[MetricArgs.MetricVals],
        args[MetricArgs.NumCases],
        args[MetricArgs.TrueLevels],
        args[MetricArgs.PredictedLevels],
        args[ArgKeys.Penalties],
    )
    metric_val += (
            penalties[torch.arange(penalties.size(0)), predicted_levels]
            * predicted_levels.gt(true_levels)
    ).sum().item()
    num_cases += true_levels.lt(4.0).sum().item()
    return metric_val, num_cases


def format_final_accuracy_penalty_loss(metric_val, num_cases):
    if isinstance(metric_val, dict):
        return {
            IntToTriageLevel[k]: acc / num_cases[k] if num_cases[k] else None
            for k, acc in metric_val.items()
        }
    return metric_val / num_cases if num_cases else None


ComputeMetricDict = {
    MetricsNames.TriageAccuracy: compute_triage_accuracy,
    MetricsNames.UnderTriagePenalty: compute_under_triage_penalty,
    MetricsNames.OverTriagePenalty: compute_over_triage_penalty,
    MetricsNames.AccuracyPerTriageLevel: compute_triage_level_accuracy,
    MetricsNames.AccuracyT0: compute_accuracy_fixed_triage_level,
    MetricsNames.AccuracyT1: compute_accuracy_fixed_triage_level,
    MetricsNames.AccuracyT2: compute_accuracy_fixed_triage_level,
    MetricsNames.AccuracyT3: compute_accuracy_fixed_triage_level,
    MetricsNames.AccuracyT4: compute_accuracy_fixed_triage_level,
    MetricsNames.Loss: compute_loss,
}


if __name__ == "__main__":
    print(metric_val_dict)



