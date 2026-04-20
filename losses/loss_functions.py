import torch
import torch.nn.functional as F
from typing import TypeAlias
from settings.settings import ArgKeys, TriageLogits, TriageLevelProbs

LossArgsDict: TypeAlias = dict[ArgKeys, TriageLogits | TriageLevelProbs | torch.Tensor]


def entropy_loss(loss_args: LossArgsDict) -> torch.Tensor:
    x = loss_args[ArgKeys.InputLoss]
    y = loss_args[ArgKeys.TriageTarget].to(torch.float)
    triage_weights = loss_args.get(ArgKeys.TriageWeights)
    return F.cross_entropy(input=x, target=y, weight=triage_weights)
