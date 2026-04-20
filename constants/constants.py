from pathlib import Path

NumTriageLevels = 5

# TODO why loading by string?
LossModuleStr = "losses.loss_functions."

EncoderModuleStr = "encoder.encoder."

ManifoldModuleStr = "manifolds."

TriageProbGraphModuleStr = "graphs.triage_prob_graph."


TUNING_RESULTS_PATH = Path("../tuning_results")

CSV_NAME = "metrics.csv"

