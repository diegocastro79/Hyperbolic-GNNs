import torch
import pathlib
from encoder.encoder import Encoder


def save_upload_model_state(
        model: Encoder,
        path: pathlib.Path,
        trial: int = None,
        fold: int = None,
        upload: bool = False,
) -> Encoder | None:
    if trial is not None and fold is not None:
        file_path = path / f"best_model_trial_{trial}_fold_{fold}.pt"
    elif trial is not None:
        file_path = path / f"best_model_trial_{trial}.pt"
    else:
        file_path = path / f"best_model.pt"
    if upload:
        if pathlib.Path(file_path).exists():
            model.load_state_dict(torch.load(file_path, weights_only=True))
            return model
        raise ValueError(f"The file {path} does not exists!\n")
    torch.save(model.state_dict(), file_path)
