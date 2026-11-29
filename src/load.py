import json
from pathlib import Path
import pandas as pd
import torch
import segmentation_models_pytorch as smp


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ExperimentList:
    def __init__(self, checkpoints_dir: str | Path):
        self.checkpoints_dir = Path(checkpoints_dir)

    def list_experiments(self) -> list[str]:
        experiments = []
        for path in sorted(self.checkpoints_dir.iterdir()):
            if path.is_dir() and (path / "best_model.pt").exists() and (path / "config.json").exists():
                experiments.append(path.name)
        return experiments

    def get_config(self, experiment_name: str) -> dict:
        with open(self.checkpoints_dir / experiment_name / "config.json", "r") as f:
            return json.load(f)

    def load_histories(self, experiment_names: list[str] | None = None) -> pd.DataFrame:
        experiment_names = experiment_names or self.list_experiments()
        frames = []
        for name in experiment_names:
            history_path = self.checkpoints_dir / name / "history.csv"
            if history_path.exists():
                df = pd.read_csv(history_path)
                df.insert(0, "exp_name", name)
                frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def load_model(self, experiment_name: str, device: torch.device | None = None) -> torch.nn.Module:
        device = device or get_device()
        config = self.get_config(experiment_name)

        model = smp.Unet(
            encoder_name=config["encoder_name"],
            encoder_weights=None,
            in_channels=3,
            classes=1,
            decoder_attention_type=config.get("decoder_attention", None),
        )

        checkpoint = torch.load(self.checkpoints_dir / experiment_name / "best_model.pt", map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        return model.to(device).eval()


