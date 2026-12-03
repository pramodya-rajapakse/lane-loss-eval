import sys
from pathlib import Path

# project root = parent of src/, so this works from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2, torch
cv2.setNumThreads(0)
torch.set_num_threads(1)

from src.dataset import get_test_datasets
from src.load import ExperimentList
from src.evaluate import evaluate_all

if __name__ == "__main__":
    experiment_list = ExperimentList(PROJECT_ROOT / "checkpoints")
    datasets = get_test_datasets(PROJECT_ROOT / "data" / "culane_subset")

    evaluate_all(
        experiment_list=experiment_list,
        datasets=datasets,
        output_dir=PROJECT_ROOT / "results",
        batch_size=16,
        threshold=0.5,
        force=True,
    )
