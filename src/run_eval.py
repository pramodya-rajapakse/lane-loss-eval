from src.dataset import get_test_datasets
from src.load import ExperimentList
from src.evaluate import evaluate_all

import cv2, torch
cv2.setNumThreads(0)
torch.set_num_threads(1)

if __name__ == "__main__":
    experiment_list = ExperimentList("../../checkpoints")
    datasets = get_test_datasets("../../data/culane_subset")

    evaluate_all(
        experiment_list=experiment_list,
        datasets=datasets,
        output_dir="results",
        batch_size=16,
        threshold=0.5,
        force=True,
    )