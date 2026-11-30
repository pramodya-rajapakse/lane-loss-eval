import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

from src.dataset import unnormalize
from src.evaluate import compute_metrics


def plot_training_curves(histories_df, metrics=("val_f1", "val_precision", "val_recall", "val_iou")):
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        for experiment_name, group in histories_df.groupby("exp_name"):
            ax.plot(group["epoch"], group[metric], marker="o", markersize=3, label=experiment_name)
        ax.set_title(metric)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)

    axes[-1].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    return fig


def plot_metric_bars(summary_df, metric="fdr"):
    piv = summary_df.pivot(index="split", columns="exp_name", values=metric)
    ax = piv.plot(kind="bar", figsize=(9, 4.5), rot=0)
    ax.set_title(f"{metric.upper()} by Test Split")
    ax.set_ylabel(metric.upper())
    ax.grid(axis="y", alpha=0.3)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    return ax.get_figure()


def plot_pr_curves(pr_df, split="glare"):
    sub = pr_df[pr_df["split"] == split]
    fig, ax = plt.subplots(figsize=(6.5, 5))

    for experiment_name, group in sub.groupby("exp_name"):
        group = group.sort_values("recall")
        pr_auc = np.trapz(group["precision"], group["recall"])
        ax.plot(group["recall"], group["precision"], marker="o", markersize=3, label=f"{experiment_name} (AUC={pr_auc:.3f})")

    ax.set_title(f"Precision-Recall Curve ({split})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig


@torch.no_grad()
def plot_side_by_side(models_dict: dict, dataset, index: int, device: torch.device, threshold: float = 0.5, fp_radius: int = 3):
    image_tensor, mask_tensor = dataset[index]
    image_rgb = unnormalize(image_tensor)
    ground_truth = mask_tensor.squeeze().numpy().astype(np.uint8)

    dilated_ground_truth = (
        F.max_pool2d(
            mask_tensor.float().view(1, 1, *ground_truth.shape),
            kernel_size=2 * fp_radius + 1,
            stride=1,
            padding=fp_radius,
        )
        .squeeze()
        .numpy()
        .astype(np.uint8)
    )

    num_cols = 1 + len(models_dict)
    fig, axes = plt.subplots(1, num_cols, figsize=(5 * num_cols, 3.8))

    axes[0].imshow(image_rgb)
    axes[0].set_title(f"Sample #{index}")
    axes[0].axis("off")

    image_batch = image_tensor.unsqueeze(0).to(device)
    mask_batch = mask_tensor.unsqueeze(0).to(device).long()

    for ax, (name, model) in zip(axes[1:], models_dict.items()):
        probabilities = model(image_batch).sigmoid()
        tp, fp, fn, tn = smp.metrics.get_stats(probabilities, mask_batch, mode="binary", threshold=threshold)
        metrics = compute_metrics(tp.cpu(), fp.cpu(), fn.cpu(), tn.cpu())

        prediction = (probabilities.squeeze().cpu().numpy() > threshold).astype(np.uint8)
        overlay = image_rgb.copy()

        tp_mask = (prediction == 1) & (ground_truth == 1)
        bfp_mask = (prediction == 1) & (ground_truth == 0) & (dilated_ground_truth == 1)
        ffp_mask = (prediction == 1) & (ground_truth == 0) & (dilated_ground_truth == 0)
        fn_mask = (prediction == 0) & (ground_truth == 1)


        overlay[tp_mask] = overlay[tp_mask] * 0.4 + np.array([0.0, 1.0, 0.0]) * 0.6
        overlay[bfp_mask] = overlay[bfp_mask] * 0.4 + np.array([1.0, 0.85, 0.0]) * 0.6
        overlay[ffp_mask] = overlay[ffp_mask] * 0.4 + np.array([1.0, 0.0, 0.0]) * 0.6
        overlay[fn_mask] = overlay[fn_mask] * 0.4 + np.array([0.0, 0.4, 1.0]) * 0.6

        ax.imshow(overlay)
        ax.set_title(f"{name}\nF1={metrics['f1']:.2f} - P={metrics['precision']:.2f} - FDR={metrics['fdr']:.2f}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    return fig
