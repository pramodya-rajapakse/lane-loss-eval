from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from tqdm.auto import tqdm

from src.load import ExperimentList, get_device


LOWER_IS_BETTER = {"fdr", "fnr"}
EPSILON = 1e-7

# PR sweep grid. Dense at both ends because Tversky/Dice-style losses shift the
# probability distribution (best-F1 threshold for several models was the old 0.05 edge)
DEFAULT_PR_THRESHOLDS = np.round(
    np.concatenate([[0.01, 0.02, 0.03], np.linspace(0.05, 0.95, 19), [0.97, 0.99]]), 2
)


def split_fp_boundary_far(predictions: torch.Tensor, targets: torch.Tensor, radius: int = 3):
    predictions_b = predictions.bool()
    ground_truth_b = targets.bool()

    # binary dilation 
    k = 2 * radius + 1
    dilated_ground_truth = F.max_pool2d(ground_truth_b.float(), kernel_size=k, stride=1, padding=radius).bool()

    fp_mask = predictions_b & ~ground_truth_b
    boundary_fp = (fp_mask & dilated_ground_truth).sum(dim=(1, 2, 3))
    far_fp = (fp_mask & ~dilated_ground_truth).sum(dim=(1, 2, 3))

    return boundary_fp, far_fp

def compute_metrics(tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor, tn: torch.Tensor) -> dict:
    return {
        "precision": smp.metrics.precision(tp, fp, fn, tn, reduction="micro").item(),
        "recall": smp.metrics.recall(tp, fp, fn, tn, reduction="micro").item(),
        "f1": smp.metrics.f1_score(tp, fp, fn, tn, reduction="micro").item(),
        "f05": smp.metrics.fbeta_score(tp, fp, fn, tn, beta=0.5, reduction="micro").item(),
        "iou": smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro").item(),
        "fdr": smp.metrics.false_discovery_rate(tp, fp, fn, tn, reduction="micro").item(),
        "fnr": smp.metrics.false_negative_rate(tp, fp, fn, tn, reduction="micro").item(),
    }


@torch.no_grad()
def evaluate_model_on_split(
    model: torch.nn.Module,
    dataset,
    experiment_name: str,
    split_name: str,
    device: torch.device,
    batch_size: int = 16,
    threshold: float = 0.5,
    fp_radius: int = 3,
    pr_thresholds: np.ndarray | None = None,
):
    if pr_thresholds is None:
        pr_thresholds = DEFAULT_PR_THRESHOLDS

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    tp_all, fp_all, fn_all, tn_all, all_bfp, all_ffp = [], [], [], [], [], []
    pr_accumulate = {t: {"tp": [], "fp": [], "fn": [], "tn": []} for t in pr_thresholds}
    per_image_rows = []
    global_index = 0

    for images, masks in tqdm(loader, desc=f"{experiment_name} - {split_name}", leave=False):
        images = images.to(device)
        masks_long = masks.long()
        probabilities = model(images).sigmoid().cpu()

        # threshold metrics per image, across dataset

        tp, fp, fn, tn = smp.metrics.get_stats(probabilities, masks_long, mode="binary", threshold=threshold)
        tp_c, fp_c, fn_c, tn_c = tp.cpu(), fp.cpu(), fn.cpu(), tn.cpu()
        tp_all.append(tp_c)
        fp_all.append(fp_c)
        fn_all.append(fn_c)
        tn_all.append(tn_c)

        # false positive classification
        predictions_binned = (probabilities >= threshold).int()
        bfp, ffp = split_fp_boundary_far(predictions_binned, masks, radius=fp_radius)
        bfp_c, ffp_c = bfp.cpu(), ffp.cpu()
        all_bfp.append(bfp_c)
        all_ffp.append(ffp_c)

        for b in range(tp_c.shape[0]):
            metrics = compute_metrics(tp_c[b:b+1], fp_c[b:b+1], fn_c[b:b+1], tn_c[b:b+1])
            per_image_rows.append({
                "exp_name": experiment_name,
                "split": split_name,
                "image_index": global_index,
                "image_path": dataset.samples[global_index],
                "tp": int(tp_c[b].item()),
                "fp": int(fp_c[b].item()),
                "fn": int(fn_c[b].item()),
                "tn": int(tn_c[b].item()),
                "boundary_fp": int(bfp_c[b].item()),
                "far_fp": int(ffp_c[b].item()),
                "far_fdr": (ffp_c[b] / (tp_c[b] + fp_c[b] + EPSILON)).item(),
                **metrics,
            })
            global_index += 1

        # PR sweep

        for t in pr_thresholds:
            t_tp, t_fp, t_fn, t_tn = smp.metrics.get_stats(probabilities, masks_long, mode="binary", threshold=float(t))
            pr_accumulate[t]["tp"].append(t_tp)
            pr_accumulate[t]["fp"].append(t_fp)
            pr_accumulate[t]["fn"].append(t_fn)
            pr_accumulate[t]["tn"].append(t_tn)

    # dataset summary

    cat_tp = torch.cat(tp_all, dim=0)
    cat_fp = torch.cat(fp_all, dim=0)
    cat_fn = torch.cat(fn_all, dim=0)
    cat_tn = torch.cat(tn_all, dim=0)

    summary_metrics = compute_metrics(cat_tp, cat_fp, cat_fn, cat_tn)

    total_tp = cat_tp.sum().item()
    total_fp = cat_fp.sum().item()
    total_fn = cat_fn.sum().item()
    total_bfp = torch.cat(all_bfp, dim=0).sum().item()
    total_ffp = torch.cat(all_ffp, dim=0).sum().item()

    summary = {
        "exp_name": experiment_name,
        "split": split_name,
        "threshold": threshold,
        **summary_metrics,
        "boundary_fp_rate": total_bfp / (total_fp + EPSILON),
        "far_fdr": total_ffp / (total_tp + total_fp + EPSILON),
        "f1_tolerant": (2 * (total_tp + total_bfp)) / (2 * (total_tp + total_bfp) + total_ffp + total_fn + EPSILON),
    }

    # pr curve points
    pr_rows = []
    for t in pr_thresholds:
        metrics = compute_metrics(
            torch.cat(pr_accumulate[t]["tp"], dim=0),
            torch.cat(pr_accumulate[t]["fp"], dim=0),
            torch.cat(pr_accumulate[t]["fn"], dim=0),
            torch.cat(pr_accumulate[t]["tn"], dim=0),
        )
        pr_rows.append({
            "exp_name": experiment_name,
            "split": split_name,
            "threshold": float(t),
            **metrics
        })

    return summary, per_image_rows, pr_rows


def evaluate_all(
        experiment_list: ExperimentList,
        datasets: dict,
        output_dir: str | Path = "results",
        experiment_names: list[str] | None = None,
        batch_size: int = 16,
        threshold: float = 0.5,
        force: bool = False,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "metrics_summary.csv"
    per_image_path = output_dir / "per_image_stats.csv"
    pr_path = output_dir / "pr_curves.csv"

    if not force and summary_path.exists() and per_image_path.exists() and pr_path.exists():
        print(f"> loading cached evaluation resuklts from {output_dir}...")
        return (
            pd.read_csv(summary_path),
            pd.read_csv(per_image_path),
            pd.read_csv(pr_path),
        )

    device = get_device()
    experiment_names = experiment_names or experiment_list.list_experiments()
    print(f"> running eval on {device} for {len(experiment_names)} models...")

    summary_rows, per_image_rows, pr_rows = [], [], []

    for experiment_name in experiment_names:
        model = experiment_list.load_model(experiment_name, device=device)
        for split_name, dataset in datasets.items():
            summary, per_image, pr = evaluate_model_on_split(model, dataset, experiment_name, split_name, device, batch_size, threshold)
            summary_rows.append(summary)
            per_image_rows.extend(per_image)
            pr_rows.extend(pr)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary_df = pd.DataFrame(summary_rows)
    per_image_df = pd.DataFrame(per_image_rows)
    pr_df = pd.DataFrame(pr_rows)

    summary_df.to_csv(summary_path, index=False)
    per_image_df.to_csv(per_image_path, index=False)
    pr_df.to_csv(pr_path, index=False)
    print(f"> saved results to {output_dir}")

    return summary_df, per_image_df, pr_df


def find_largest_diffs(
        per_image_df: pd.DataFrame,
        model_a: str,
        model_b: str,
        split: str,
        metric: str = "fdr",
        top_k: int = 5,
):
    sub = per_image_df[
        (per_image_df["split"] == split) & (per_image_df["exp_name"].isin([model_a, model_b]))
    ]
    piv = sub.pivot(index=["image_index", "image_path"], columns="exp_name", values=metric).dropna()
    piv = piv.reset_index()
    piv["diff_a_minus_b"] = piv[model_a] - piv[model_b]

    if metric in LOWER_IS_BETTER:
        a_better = piv.nsmallest(top_k, "diff_a_minus_b")
        b_better = piv.nlargest(top_k, "diff_a_minus_b")
    else:
        a_better = piv.nlargest(top_k, "diff_a_minus_b")
        b_better = piv.nsmallest(top_k, "diff_a_minus_b")
    return a_better, b_better

