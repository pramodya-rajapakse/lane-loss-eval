import numpy as np
import pandas as pd

EPSILON = 1e-7
METRICS = ("precision", "recall", "f1", "fdr", "far_fdr")


def video_id(image_path: str) -> str:
    # "driver_100_30frame/05250325_0272.MP4/00150.jpg" -> "driver_100_30frame/05250325_0272.MP4"
    return image_path.rsplit("/", 1)[0]


def metrics_from_sums(sums: np.ndarray) -> dict:
    tp, fp, fn, far_fp = (sums[..., i] for i in range(4))
    precision = tp / (tp + fp + EPSILON)
    recall = tp / (tp + fn + EPSILON)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn + EPSILON),
        "fdr": 1 - precision,
        "far_fdr": far_fp / (tp + fp + EPSILON),
    }


def cluster_sums(per_image_df: pd.DataFrame, exp_name: str, split: str) -> pd.DataFrame:
    sub = per_image_df[(per_image_df["exp_name"] == exp_name) & (per_image_df["split"] == split)].copy()
    sub["video"] = sub["image_path"].map(video_id)
    return sub.groupby("video")[["tp", "fp", "fn", "far_fp"]].sum()


def cluster_bootstrap_diff(
    per_image_df: pd.DataFrame,
    model_a: str,
    model_b: str,
    split: str,
    n_boot: int = 5000,
    seed: int = 0,
    ci: float = 0.95,
) -> pd.DataFrame:
    a = cluster_sums(per_image_df, model_a, split)
    b = cluster_sums(per_image_df, model_b, split)
    if not a.index.equals(b.index):
        raise ValueError(f"{model_a} and {model_b} do not cover the same videos on split '{split}'")

    a_sums, b_sums = a.to_numpy(float), b.to_numpy(float)
    n_videos = len(a_sums)

    rng = np.random.default_rng(seed)
    # multinomial counts = how many times each video is drawn in a resample
    weights = rng.multinomial(n_videos, np.full(n_videos, 1.0 / n_videos), size=n_boot)
    boot_a = metrics_from_sums(weights @ a_sums)
    boot_b = metrics_from_sums(weights @ b_sums)
    point_a = metrics_from_sums(a_sums.sum(axis=0))
    point_b = metrics_from_sums(b_sums.sum(axis=0))

    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    rows = []
    for m in METRICS:
        boot_diff = boot_a[m] - boot_b[m]
        rows.append({
            "metric": m,
            "a": float(point_a[m]),
            "b": float(point_b[m]),
            "diff": float(point_a[m] - point_b[m]),
            "ci_low": float(np.percentile(boot_diff, lo)),
            "ci_high": float(np.percentile(boot_diff, hi)),
            "n_videos": n_videos,
        })
    out = pd.DataFrame(rows)
    out["significant"] = (out["ci_low"] > 0) | (out["ci_high"] < 0)
    return out


def interpolate_on_curve(curve: pd.DataFrame, x_col: str, x_val: float, y_col: str) -> float:
    x, y = curve[x_col].to_numpy(float), curve[y_col].to_numpy(float)
    for i in range(len(x) - 1):
        if (x[i] - x_val) * (x[i + 1] - x_val) <= 0 and x[i] != x[i + 1]:
            w = (x_val - x[i]) / (x[i + 1] - x[i])
            return float(y[i] + w * (y[i + 1] - y[i]))
    return float("nan")


def operating_point_table(
    pr_df: pd.DataFrame,
    precisions=(0.65, 0.70, 0.75),
    recalls=(0.40, 0.45, 0.50),
    splits=("mixed", "night", "glare"),
) -> pd.DataFrame:
    rows = []
    for split in splits:
        for exp_name, group in pr_df[pr_df["split"] == split].groupby("exp_name"):
            curve = group.sort_values("threshold")
            row = {"split": split, "exp_name": exp_name}
            for p in precisions:
                row[f"R@P{p:.2f}"] = interpolate_on_curve(curve, "precision", p, "recall")
            for r in recalls:
                row[f"P@R{r:.2f}"] = interpolate_on_curve(curve, "recall", r, "precision")
            row["max_f1"] = curve["f1"].max()
            row["max_f1_thr"] = curve.loc[curve["f1"].idxmax(), "threshold"]
            rows.append(row)
    return pd.DataFrame(rows).set_index(["split", "exp_name"])


def compare_models(per_image_df, pairs, splits=("mixed", "night", "glare"), **kwargs) -> pd.DataFrame:
    frames = []
    for model_a, model_b in pairs:
        for split in splits:
            df = cluster_bootstrap_diff(per_image_df, model_a, model_b, split, **kwargs)
            df.insert(0, "split", split)
            df.insert(0, "model_b", model_b)
            df.insert(0, "model_a", model_a)
            frames.append(df)
    return pd.concat(frames, ignore_index=True)
