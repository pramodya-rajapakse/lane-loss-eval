# Evaluating Loss Functions for Lane Marking Segmentation in Night and Glare Conditions
## ECS-174 Fall 2026 Final Project

This project repository contains the code for an analysis of different semantic segmentation loss functions on the task of lane line detection. The analysis focuses on difficult scenarios like nighttime driving and glare.

### File Structure
```
checkpoints/ # model checkpoints
data/
    culane_subset/ # test samples
results/
    figures/ # images generated from notebooks
    metrics_summary.csv
    per_image_stat.csv
    pr_curves.csv
src/
    notebooks/
        quantitative_eval.ipynb # metrics performance
        train.ipynb # train code (Colab)
        training_trends.ipynb # training plots
        visual_analysis.ipynb # prediction samples
    dataset.py
    evaluate.py
    extract_test_data.py
    load.py
    run_eval.py
    stats.py
    visualize.py
```

### Usage

Running `run_eval.py` parses the models in `checkpoints/` and produces the results csv files in `results/` for overall metrics, per image metrics, and precision-recall curves.

The cells in the `notebooks/` can be run to get training results, metric results on the different test splits (mixed conditions, night, glare).

### References

This project utilizes the [CULane](https://xingangpan.github.io/projects/CULane.html) dataset for traffic lane detection.

