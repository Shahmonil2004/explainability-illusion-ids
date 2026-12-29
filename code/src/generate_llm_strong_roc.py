"""Plot same-sample ROC curves from the saved 1,000-point ROC export."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results"
ROC_DATA = RESULTS_DIR / "llm_strong_roc_sample.csv"
OUTPUT = RESULTS_DIR / "llm_strong_roc_sample.png"


def main():
    if not ROC_DATA.is_file():
        raise FileNotFoundError(f"Saved ROC coordinates are missing: {ROC_DATA}")
    data = pd.read_csv(ROC_DATA)

    fig, axis = plt.subplots(figsize=(8.5, 7.5))
    for model, column in (
        ("XGBoost", "XGBoost_tpr"),
        ("Isolation Forest", "Isolation Forest_tpr"),
        ("Original distilbert agent", "Original distilbert agent_tpr"),
        ("qwen2.5:7b", "qwen2.5:7b_tpr"),
    ):
        axis.plot(data["fpr_grid"], data[column], linewidth=2.0, label=model)

    axis.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="Chance")
    axis.axvline(0.01, color="black", linestyle=":", linewidth=1, label="FPR = 1%")
    axis.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="ROC Curves on the Same Stratified 1,000-Flow Sample",
        xlim=(-0.01, 1.01),
        ylim=(-0.01, 1.01),
    )
    axis.set_xlabel("False Positive Rate", fontsize=14)
    axis.set_ylabel("True Positive Rate", fontsize=14)
    axis.set_title("ROC Curves on the Same Stratified 1,000-Flow Sample", fontsize=14)
    axis.tick_params(axis="both", labelsize=13)
    handles, labels = axis.get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.05),
        fontsize=13,
        ncol=1,
        frameon=False,
    )
    axis.grid(alpha=0.25)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.38)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_bounds = legend.get_window_extent(renderer).extents
    axis_labels_bounds = axis.xaxis.get_tightbbox(renderer).extents
    figure_bounds = fig.bbox.extents
    if (
        legend.get_window_extent(renderer).overlaps(axis.xaxis.get_tightbbox(renderer))
        or legend_bounds[0] < figure_bounds[0]
        or legend_bounds[1] < figure_bounds[1]
        or legend_bounds[2] > figure_bounds[2]
        or legend_bounds[3] > figure_bounds[3]
        or axis_labels_bounds[0] < figure_bounds[0]
        or axis_labels_bounds[1] < figure_bounds[1]
        or axis_labels_bounds[2] > figure_bounds[2]
        or axis_labels_bounds[3] > figure_bounds[3]
    ):
        raise RuntimeError("ROC legend or axis labels overlap or extend beyond the figure")
    fig.savefig(OUTPUT, dpi=300)
    plt.close(fig)
    print(f"Saved ROC figure from saved coordinates only: {OUTPUT}")


if __name__ == "__main__":
    main()
