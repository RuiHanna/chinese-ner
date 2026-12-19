from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .io import read_json, write_csv, write_json


def plot_training(history: list[dict], path: Path) -> None:
    figure = Figure(figsize=(9, 3.6), layout="constrained")
    FigureCanvasAgg(figure)
    loss, metrics = figure.subplots(1, 2)
    epochs = [row["epoch"] for row in history]
    for key, label in (("train_loss", "Train loss"), ("validation_loss", "Validation loss")):
        loss.plot(epochs, [row[key] for row in history], marker="o", label=label)
    for key in ("precision", "recall", "f1"):
        metrics.plot(epochs, [row[key] for row in history], marker="o", label=key.upper())
    for axis in (loss, metrics):
        axis.set(xlabel="Epoch", xticks=epochs)
        axis.legend()
        axis.grid(alpha=0.2)
    metrics.set_ylim(0, 1.03)
    figure.savefig(path, dpi=140)


def plot_experiment(directory: Path, comparison_id: str) -> None:
    summaries = [read_json(path) for path in sorted(directory.glob("*/summary.json"))]
    summaries = [summary for summary in summaries if summary["comparison_id"] == comparison_id]
    if not summaries:
        return
    methods = [summary["method"] for summary in summaries]
    figure = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(figure)
    overall, labels, vocabulary, speed = figure.subplots(2, 2).flat
    for axis, groups, title in (
        (overall, ["precision", "recall", "f1"], "Overall scores"),
        (labels, ["PER", "LOC", "ORG"], "F1 by entity type"),
        (vocabulary, ["seen", "unseen"], "F1 by training vocabulary"),
    ):
        width = 0.8 / len(summaries)
        for i, summary in enumerate(summaries):
            metrics = summary["metrics"]
            values = [metrics["overall"][name] if axis is overall else metrics[name]["f1"] for name in groups]
            offsets = [x + (i - (len(summaries) - 1) / 2) * width for x in range(len(groups))]
            axis.bar(offsets, values, width=width, label=summary["method"])
        axis.set(title=title, xticks=range(len(groups)), xticklabels=groups, ylim=(0, 1.03))
        axis.legend()
    timed = [summary for summary in summaries if summary["mean_uncached_ms"] is not None]
    speed.set(title="Uncached inference latency", ylabel="Mean ms / text")
    if timed:
        speed.bar([summary["method"] for summary in timed], [summary["mean_uncached_ms"] for summary in timed])
    figure.savefig(directory / "comparison.png", dpi=140)
    write_json(directory / "comparison.json", {"comparison_id": comparison_id, "methods": methods})
    write_csv(directory / "comparison.csv",
              ["method", "group", "tp", "fp", "fn", "support", "precision", "recall", "f1"],
              ({"method": summary["method"], "group": group, **values}
               for summary in summaries for group, values in summary["metrics"].items()))
