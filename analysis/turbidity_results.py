"""EXP-4 paired summaries and publication figures from saved measurements."""

from collections import defaultdict
import csv
from statistics import mean, stdev

from analysis.synthetic_turbidity import LEVELS, TurbidityDataset
from data_adapters.subpipe_segmentation import write_csv


MODEL_NAMES = {"clean": "M0 Clean Segmentation", "image": "M1 Image DeepJSCC", "semantic": "P Semantic JSCC"}
CONDITION_TITLES = {"EXP-4A": "AWGN", "EXP-4B": "Black nominal", "EXP-4C": "Black late"}
LOW_BASELINE_IOU = 0.01
CONTEXT_FIELDS = (
    "experiment", "evaluation_channel", "channel_scope", "channel_provenance", "channel_mismatch",
    "model", "training", "level", "level_name", "transmittance", "channel_uses", "test_snr_db",
    "noise_seed", "images",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def paired_comparisons(metrics):
    index = {(r["experiment"], r["model"], r["train_seed"], r["level"]): r["pipeline_iou"] for r in metrics}
    if len(index) != len(metrics):
        raise ValueError("duplicate EXP-4 condition, model, seed and level")
    for row in metrics:
        experiment, model, seed, level = (row[key] for key in ("experiment", "model", "train_seed", "level"))
        baseline = index[experiment, model, seed, "L0"]
        current = row["pipeline_iou"]
        yield {
            **{key: row[key] for key in CONTEXT_FIELDS},
            "train_seed": seed,
            "l0_pipeline_iou": baseline,
            "pipeline_iou": current,
            "miou": row["miou"],
            "pipeline_iou_drop": baseline - current,
            "pipeline_iou_retention": current / baseline if baseline > 0 else None,
            "near_zero_baseline": baseline < LOW_BASELINE_IOU,
            "semantic_minus_image_iou": current - index[experiment, "image", seed, level]
            if model == "semantic" else None,
        }


def seed_summary(comparisons):
    groups = defaultdict(list)
    for row in comparisons:
        groups[row["experiment"], row["model"], row["level"]].append(row)
    for (experiment, _, _), group in sorted(groups.items()):
        seeds = sorted(row["train_seed"] for row in group)
        summary = {
            **{key: group[0][key] for key in CONTEXT_FIELDS},
            "condition_label": CONDITION_TITLES[experiment],
            "model_label": MODEL_NAMES[group[0]["model"]],
            "training_seeds": ",".join(map(str, seeds)),
            "seed_count": len(seeds),
            "near_zero_baseline_seeds": sum(r["near_zero_baseline"] for r in group),
        }
        for field in ("pipeline_iou", "miou", "pipeline_iou_drop", "pipeline_iou_retention", "semantic_minus_image_iou"):
            values = [r[field] for r in group if r[field] is not None]
            summary[f"{field}_mean"] = mean(values) if values else None
            summary[f"{field}_std"] = stdev(values) if len(values) > 1 else None
            summary[f"{field}_seed_count"] = len(values)
        yield summary


def write_score_tables(out, metrics, frames):
    paired = list(paired_comparisons(metrics))
    write_csv(out / "turbidity_metrics.csv", metrics)
    write_csv(out / "turbidity_per_frame.csv", frames)
    write_csv(out / "turbidity_iou_drop.csv", paired)
    write_csv(out / "turbidity_seed_summary.csv", list(seed_summary(paired)))


def plot_score_tables(out):
    import matplotlib.pyplot as plt

    rows = read_csv(out / "turbidity_seed_summary.csv")
    experiments = [exp for exp in CONDITION_TITLES if any(r["experiment"] == exp for r in rows)]
    styles = {"clean": ("#4b5563", "o", ":"), "image": ("#b85112", "s", "--"),
              "semantic": ("#08768e", "^", "-")}
    levels = list(LEVELS)
    ticks = [f"{level}\n{LEVELS[level][0]:.2f}" for level in levels]
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
        for field, ylabel, filename in (
            ("pipeline_iou", "Pipeline IoU", "figure_turbidity_vs_iou"),
            ("pipeline_iou_drop", "Pipeline IoU drop from L0", "figure_turbidity_robustness"),
        ):
            fig, axes = plt.subplots(1, len(experiments), figsize=(7.15, 2.85), sharey=True, squeeze=False)
            handles = {}
            for ax, experiment in zip(axes[0], experiments):
                for model, label in MODEL_NAMES.items():
                    by_level = {r["level"]: r for r in rows if r["experiment"] == experiment and r["model"] == model}
                    if not by_level:
                        continue
                    color, marker, linestyle = styles[model]
                    values = [float(by_level[level][f"{field}_mean"]) for level in levels]
                    spread = [float(by_level[level][f"{field}_std"]) for level in levels]
                    handles[label] = ax.errorbar(range(len(levels)), values, yerr=spread, capsize=2, color=color,
                                                 marker=marker, linestyle=linestyle, lw=1.35, markersize=4.5)
                ax.set_title(CONDITION_TITLES[experiment], fontweight="bold")
                ax.set_xticks(range(len(levels)), ticks)
                ax.set_xlim(-0.18, len(levels) - 0.82)
                ax.grid(axis="y", color="#dce2e8", linewidth=0.6)
                ax.set_axisbelow(True)
                if field == "pipeline_iou_drop":
                    ax.axhline(0, color="#626870", lw=0.85, zorder=1)
            axes[0, 0].set_ylabel(ylabel)
            fig.legend(handles.values(), handles.keys(), loc="upper center", ncols=3, frameon=False)
            fig.supxlabel("Synthetic degradation level and transmittance $t$ (dimensionless)", y=0.04, fontsize=8)
            fig.subplots_adjust(left=0.115, right=0.98, top=0.80, bottom=0.24, wspace=0.18)
            fig.savefig(out / f"{filename}.pdf")
            if field == "pipeline_iou":
                fig.savefig(out / f"{filename}.png", dpi=300)
            plt.close(fig)


def plot_visual_examples(out, data, indices):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    from data_adapters.subpipe_segmentation import IGNORE

    datasets = [TurbidityDataset(data, level) for level in LEVELS]
    palette = ["#1c2733", "#51c6a9", "#c99b59"]
    fig, axes = plt.subplots(len(indices), len(datasets) + 1, figsize=(8.2, 5.1), squeeze=False)
    for row, index in zip(axes, indices):
        for ax, wrapped in zip(row, datasets):
            ax.imshow(wrapped[index]["image"].permute(1, 2, 0).numpy())
        original = datasets[0][index]
        mask = original["mask"].clone()
        mask[mask == IGNORE] = 2
        row[-1].imshow(mask.numpy(), cmap=ListedColormap(palette), vmin=0, vmax=2, interpolation="nearest")
        row[0].text(-0.06, 0.5, original["sample_id"].split("/")[-1], rotation=90, size=7,
                    ha="right", va="center", transform=row[0].transAxes)
        for ax in row:
            ax.set_axis_off()
    for ax, (level, (transmittance, _)) in zip(axes[0], LEVELS.items()):
        ax.set_title(f"{level}  ($t={transmittance:.2f}$)", fontsize=9)
    axes[0, -1].set_title("Ground truth", fontsize=9)
    fig.legend([Patch(color=color) for color in palette[:2]], ["Background", "Pipeline"],
               loc="lower center", ncols=2, frameon=False, fontsize=8, title="SubPipeMini Chunk2 masks",
               title_fontsize=8)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.93, bottom=0.13, wspace=0.035, hspace=0.07)
    fig.savefig(out / "turbidity_visual_examples.png", dpi=220)
    plt.close(fig)
