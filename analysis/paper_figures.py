"""Publication-width figures for the audited SubPipe comparisons."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


IMAGE = "M1 Image DeepJSCC"
SEMANTIC = "P Semantic JSCC"
COLORS = {IMAGE: "#ae5b18", SEMANTIC: "#08778a"}
INK = "#152633"


def _save(figure, out, name):
    figure.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(out / f"{name}.png", dpi=300)
    plt.close(figure)


def architecture(out):
    fig, ax = plt.subplots(figsize=(7.05, 2.40))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    fig.subplots_adjust(left=.01, right=.99, top=.98, bottom=.02)

    def box(x, y, width, height, fill, edge):
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.003,rounding_size=0.012",
                               facecolor=fill, edgecolor=edge, linewidth=.9, zorder=1)
        ax.add_patch(patch)

    def label(x, y, text, size=8.1, **kwargs):
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, zorder=3, **kwargs)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": "#425d6d", "lw": 1.1}, zorder=2)

    stages = ((.015, .298, "AUV / transmitter", "#eff7f8", "#95b8bf"),
              (.363, .274, "Modeled acoustic link", "#fff5e7", "#d7a76d"),
              (.690, .295, "Gateway / receiver", "#eff7f8", "#95b8bf"))
    for left, width, title, color, border in stages:
        box(left, .22, width, .72, color, border)
        label(left + width / 2, .86, title, 9.0, fontweight="bold")
    left, right = .164, .838
    for x, nodes in ((left, ("Cam0 RGB frame\n3 × 128 × 128", "Semantic encoder\n64 × 16 × 16 feature",
                             "Feature codec encoder")),
                     (right, ("Feature codec decoder\n64 × 16 × 16 feature", "Segmentation head\n2 × 128 × 128 logits",
                              "Pipeline mask"))):
        for y, node in zip((.70, .51, .32), nodes):
            box(x - .123, y - .061, .246, .122, "#ffffff", "#aac3c9")
            label(x, y, node)
        arrow((x, .638), (x, .576))
        arrow((x, .448), (x, .386))
    label(.500, .69, "Complex baseband", 8.4, fontweight="bold")
    label(.500, .53, "AWGN or time-varying\nBlack CIR surrogate")
    label(.500, .33, "k complex symbols per frame", 7.7)
    arrow((.290, .32), (.357, .32))
    arrow((.642, .70), (.714, .70))
    ax.text(.02, .087, "Signal flow", fontsize=7.6, color=INK, va="center")
    arrow((.143, .087), (.182, .087))
    ax.text(.21, .087, "Reference masks supervise CE + Dice and provide offline scoring labels.",
            fontsize=7.6, color=INK, va="center")
    _save(fig, out, "figure_a_system_architecture")


def channel_uses(rows, out):
    fig, ax = plt.subplots(figsize=(5.9, 3.40), layout="constrained")
    observed = [r for r in rows if r["comparison_case"] == "matched_awgn" and r["test_snr_db"] == 10]
    clean = next(r for r in rows if r["comparison_case"] == "clean_reference")
    for model, marker, short in ((IMAGE, "s", "M1 · image DeepJSCC"), (SEMANTIC, "o", "P · semantic JSCC")):
        series = sorted((r for r in observed if r["model"] == model), key=lambda r: r["channel_uses"])
        ax.errorbar([r["channel_uses"] for r in series], [r["pipeline_iou_mean"] for r in series],
                    yerr=[r["pipeline_iou_std"] for r in series], label=short, color=COLORS[model], marker=marker,
                    linewidth=1.5, elinewidth=1.0, capsize=3, markersize=4.5)
    ax.axhline(clean["pipeline_iou_mean"], linestyle="--", color="#53646d", linewidth=1, label="M0 · clean RGB")
    ax.set(xlabel="Complex channel uses per frame, k", ylabel="Pipeline IoU", ylim=(0, 1),
           xticks=sorted({row["channel_uses"] for row in observed}))
    ax.set_title("AWGN, receive SNR 10 dB", fontsize=9, loc="left", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dce4e7", linewidth=.65)
    ax.legend(loc="upper right", frameon=False, fontsize=8.2)
    _save(fig, out, "figure_b_channel_uses")


def mismatch(rows, out):
    fig, panels = plt.subplots(1, 2, figsize=(7.05, 3.70), sharey=True, layout="constrained")
    snrs = [0, 5, 10, 15, 20]
    tests = ("AWGN", "Black nominal holdout", "Black late holdout")
    labels = [f"{model} · {channel}" for channel in ("AWGN", "Nominal", "Late") for model in ("M1", "P")]
    table = {(r["train_channel"], r["test_channel"], r["model"], r["test_snr_db"]): r["pipeline_iou_mean"]
             for r in rows if r["channel_uses"] == 1024}
    for panel, train, heading in zip(panels, ("AWGN", "Black CIR surrogate"), ("AWGN training", "Black surrogate training")):
        values = np.array([[table[train, channel, model, snr] for snr in snrs] for channel in tests for model in (IMAGE, SEMANTIC)])
        image = panel.imshow(values, cmap="viridis", vmin=0., vmax=1., aspect="auto")
        for (i, j), val in np.ndenumerate(values):
            panel.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7.7,
                       color="#112732" if val >= .61 else "white")
        for border in (1.5, 3.5):
            panel.axhline(border, color="white", linewidth=.65, alpha=.8)
        panel.set(xticks=range(len(snrs)), xticklabels=snrs, yticks=range(len(labels)), yticklabels=labels,
                  xlabel="Receive SNR (dB)")
        panel.set_title(heading, fontsize=9, color=INK, fontweight="bold")
        panel.tick_params(labelsize=8)
    fig.colorbar(image, ax=list(panels), label="Pipeline IoU", shrink=.92, pad=.03)
    _save(fig, out, "figure_c_snr_and_channel_mismatch")


def write_figures(rows, directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.0, "pdf.fonttype": 42, "axes.labelcolor": INK}):
        architecture(out)
        channel_uses(rows, out)
        mismatch(rows, out)
