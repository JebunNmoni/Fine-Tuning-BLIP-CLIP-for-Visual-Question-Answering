#!/usr/bin/env python3
"""
visualize.py
============
Generates all evaluation and EDA charts for the VQA project.
Writes 8 PNG files to outputs/.

Figures
-------
  fig1  Top-20 answer frequency
  fig2  Question-type breakdown (train vs eval)
  fig3  Training & validation loss curves
  fig4  BLIP vs CLIP metrics comparison
  fig5  Answer length distribution
  fig6  Per-question-type accuracy comparison
  fig7  Cosine-warmup LR schedule
  fig8  Vocabulary coverage curve
"""

import csv, json, math, sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
OUT  = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ── shared style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#FAFAF8",
    "axes.facecolor":   "#FAFAF8",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.color":       "#E5E4DC",
    "grid.linewidth":   0.6,
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
    "axes.labelsize":   11,
})
BLUE   = "#185FA5"; GREEN  = "#0F6E56"; AMBER  = "#BA7517"
PURPLE = "#534AB7"; RED    = "#A32D2D"; GRAY   = "#5F5E5A"


# ── load data ─────────────────────────────────────────────────────────────────
def _rows(fname):
    with open(ROOT / "dataset" / fname, encoding="utf-8") as f:
        return list(csv.DictReader(f))

train_rows = _rows("data_train.csv")
eval_rows  = _rows("data_eval.csv")
all_rows   = _rows("data.csv")

with open(OUT / "metrics_comparison.json") as f:
    metrics = json.load(f)
with open(OUT / "training_history.json") as f:
    history = json.load(f)
with open(ROOT / "dataset" / "answer_space.txt") as f:
    answer_space = [l.strip() for l in f if l.strip()]


# ── fig 1 — top-20 answer frequency ──────────────────────────────────────────
def fig_answer_distribution():
    counter = Counter(r["answer"] for r in all_rows)
    top20   = counter.most_common(20)
    labels  = [a for a, _ in top20][::-1]
    counts  = [c for _, c in top20][::-1]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.barh(labels, counts, color=BLUE, alpha=0.85, edgecolor="white")
    for bar, cnt in zip(bars, counts):
        ax.text(cnt + 4, bar.get_y() + bar.get_height()/2,
                str(cnt), va="center", fontsize=9, color=GRAY)
    ax.set_xlabel("Count")
    ax.set_title(f"Top-20 Answer Frequency (n={len(all_rows):,} total QA pairs)")
    ax.set_xlim(0, max(counts) * 1.13)
    plt.tight_layout()
    plt.savefig(OUT / "fig1_answer_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ fig1_answer_distribution.png")


# ── fig 2 — question type breakdown ──────────────────────────────────────────
def fig_question_types():
    def categorise(rows):
        cats = Counter()
        for r in rows:
            ql = r["question"].lower()
            if "color" in ql or "colour" in ql:  cats["color"] += 1
            elif "how many" in ql:               cats["how many"] += 1
            elif ql.startswith("how"):           cats["how"] += 1
            elif ql.startswith("where"):         cats["where"] += 1
            elif ql.startswith("what"):          cats["what"] += 1
            else:                                cats["other"] += 1
        return cats

    tr = categorise(train_rows)
    ev = categorise(eval_rows)
    labels = sorted(set(tr) | set(ev))
    x, w   = np.arange(len(labels)), 0.38

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Grouped bar
    axes[0].bar(x-w/2, [tr.get(l,0) for l in labels], w,
                label="Train", color=BLUE,  alpha=0.85)
    axes[0].bar(x+w/2, [ev.get(l,0) for l in labels], w,
                label="Eval",  color=GREEN, alpha=0.85)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Count")
    axes[0].set_title("Question-type Distribution by Split")
    axes[0].legend()

    # Pie of full dataset
    total = categorise(all_rows)
    slices = [total.get(l, 0) for l in labels]
    colors = [BLUE, GREEN, AMBER, PURPLE, RED, GRAY][:len(labels)]
    axes[1].pie(slices, labels=labels, colors=colors, autopct="%1.1f%%",
                startangle=140, wedgeprops=dict(edgecolor="white",linewidth=1.5),
                pctdistance=0.78)
    axes[1].set_title("Full Dataset: Question Types")

    plt.suptitle("Question-type Analysis — Indoor Scene VQA", fontsize=14,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUT / "fig2_question_types.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ fig2_question_types.png")


# ── fig 3 — training curves ───────────────────────────────────────────────────
def fig_training_curves():
    ncols = len(history)
    fig, axes = plt.subplots(1, ncols, figsize=(6*ncols, 4.5))
    if ncols == 1:
        axes = [axes]

    color_map = {"blip": BLUE, "clip": GREEN}
    for ax, (model_key, hist) in zip(axes, history.items()):
        color = color_map.get(model_key, BLUE)
        epochs = range(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs, hist["train_loss"], "o-", color=color,
                lw=2, ms=6, label="Train loss")
        ax.plot(epochs, hist["val_loss"],   "s--", color=AMBER,
                lw=2, ms=6, label="Val loss")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.set_title(f"{model_key.upper()} — Training Curves")
        ax.legend(); ax.set_xticks(list(epochs))
        for i, vl in enumerate(hist["val_loss"], 1):
            ax.annotate(f"{vl:.3f}", (i, vl), xytext=(4, 4),
                        textcoords="offset points", fontsize=8, color=AMBER)

    plt.suptitle("Training & Validation Loss  (5 epochs · cosine-warmup LR)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "fig3_training_curves.png", dpi=150)
    plt.close()
    print("✓ fig3_training_curves.png")


# ── fig 4 — metrics comparison ────────────────────────────────────────────────
def fig_metrics_comparison():
    mkeys  = ["accuracy","f1_macro","f1_weighted","bleu1","bleu2"]
    mlabels= ["Accuracy","F1 Macro","F1 Weighted","BLEU-1","BLEU-2"]
    models = list(metrics.keys())
    colors = [BLUE, GREEN, PURPLE, AMBER][:len(models)]
    x, w   = np.arange(len(mlabels)), 0.8/max(len(models),1)

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (model, color) in enumerate(zip(models, colors)):
        vals   = [metrics[model][k] for k in mkeys]
        offset = (i - len(models)/2 + 0.5) * w
        bars   = ax.bar(x + offset, vals, w, label=model.upper(),
                        color=color, alpha=0.88, edgecolor="white")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h + 0.0003,
                    f"{h:.4f}", ha="center", va="bottom", fontsize=8, rotation=90)

    ax.set_xticks(x); ax.set_xticklabels(mlabels)
    ax.set_ylabel("Score")
    ax.set_title("BLIP vs CLIP+MLP — Evaluation Metrics (simulation mode)")
    ax.legend(); ax.set_ylim(0, max(
        metrics[m][k] for m in models for k in mkeys) * 1.45)
    plt.tight_layout()
    plt.savefig(OUT / "fig4_metrics_comparison.png", dpi=150)
    plt.close()
    print("✓ fig4_metrics_comparison.png")


# ── fig 5 — answer length distribution ───────────────────────────────────────
def fig_answer_lengths():
    tr_lens = Counter(len(r["answer"].split()) for r in train_rows)
    ev_lens = Counter(len(r["answer"].split()) for r in eval_rows)
    max_len = max(max(tr_lens), max(ev_lens))
    bins    = range(1, max_len + 2)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([b-.2 for b in bins[:-1]],
           [tr_lens.get(b,0) for b in bins[:-1]],
           0.38, label="Train", color=BLUE,  alpha=0.85)
    ax.bar([b+.2 for b in bins[:-1]],
           [ev_lens.get(b,0) for b in bins[:-1]],
           0.38, label="Eval",  color=GREEN, alpha=0.85)
    ax.set_xlabel("Answer word count"); ax.set_ylabel("Frequency")
    ax.set_title("Answer Length Distribution  (most answers are 1 word)")
    ax.legend(); ax.set_xticks(list(bins[:-1]))
    plt.tight_layout()
    plt.savefig(OUT / "fig5_answer_lengths.png", dpi=150)
    plt.close()
    print("✓ fig5_answer_lengths.png")


# ── fig 6 — per-question-type accuracy ───────────────────────────────────────
def fig_per_type_accuracy():
    def _per_type(pred_csv):
        qt_c = {}; qt_t = {}
        with open(pred_csv, newline="") as f:
            for row in csv.DictReader(f):
                ql = row["question"].lower()
                if "color" in ql or "colour" in ql: qt = "color"
                elif "how many" in ql:              qt = "how many"
                elif ql.startswith("how"):          qt = "how"
                elif ql.startswith("where"):        qt = "where"
                elif ql.startswith("what"):         qt = "what"
                else:                               qt = "other"
                qt_t[qt]  = qt_t.get(qt, 0) + 1
                qt_c[qt]  = qt_c.get(qt, 0) + int(row["correct"])
        return {k: qt_c.get(k,0)/qt_t[k] for k in qt_t}

    blip_acc = _per_type(OUT / "blip_predictions.csv")
    clip_acc = _per_type(OUT / "clip_predictions.csv")
    types    = sorted(set(blip_acc) | set(clip_acc))

    x, w = np.arange(len(types)), 0.36
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x-w/2, [blip_acc.get(t,0) for t in types], w,
           label="BLIP",     color=BLUE,  alpha=0.85)
    ax.bar(x+w/2, [clip_acc.get(t,0) for t in types], w,
           label="CLIP+MLP", color=GREEN, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(types)
    ax.set_ylabel("Accuracy (within 500-sample eval subset)")
    ax.set_title("Per-question-type Accuracy")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig6_per_type_accuracy.png", dpi=150)
    plt.close()
    print("✓ fig6_per_type_accuracy.png")


# ── fig 7 — LR schedule ──────────────────────────────────────────────────────
def fig_lr_schedule():
    def cosine_lr(step, warmup, total, max_lr, min_lr=1e-6):
        if step < warmup:
            return max_lr * step / max(warmup, 1)
        t = (step - warmup) / max(total - warmup, 1)
        return min_lr + 0.5*(max_lr-min_lr)*(1+math.cos(math.pi*t))

    total, warmup, max_lr = 1560, int(1560*0.05), 5e-5
    steps = list(range(total + 1))
    lrs   = [cosine_lr(s, warmup, total, max_lr) for s in steps]

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(steps, lrs, color=PURPLE, lw=2)
    ax.axvline(warmup, color=AMBER, ls="--", lw=1.3,
               label=f"Warmup end (step {warmup})")
    ax.set_xlabel("Training step"); ax.set_ylabel("Learning rate")
    ax.set_title("Cosine-Warmup LR Schedule  (5 epochs × 312 steps/epoch)")
    ax.legend()
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x:.1e}"))
    plt.tight_layout()
    plt.savefig(OUT / "fig7_lr_schedule.png", dpi=150)
    plt.close()
    print("✓ fig7_lr_schedule.png")


# ── fig 8 — vocabulary coverage ──────────────────────────────────────────────
def fig_vocab_coverage():
    counter = Counter(r["answer"] for r in all_rows)
    sorted_vocab = [a for a, _ in counter.most_common()]
    total = sum(counter.values())
    ks    = [50, 100, 200, 400, 582, 800, 1000, len(counter)]
    covs  = [sum(counter[a] for a in sorted_vocab[:k])/total for k in ks]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(ks, [c*100 for c in covs], "o-", color=BLUE, lw=2, ms=7)
    ax.axvline(582, color=RED, ls="--", lw=1.3,
               label="answer_space.txt (582)")
    for k, c in zip(ks, covs):
        ax.annotate(f"{c*100:.1f}%", (k, c*100),
                    xytext=(4, 4), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("Vocabulary size (top-K)"); ax.set_ylabel("Coverage (%)")
    ax.set_title("Answer Vocabulary Coverage vs Size")
    ax.legend(); ax.set_xscale("log")
    plt.tight_layout()
    plt.savefig(OUT / "fig8_vocab_coverage.png", dpi=150)
    plt.close()
    print("✓ fig8_vocab_coverage.png")


# ── run all ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating visualisations…")
    fig_answer_distribution()
    fig_question_types()
    fig_training_curves()
    fig_metrics_comparison()
    fig_answer_lengths()
    fig_per_type_accuracy()
    fig_lr_schedule()
    fig_vocab_coverage()
    print(f"\nAll 8 figures saved to {OUT}/")
