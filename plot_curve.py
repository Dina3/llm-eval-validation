"""
Plot evaluation accuracy against the reply-length limit (max_tokens).

Reads summary.json from each results folder, so the figure always matches the data.

Usage:
  python3 plot_curve.py results_tok50 results_tok100 results_tok200 results_tok400 results_hard_working
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = "#257de0"     # categorical slot 1
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def load(folder):
    s = json.loads((Path(folder) / "summary.json").read_text())
    return s


def main(folders):
    points = []
    for f in folders:
        s = load(f)
        limit = s.get("max_tokens")
        if limit is None:
            # Older summaries did not record the limit; read it from the folder name.
            name = Path(f).name
            limit = int(name.split("tok")[-1]) if "tok" in name else 1024
        n = s["total_responses"]
        acc = s["grand_mean_accuracy"]
        cut = s["unparseable_responses"]
        wrong = n - round(acc * n) - cut
        points.append((limit, acc * 100, cut, wrong, n))
    points.sort()

    for limit, acc, cut, wrong, n in points:
        print(f"{limit:>5} tokens: accuracy {acc:5.1f}%  cut off {cut}/{n}  wrong {wrong}")

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs, ys, color=SERIES, linewidth=2, zorder=3)
    ax.scatter(xs, ys, s=64, color=SERIES, edgecolor="white", linewidth=2, zorder=4)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.0f}%" if y >= 1 else f"{y:.1f}%", (x, y),
                    textcoords="offset points", xytext=(0, 10), ha="center",
                    fontsize=9, color=TEXT)

    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.minorticks_off()
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Reply-length limit (max_tokens)", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Accuracy (%)", color=TEXT_2, fontsize=9)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    total_wrong = sum(p[3] for p in points)
    total_answered = sum(p[4] - p[2] for p in points)
    fig.suptitle("Same model, same questions: the score is set by the reply limit",
                 x=0.06, ha="left", fontsize=12, color=TEXT, fontweight="bold")
    ax.set_title(f"Every miss was a reply cut off before its answer; "
                 f"{total_wrong} of {total_answered} completed answers were wrong",
                 loc="left", fontsize=9, color=TEXT_2, pad=10)
    fig.tight_layout()
    fig.savefig("accuracy_vs_reply_limit.png")
    print("Saved accuracy_vs_reply_limit.png")


if __name__ == "__main__":
    main(sys.argv[1:] or ["results_tok50", "results_tok100", "results_tok200",
                          "results_tok400", "results_hard_working"])
