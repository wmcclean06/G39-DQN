"""
DQN vs Double-DQN comparison plot generator
============================================

Produces a set of figures that turn the (currently word-only) efficacy
comparison of DQN vs Double-DQN and across seeds into measured, plotted
evidence. This directly fixes the report weakness:

    "Double DQN is coded but its efficacy is only described in words ...
     no measured result, no table, no plot comparing the two."

Inputs (read from the runs/ directory extracted from runs.zip):
    spaceinvaders_dqn_drop0.2_seed1/   DQN   , seed 1
    spaceinvaders_dqn_drop0.2_seed27/  DQN   , seed 27
    spaceinvaders_dqn_drop0.2_seed42/  DQN   , seed 42   <- the baseline DQN
    spaceinvaders_ddqn_drop0.2_seed42/ Double-DQN, seed 42  <- same seed, to isolate the algorithm change
    random_baseline_spaceinvaders.npy  30 random-play episodes (reference floor)

Each episodes.csv has: step, episode, score, return, length, epsilon, time_s
Each train_log.csv has: step, loss, mean_q, epsilon

Outputs (saved to OUT_DIR):
    01_learning_curves_score.png      smoothed episode score over training, all 4 runs
    02_learning_curves_return.png     smoothed episode return over training
    03_eval_score_bar.png             bar chart: mean final-window score per run (+/- std)
    04_final_score_boxplot.png        box plot of last-N episode scores per run
    05_dqn_vs_ddqn_trainlog.png       DQN vs Double-DQN: loss, mean_q, epsilon (matched seed 42)
    06_seed_sensitivity.png           the 3 DQN seeds only, to show seed variance
    07_summary_2x2.png                one combined 2x2 figure for the report
    comparison_summary.csv            the numbers behind every plot

Usage:
    python plot_comparison.py [RUNS_DIR] [OUT_DIR]
Defaults: RUNS_DIR = ./runs , OUT_DIR = . (next to this script)

The script is self-contained: only pandas, numpy, matplotlib.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ------------------------------------------------------------------ fonts
# DejaVu Sans is fine here (all labels are English), but register the CJK
# fonts too in case the user relabels axes in another language.
for _f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
           "/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf"):
    if os.path.exists(_f):
        try:
            fm.fontManager.addfont(_f)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 130

# ------------------------------------------------------------------ config
# Map each run folder to a clean legend label + colour.
# The algorithm + seed are parsed from the folder name so the script works
# even if the folder list changes, but we keep an explicit display order.
RUN_SPECS = [
    # (folder_glob, display_label, algorithm, seed, colour)
    ("spaceinvaders_dqn_drop0.2_seed1",  "DQN  (seed 1)",        "DQN",   1,  "#1f77b4"),
    ("spaceinvaders_dqn_drop0.2_seed27", "DQN  (seed 27)",       "DQN",   27, "#17becf"),
    ("spaceinvaders_dqn_drop0.2_seed42", "DQN  (seed 42)",       "DQN",   42, "#2ca02c"),
    ("spaceinvaders_ddqn_drop0.2_seed42","Double-DQN (seed 42)", "DDQN",  42, "#d62728"),
]

# Window for the moving average on the per-episode learning curves and the
# "final score" window (last N episodes used as the evaluation window).
SMOOTH_WINDOW = 50          # episodes, for the learning-curve moving average
FINAL_WINDOW  = 200          # episodes, the tail treated as the converged/eval window
BASELINE_NPY = "random_baseline_spaceinvaders.npy"

# ------------------------------------------------------------------ helpers
def smooth(y, w=SMOOTH_WINDOW):
    """Centred moving average; w clipped to len(y). NaNs at the edges."""
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return y
    w = min(w, len(y))
    if w < 2:
        return y
    cumsum = np.cumsum(np.insert(y, 0, 0))
    mid = (cumsum[w:] - cumsum[:-w]) / w
    # pad to same length with edge values
    pad_left = (w - 1) // 2
    pad_right = w - 1 - pad_left
    out = np.empty_like(y)
    out[:pad_left] = np.nan
    out[-pad_right:] = np.nan
    out[pad_left:pad_left + len(mid)] = mid
    return out


def load_run(run_dir):
    """Load episodes.csv + train_log.csv for one run dir into a dict."""
    ep_path = os.path.join(run_dir, "episodes.csv")
    log_path = os.path.join(run_dir, "train_log.csv")
    if not os.path.exists(ep_path):
        return None
    ep = pd.read_csv(ep_path)
    out = {
        "episodes": ep,
        "label": None, "algo": None, "seed": None, "colour": None,
        "train_log": pd.read_csv(log_path) if os.path.exists(log_path) else None,
    }
    return out


def resolve_runs(runs_dir):
    """Find each RUN_SPECS entry under runs_dir and attach its label/colour."""
    runs = []
    for folder, label, algo, seed, colour in RUN_SPECS:
        path = os.path.join(runs_dir, folder)
        if not os.path.isdir(path):
            # try a glob so e.g. "seed42" also matches "..._seed42_*" variants
            hits = glob.glob(os.path.join(runs_dir, folder + "*"))
            path = hits[0] if hits else path
        r = load_run(path)
        if r is None:
            print(f"  [warn] no episodes.csv under {path}, skipping")
            continue
        r.update(label=label, algo=algo, seed=seed, colour=colour, dir=path)
        runs.append(r)
        print(f"  loaded {label}: {len(r['episodes'])} episodes, "
              f"steps 0..{int(r['episodes']['step'].max()):,}")
    return runs


def final_window_stats(episodes, window=FINAL_WINDOW):
    """Mean / std / median of the last `window` episode scores."""
    s = episodes["score"].to_numpy()
    if len(s) == 0:
        return dict(n=0, mean=np.nan, std=np.nan, median=np.nan, max=np.nan)
    tail = s[-window:]
    return dict(
        n=len(tail),
        mean=float(np.mean(tail)),
        std=float(np.std(tail, ddof=1)) if len(tail) > 1 else 0.0,
        median=float(np.median(tail)),
        max=float(np.max(tail)),
    )


# ------------------------------------------------------------------ plots
def plot_learning_curve(runs, value_col, ylabel, title, out_path,
                        window=SMOOTH_WINDOW):
    """Smoothed per-episode metric vs training step, all runs overlaid."""
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    for r in runs:
        ep = r["episodes"]
        x = ep["step"].to_numpy()
        y = smooth(ep[value_col].to_numpy(), w=window)
        ax.plot(x, y, color=r["colour"], linewidth=1.8, label=r["label"])
        # faint raw trace behind it, for honesty
        ax.plot(x, ep[value_col].to_numpy(), color=r["colour"],
                linewidth=0.4, alpha=0.18)
    ax.set_xlabel("Environment step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_eval_bar(runs, baseline_scores, out_path):
    """Bar chart: mean final-window score per run, error bar = std.
    Random baseline drawn as a dashed reference line."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    labels = [r["label"] for r in runs]
    means = [final_window_stats(r["episodes"])["mean"] for r in runs]
    stds = [final_window_stats(r["episodes"])["std"] for r in runs]
    colours = [r["colour"] for r in runs]
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=6, color=colours,
                  edgecolor="black", linewidth=0.6, width=0.62)
    # value labels on top of each bar
    for b, m, sd in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + sd + 8,
                f"{m:.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    # random baseline reference
    if baseline_scores is not None and len(baseline_scores):
        rb = float(np.mean(baseline_scores))
        ax.axhline(rb, color="grey", linestyle="--", linewidth=1.2,
                   label=f"Random baseline ({rb:.0f})")
        ax.legend(loc="upper left", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel(f"Mean score over last {FINAL_WINDOW} episodes")
    ax.set_title("Evaluation score: DQN vs Double-DQN (and seed sensitivity)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_final_box(runs, baseline_scores, out_path):
    """Box plot of the last FINAL_WINDOW episode scores per run.
    Shows the full distribution (not just the mean) of converged behaviour."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    data, labels, colours = [], [], []
    for r in runs:
        s = r["episodes"]["score"].to_numpy()[-FINAL_WINDOW:]
        data.append(s); labels.append(r["label"]); colours.append(r["colour"])
    # tick_labels (matplotlib >= 3.9), falling back to labels on older versions
    try:
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True,
                        widths=0.55, showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="white",
                                       markeredgecolor="black", markersize=6),
                        medianprops=dict(color="black", linewidth=1.4))
    except TypeError:
        bp = ax.boxplot(data, labels=labels, patch_artist=True,
                        widths=0.55, showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="white",
                                       markeredgecolor="black", markersize=6),
                        medianprops=dict(color="black", linewidth=1.4))
    for patch, c in zip(bp["boxes"], colours):
        patch.set_facecolor(c); patch.set_alpha(0.65)
        patch.set_edgecolor("black")
    if baseline_scores is not None and len(baseline_scores):
        ax.axhline(float(np.mean(baseline_scores)), color="grey",
                  linestyle="--", linewidth=1.2,
                  label=f"Random baseline ({np.mean(baseline_scores):.0f})")
        ax.legend(loc="upper left", fontsize=9)
    ax.set_ylabel(f"Episode score (last {FINAL_WINDOW} episodes)")
    ax.set_title("Distribution of converged episode scores")
    ax.grid(True, axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_dqn_vs_ddqn_trainlog(runs, out_path):
    """Match the only DQN/DDQN pair that share a seed (seed 42) and compare
    their training diagnostics: loss, mean_q, epsilon vs step.
    This is the cleanest algorithm-only comparison."""
    dqn = next((r for r in runs
                if r["algo"] == "DQN" and r["seed"] == 42 and r["train_log"] is not None), None)
    ddqn = next((r for r in runs
                 if r["algo"] == "DDQN" and r["seed"] == 42 and r["train_log"] is not None), None)
    if dqn is None or ddqn is None:
        print("  [warn] need both DQN-seed42 and DDQN-seed42 train_log for this plot; skip")
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    panels = [("loss", "Training loss"), ("mean_q", "Mean estimated Q-value"),
              ("epsilon", "Exploration rate (epsilon)")]
    for ax, (col, title) in zip(axes, panels):
        for r, ls in ((dqn, "-"), (ddqn, "--")):
            tl = r["train_log"]
            ax.plot(tl["step"], tl[col], color=r["colour"], linestyle=ls,
                    linewidth=1.5, label=r["label"])
        ax.set_xlabel("Environment step")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        if col != "epsilon":
            ax.set_yscale("log")
    axes[0].legend(loc="best", fontsize=9, framealpha=0.9)
    fig.suptitle("DQN vs Double-DQN (matched seed 42): training diagnostics",
                 y=1.02, fontsize=13, fontweight="bold")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_seed_sensitivity(runs, out_path):
    """The three DQN seeds only: shows how much of the score difference is
    algorithm vs just RNG seed."""
    dqns = [r for r in runs if r["algo"] == "DQN"]
    if len(dqns) < 2:
        print("  [warn] need >=2 DQN seeds for the seed-sensitivity plot; skip")
        return
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    for r in dqns:
        ep = r["episodes"]
        ax.plot(ep["step"], smooth(ep["score"].to_numpy()),
                color=r["colour"], linewidth=1.8, label=r["label"])
    ax.set_xlabel("Environment step")
    ax.set_ylabel(f"Episode score (smoothed, w={SMOOTH_WINDOW})")
    ax.set_title("Seed sensitivity: DQN across seeds 1, 27, 42")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_summary_2x2(runs, baseline_scores, out_path):
    """One combined figure: learning curve, eval bar, final box, DQN-vs-DDQN
    trainlog. Best single image to drop into the report."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), constrained_layout=True)
    # (a) learning curve
    ax = axes[0, 0]
    for r in runs:
        ep = r["episodes"]
        ax.plot(ep["step"], smooth(ep["score"].to_numpy()),
                color=r["colour"], linewidth=1.6, label=r["label"])
    ax.set_xlabel("Environment step"); ax.set_ylabel("Episode score (smoothed)")
    ax.set_title("(a) Learning curves"); ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    # (b) eval bar
    ax = axes[0, 1]
    means = [final_window_stats(r["episodes"])["mean"] for r in runs]
    stds = [final_window_stats(r["episodes"])["std"] for r in runs]
    x = np.arange(len(runs))
    bars = ax.bar(x, means, yerr=stds, capsize=5,
                  color=[r["colour"] for r in runs],
                  edgecolor="black", linewidth=0.6, width=0.62)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 6, f"{m:.0f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    if baseline_scores is not None and len(baseline_scores):
        ax.axhline(float(np.mean(baseline_scores)), color="grey", linestyle="--",
                   linewidth=1.1, label=f"Random ({np.mean(baseline_scores):.0f})")
        ax.legend(loc="upper left", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([r["label"] for r in runs], rotation=12, ha="right", fontsize=8)
    ax.set_ylabel(f"Mean over last {FINAL_WINDOW} eps")
    ax.set_title("(b) Final evaluation score"); ax.grid(True, axis="y", alpha=0.3)
    # (c) box
    ax = axes[1, 0]
    data = [r["episodes"]["score"].to_numpy()[-FINAL_WINDOW:] for r in runs]
    try:
        bp = ax.boxplot(data, tick_labels=[r["label"] for r in runs], patch_artist=True,
                        widths=0.55, showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="white",
                                       markeredgecolor="black", markersize=5),
                        medianprops=dict(color="black", linewidth=1.3))
    except TypeError:
        bp = ax.boxplot(data, labels=[r["label"] for r in runs], patch_artist=True,
                        widths=0.55, showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="white",
                                       markeredgecolor="black", markersize=5),
                        medianprops=dict(color="black", linewidth=1.3))
    for patch, r in zip(bp["boxes"], runs):
        patch.set_facecolor(r["colour"]); patch.set_alpha(0.65); patch.set_edgecolor("black")
    if baseline_scores is not None and len(baseline_scores):
        ax.axhline(float(np.mean(baseline_scores)), color="grey", linestyle="--",
                   linewidth=1.1, label=f"Random ({np.mean(baseline_scores):.0f})")
        ax.legend(loc="upper left", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=8)
    ax.set_ylabel(f"Score (last {FINAL_WINDOW} eps)")
    ax.set_title("(c) Converged score distribution"); ax.grid(True, axis="y", alpha=0.3)
    # (d) DQN vs DDQN trainlog (loss + mean_q)
    ax = axes[1, 1]
    dqn = next((r for r in runs if r["algo"] == "DQN" and r["seed"] == 42), None)
    ddqn = next((r for r in runs if r["algo"] == "DDQN" and r["seed"] == 42), None)
    if dqn and ddqn and dqn["train_log"] is not None and ddqn["train_log"] is not None:
        ax.plot(dqn["train_log"]["step"], dqn["train_log"]["mean_q"],
                color=dqn["colour"], linewidth=1.5, label="DQN mean_q")
        ax.plot(ddqn["train_log"]["step"], ddqn["train_log"]["mean_q"],
                color=ddqn["colour"], linestyle="--", linewidth=1.5, label="DDQN mean_q")
        ax.set_yscale("log")
        ax.set_xlabel("Environment step"); ax.set_ylabel("Mean Q (log)")
        ax.set_title("(d) Q-value growth: DQN vs Double-DQN (seed 42)")
        ax.grid(True, alpha=0.3); ax.legend(loc="best", fontsize=8, framealpha=0.9)
    else:
        ax.text(0.5, 0.5, "train_log.csv missing for DQN/DDQN seed-42 pair",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(d) Q-value growth (unavailable)")
    fig.suptitle("DQN vs Double-DQN on Space Invaders — efficacy comparison",
                 fontsize=14, fontweight="bold", y=1.005)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def write_summary_csv(runs, baseline_scores, out_path):
    rows = []
    for r in runs:
        st = final_window_stats(r["episodes"])
        # also record the full-run mean for context
        full_mean = float(r["episodes"]["score"].mean())
        # Q-overestimation proxy: final mean_q from train_log
        final_q = float("nan")
        if r["train_log"] is not None and len(r["train_log"]):
            final_q = float(r["train_log"]["mean_q"].iloc[-1])
        rows.append({
            "run": os.path.basename(r["dir"]),
            "algorithm": r["algo"],
            "seed": r["seed"],
            "n_episodes": st["n"] + (len(r["episodes"]) - FINAL_WINDOW),
            "final_window_episodes": st["n"],
            "final_mean_score": round(st["mean"], 2),
            "final_std_score": round(st["std"], 2),
            "final_median_score": round(st["median"], 2),
            "final_max_score": round(st["max"], 2),
            "full_run_mean_score": round(full_mean, 2),
            "final_mean_q": round(final_q, 3),
            "total_steps": int(r["episodes"]["step"].max()),
            "training_time_s": round(float(r["episodes"]["time_s"].iloc[-1]), 1),
        })
    if baseline_scores is not None and len(baseline_scores):
        rows.append({
            "run": "random_baseline",
            "algorithm": "random", "seed": "-",
            "n_episodes": len(baseline_scores),
            "final_window_episodes": len(baseline_scores),
            "final_mean_score": round(float(np.mean(baseline_scores)), 2),
            "final_std_score": round(float(np.std(baseline_scores, ddof=1)), 2),
            "final_median_score": round(float(np.median(baseline_scores)), 2),
            "final_max_score": round(float(np.max(baseline_scores)), 2),
            "full_run_mean_score": round(float(np.mean(baseline_scores)), 2),
            "final_mean_q": "", "total_steps": "", "training_time_s": "",
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"  saved {out_path}")
    print()
    print(df.to_string(index=False))
    # headline comparison for the report text
    dqn42 = next((r for r in runs if r["algo"] == "DQN" and r["seed"] == 42), None)
    ddqn42 = next((r for r in runs if r["algo"] == "DDQN" and r["seed"] == 42), None)
    if dqn42 and ddqn42:
        d = final_window_stats(dqn42["episodes"])
        dd = final_window_stats(ddqn42["episodes"])
        print()
        print(f"  >> DQN seed42 final mean = {d['mean']:.1f} +/- {d['std']:.1f}")
        print(f"  >> DDQN seed42 final mean = {dd['mean']:.1f} +/- {dd['std']:.1f}")
        delta = dd["mean"] - d["mean"]
        print(f"  >> Double-DQN - DQN (same seed 42) = {delta:+.1f} "
              f"({100*delta/d['mean']:+.1f}%)")
        # Q overestimation: DQN mean_q vs DDQN mean_q at end
        qd = float(dqn42["train_log"]["mean_q"].iloc[-1]) if dqn42["train_log"] is not None else float("nan")
        qdd = float(ddqn42["train_log"]["mean_q"].iloc[-1]) if ddqn42["train_log"] is not None else float("nan")
        print(f"  >> final mean_q: DQN={qd:.3f}  DDQN={qdd:.3f}  "
              f"(DQN overestimates Q by {qd-qdd:+.3f})")


# ------------------------------------------------------------------ main
def main():
    runs_dir = runs_dir = sys.argv[1] if len(sys.argv) > 1 else r"D:\NeuralComputingProjects\Project2\runs"
    out_dir  = sys.argv[2] if len(sys.argv) > 2 else (os.path.dirname(os.path.abspath(__file__)) or ".")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Reading runs from: {runs_dir}")
    runs = resolve_runs(runs_dir)
    if not runs:
        print("No runs found. Pass the path to the extracted runs/ directory as the first arg.")
        sys.exit(1)

    baseline = None
    bp = os.path.join(runs_dir, BASELINE_NPY)
    if os.path.exists(bp):
        baseline = np.load(bp)
        print(f"  loaded random baseline: {len(baseline)} episodes, mean {baseline.mean():.1f}")

    print(f"\nWriting figures to: {out_dir}\n")

    plot_learning_curve(runs, "score", "Episode score (smoothed)",
                       "Learning curves: episode score over training",
                       os.path.join(out_dir, "01_learning_curves_score.png"))
    plot_learning_curve(runs, "return", "Episode return (smoothed)",
                       "Learning curves: episode return over training",
                       os.path.join(out_dir, "02_learning_curves_return.png"))
    plot_eval_bar(runs, baseline, os.path.join(out_dir, "03_eval_score_bar.png"))
    plot_final_box(runs, baseline, os.path.join(out_dir, "04_final_score_boxplot.png"))
    plot_dqn_vs_ddqn_trainlog(runs, os.path.join(out_dir, "05_dqn_vs_ddqn_trainlog.png"))
    plot_seed_sensitivity(runs, os.path.join(out_dir, "06_seed_sensitivity.png"))
    plot_summary_2x2(runs, baseline, os.path.join(out_dir, "07_summary_2x2.png"))
    write_summary_csv(runs, baseline, os.path.join(out_dir, "comparison_summary.csv"))

    print("\nDone.")


if __name__ == "__main__":
    main()
