"""
09c_visualize_benchmark.py — Sprint 8.5: Visualize Advanced Model Benchmark Results.

Generates final-report quality charts from Sprint 8.5 benchmark CSVs.

Outputs:
  outputs/figures/benchmark/
    rmse_heatmap_RUL.png
    rmse_heatmap_RUL_clipped.png
    r2_heatmap_RUL.png
    r2_heatmap_RUL_clipped.png
    bar_rmse_mae_RUL.png          (full, all models — appendix)
    bar_rmse_mae_RUL_clipped.png  (full, all models — appendix)
    sprint8_vs_85_improvement.png
    training_time.png
    r2_vs_rmse_RUL.png
    r2_vs_rmse_RUL_clipped.png

  outputs/figures/
    top5_rmse_mae_RUL.png         (simplified top-5 — presentation)
    top5_rmse_mae_RUL_clipped.png (simplified top-5 — presentation)

Run from the CMaps/ project root:
    python scripts/09c_visualize_benchmark.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BENCH_CSV   = "outputs/reports/advanced_model_benchmark_all_fd.csv"
SPRINT8_CSV = "outputs/reports/all_fd_cutoff_model_comparison.csv"
OUT_DIR     = "outputs/figures/benchmark"
OUT_TOP5    = "outputs/figures"

FD_ORDER    = ["FD001", "FD002", "FD003", "FD004"]
MODEL_ORDER = [
    "MeanRegressor", "LinearRegression", "Ridge", "Lasso", "ElasticNet",
    "RandomForest", "ExtraTrees", "HistGradientBoosting",
    "XGBoost", "LightGBM", "CatBoost", "SimpleEnsemble",
]

MODEL_COLORS = {
    "MeanRegressor":        "#b0b0b0",
    "LinearRegression":     "#4e79a7",
    "Ridge":                "#6a9bc3",
    "Lasso":                "#8db8d8",
    "ElasticNet":           "#aed0e8",
    "RandomForest":         "#59a14f",
    "ExtraTrees":           "#8cc97f",
    "HistGradientBoosting": "#f28e2b",
    "XGBoost":              "#e15759",
    "LightGBM":             "#76b7b2",
    "CatBoost":             "#edc948",
    "SimpleEnsemble":       "#b07aa1",
}

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor":   "#f8f8f8",
    "axes.grid":        True,
    "grid.color":       "white",
    "grid.linewidth":   1.0,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "font.family":      "sans-serif",
}

# Standard footnote added to every chart
_NOTE = (
    "Note:  RMSE & MAE — lower is better  |  R² — higher is better  |  "
    "RUL_clipped is capped at 125 cycles  |  "
    "SimpleEnsemble = average of RandomForest + HistGradientBoosting + XGBoost + LightGBM + CatBoost"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data():
    if not os.path.isfile(BENCH_CSV):
        print(f"[ERROR] Benchmark CSV not found: {BENCH_CSV}")
        print("Run first:  python scripts/09b_advanced_model_benchmark.py")
        sys.exit(1)
    df = pd.read_csv(BENCH_CSV)
    df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)
    df["fd"]    = pd.Categorical(df["fd"],    categories=FD_ORDER,    ordered=True)
    df = df.sort_values(["fd", "target", "model"]).reset_index(drop=True)
    return df


def present_models(df):
    present = set(df["model"].unique())
    return [m for m in MODEL_ORDER if m in present]


def _add_note(fig, note=_NOTE, y=-0.02):
    """Add a small footnote at the bottom of a figure."""
    fig.text(
        0.5, y, note,
        ha="center", va="top", fontsize=7, color="#555555",
        wrap=True,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0f0f0", ec="#cccccc", alpha=0.8),
    )


def savefig(fig, path):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------

def plot_heatmap(df, metric, target, cmap_direction="low_good"):
    models = [m for m in present_models(df) if m != "MeanRegressor"]
    sub    = df[df["target"] == target].copy()
    pivot  = sub.pivot_table(index="model", columns="fd", values=metric)
    pivot  = pivot.reindex(index=models, columns=FD_ORDER)

    green_red = LinearSegmentedColormap.from_list(
        "gr", ["#2ecc71", "#f9f9f9", "#e74c3c"]
    )
    cmap = green_red if cmap_direction == "low_good" else green_red.reversed()
    vmin, vmax = pivot.values.min(), pivot.values.max()

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 6.5))
        im = ax.imshow(pivot.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

        ax.set_xticks(range(len(FD_ORDER)))
        ax.set_xticklabels(FD_ORDER, fontsize=11, fontweight="bold")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models, fontsize=10)

        for i, model in enumerate(models):
            for j, fd in enumerate(FD_ORDER):
                val = pivot.loc[model, fd]
                if pd.isna(val):
                    continue
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=9, color="black", fontweight="bold")

        plt.colorbar(im, ax=ax, shrink=0.8, label=metric.replace("val_", ""))
        better_dir = "lower" if cmap_direction == "low_good" else "higher"
        metric_display = metric.replace("val_", "").upper()
        target_display = target.replace("_", " ")
        ax.set_title(
            f"Validation {metric_display} — Target: {target_display}\n"
            f"green = {better_dir} = better",
            fontsize=12, fontweight="bold", pad=12,
        )
        ax.set_xlabel("Dataset", fontsize=11)
        ax.set_ylabel("Model", fontsize=11)
        fig.tight_layout(rect=[0, 0.06, 1, 1])
        _add_note(fig, y=0.01)

    return fig


# ---------------------------------------------------------------------------
# Full ranked bar charts (appendix — all models)
# ---------------------------------------------------------------------------

def plot_ranked_bars(df, target):
    models_present = present_models(df)
    target_display = target.replace("_", " ")

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            4, 2, figsize=(15, 20),
            gridspec_kw={"wspace": 0.38, "hspace": 0.52},
        )
        fig.suptitle(
            f"Full Model Benchmark (All Models) — Target: {target_display}\n"
            f"Ranked by Validation RMSE  |  Lower = Better",
            fontsize=14, fontweight="bold", y=0.995,
        )

        for row_idx, fd in enumerate(FD_ORDER):
            sub = (
                df[(df["fd"] == fd) & (df["target"] == target)]
                .copy()
                [lambda x: x["model"].isin(models_present)]
            )
            sub = sub.sort_values("val_RMSE", ascending=True).reset_index(drop=True)
            colors = [MODEL_COLORS.get(m, "#888") for m in sub["model"]]

            for col_idx, (metric, xlabel) in enumerate([
                ("val_RMSE", "RMSE  (lower = better)"),
                ("val_MAE",  "MAE   (lower = better)"),
            ]):
                ax = axes[row_idx][col_idx]
                bars = ax.barh(range(len(sub)), sub[metric],
                               color=colors, edgecolor="white",
                               linewidth=0.5, height=0.72)
                ax.set_yticks(range(len(sub)))
                ax.set_yticklabels(sub["model"], fontsize=8.5)
                ax.set_xlabel(xlabel, fontsize=9)
                ax.set_title(f"{fd} — {metric.replace('val_', '')}",
                             fontsize=10, fontweight="bold")
                ax.invert_yaxis()

                for bar, val in zip(bars, sub[metric]):
                    ax.text(val + sub[metric].max() * 0.01,
                            bar.get_y() + bar.get_height() / 2,
                            f"{val:.2f}", va="center", fontsize=7.5)

                # Highlight best with darker border
                ax.patches[0].set_edgecolor("#1a252f")
                ax.patches[0].set_linewidth(2.2)

        legend_handles = [
            mpatches.Patch(color=MODEL_COLORS.get(m, "#888"), label=m)
            for m in models_present
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=4,
                   fontsize=8.5, bbox_to_anchor=(0.5, -0.005),
                   frameon=True, framealpha=0.9)
        fig.tight_layout(rect=[0, 0.04, 1, 0.995])
        _add_note(fig, y=0.0)

    return fig


# ---------------------------------------------------------------------------
# Top-5 simplified bar chart (presentation)
# ---------------------------------------------------------------------------

def plot_top5_bars(df, target):
    """
    Clean presentation chart: top-5 models per FD ranked by RMSE.
    Excludes MeanRegressor. Larger fonts, no clutter.
    """
    target_display = target.replace("_", " ")

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            4, 2, figsize=(14, 16),
            gridspec_kw={"wspace": 0.42, "hspace": 0.55},
        )
        fig.suptitle(
            f"Top-5 Models per Dataset — Target: {target_display}\n"
            f"Ranked by Validation RMSE  |  Lower = Better",
            fontsize=15, fontweight="bold", y=0.998,
        )

        for row_idx, fd in enumerate(FD_ORDER):
            sub = (
                df[(df["fd"] == fd) & (df["target"] == target)
                   & (df["model"] != "MeanRegressor")]
                .copy()
                .sort_values("val_RMSE", ascending=True)
                .head(5)
                .reset_index(drop=True)
            )
            colors = [MODEL_COLORS.get(m, "#888") for m in sub["model"]]

            for col_idx, (metric, xlabel) in enumerate([
                ("val_RMSE", "RMSE  (lower = better)"),
                ("val_MAE",  "MAE  (lower = better)"),
            ]):
                ax = axes[row_idx][col_idx]
                bars = ax.barh(range(len(sub)), sub[metric],
                               color=colors, edgecolor="white",
                               linewidth=0.5, height=0.6)
                ax.set_yticks(range(len(sub)))
                ax.set_yticklabels(sub["model"], fontsize=10.5)
                ax.set_xlabel(xlabel, fontsize=9.5)
                ax.set_title(f"{fd} — {metric.replace('val_', '')}",
                             fontsize=11, fontweight="bold")
                ax.invert_yaxis()

                # Value labels
                for bar, val in zip(bars, sub[metric]):
                    ax.text(val + sub[metric].max() * 0.015,
                            bar.get_y() + bar.get_height() / 2,
                            f"{val:.2f}", va="center", fontsize=9.5,
                            fontweight="bold")

                # Gold medal border on #1
                ax.patches[0].set_edgecolor("#1a252f")
                ax.patches[0].set_linewidth(2.5)

                # Rank badges
                for rank, bar in enumerate(bars):
                    label = ["1st", "2nd", "3rd", "4th", "5th"][rank]
                    ax.text(sub[metric].max() * 0.005,
                            bar.get_y() + bar.get_height() / 2,
                            label, va="center", fontsize=7.5,
                            color="white", fontweight="bold")

        # Legend
        all_models_in_top5 = []
        for fd in FD_ORDER:
            sub = (
                df[(df["fd"] == fd) & (df["target"] == target)
                   & (df["model"] != "MeanRegressor")]
                .sort_values("val_RMSE")
                .head(5)["model"].tolist()
            )
            all_models_in_top5.extend(sub)
        unique_models = [m for m in MODEL_ORDER if m in set(all_models_in_top5)]
        legend_handles = [
            mpatches.Patch(color=MODEL_COLORS.get(m, "#888"), label=m)
            for m in unique_models
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=4,
                   fontsize=9, bbox_to_anchor=(0.5, -0.002),
                   frameon=True, framealpha=0.9)
        fig.tight_layout(rect=[0, 0.04, 1, 0.998])
        _add_note(fig, y=0.0)

    return fig


# ---------------------------------------------------------------------------
# Sprint 8 vs 8.5 improvement
# ---------------------------------------------------------------------------

def plot_sprint_comparison(df):
    if not os.path.isfile(SPRINT8_CSV):
        print("  [WARN] Sprint 8 CSV not found — skipping comparison chart.")
        return None

    s8 = pd.read_csv(SPRINT8_CSV)
    s8_best = (
        s8[s8["model"] != "MeanRegressor"]
        .sort_values("val_RMSE")
        .groupby(["fd", "target"]).first().reset_index()
        [["fd", "target", "model", "val_RMSE"]]
        .rename(columns={"model": "s8_model", "val_RMSE": "s8_RMSE"})
    )
    s85_best = (
        df[df["model"] != "MeanRegressor"]
        .sort_values("val_RMSE")
        .groupby(["fd", "target"]).first().reset_index()
        [["fd", "target", "model", "val_RMSE"]]
        .rename(columns={"model": "s85_model", "val_RMSE": "s85_RMSE"})
    )
    merged = s8_best.merge(s85_best, on=["fd", "target"])
    merged["improvement"] = merged["s8_RMSE"] - merged["s85_RMSE"]
    merged["pct"]         = merged["improvement"] / merged["s8_RMSE"] * 100

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                                 gridspec_kw={"wspace": 0.4})
        for ax, target in zip(axes, ["RUL", "RUL_clipped"]):
            sub    = merged[merged["target"] == target].copy()
            colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in sub["improvement"]]
            bars   = ax.bar(sub["fd"], sub["improvement"], color=colors,
                            edgecolor="white", linewidth=0.5, width=0.5)
            ax.axhline(0, color="#555", linewidth=0.8, linestyle="--")

            for bar, (_, row) in zip(bars, sub.iterrows()):
                h = bar.get_height()
                ypos = h + max(sub["improvement"].abs()) * 0.04 if h >= 0 \
                       else h - max(sub["improvement"].abs()) * 0.12
                sign = "+" if h > 0 else ""
                ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                        f"{sign}{row['pct']:.1f}%",
                        ha="center", va="bottom", fontsize=9.5, fontweight="bold")
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_y() + h / 2,
                        row["s85_model"].replace("SimpleEnsemble", "Ensemble")
                                       .replace("HistGradientBoosting", "HGB"),
                        ha="center", va="center", fontsize=7.5,
                        color="white", fontweight="bold")

            target_display = target.replace("_", " ")
            ax.set_title(f"RMSE Improvement — Target: {target_display}",
                         fontsize=11, fontweight="bold")
            ax.set_ylabel("Sprint 8 RMSE − Sprint 8.5 RMSE\n(positive = better)",
                          fontsize=9)
            ax.set_xlabel("Dataset", fontsize=10)

        fig.suptitle("Sprint 8 → Sprint 8.5: Validation RMSE Improvement by Dataset",
                     fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout(rect=[0, 0.05, 1, 1])
        _add_note(fig, y=0.0)

    return fig


# ---------------------------------------------------------------------------
# Training time
# ---------------------------------------------------------------------------

def plot_training_time(df):
    skip = {"MeanRegressor", "SimpleEnsemble"}
    models_present = [m for m in present_models(df) if m not in skip]

    avg_time = (
        df[df["model"].isin(models_present)]
        .groupby("model")["train_time_s"].mean()
        .reindex(models_present).reset_index()
    )
    avg_time.columns = ["model", "avg_time_s"]
    colors = [MODEL_COLORS.get(m, "#888") for m in avg_time["model"]]

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(avg_time["model"], avg_time["avg_time_s"],
                      color=colors, edgecolor="white", width=0.65)
        for bar, val in zip(bars, avg_time["avg_time_s"]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.15,
                    f"{val:.1f}s", ha="center", va="bottom", fontsize=8.5)
        ax.set_xlabel("Model", fontsize=11)
        ax.set_ylabel("Avg Training Time (seconds)", fontsize=11)
        ax.set_title(
            "Average Training Time per Model\n"
            "(averaged across FD001–FD004 and both targets  |  SimpleEnsemble = 0s, uses pre-fitted models)",
            fontsize=11, fontweight="bold",
        )
        plt.xticks(rotation=30, ha="right", fontsize=9)
        fig.tight_layout(rect=[0, 0.05, 1, 1])
        _add_note(fig, y=0.0)

    return fig


# ---------------------------------------------------------------------------
# R² vs RMSE scatter
# ---------------------------------------------------------------------------

def plot_r2_vs_rmse(df, target):
    models_present = [m for m in present_models(df) if m != "MeanRegressor"]
    sub = df[(df["target"] == target) & df["model"].isin(models_present)].copy()
    avg = sub.groupby("model")[["val_RMSE", "val_R2", "val_MAE"]].mean().reset_index()
    avg = avg.sort_values("val_RMSE").reset_index(drop=True)

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 7))

        for i, row in avg.iterrows():
            color = MODEL_COLORS.get(row["model"], "#888")
            ax.scatter(row["val_RMSE"], row["val_R2"], s=180, color=color,
                       zorder=3, edgecolors="#333", linewidths=0.8)

        # Smart label offsets — alternate above/below for crowded left cluster
        rmse_range  = avg["val_RMSE"].max() - avg["val_RMSE"].min()
        cluster_thr = rmse_range * 0.08
        toggle = 1
        prev_rmse = -999
        for i, row in avg.iterrows():
            crowded = abs(row["val_RMSE"] - prev_rmse) < cluster_thr
            if crowded:
                toggle *= -1
                dy = 12 * toggle
            else:
                toggle = 1
                dy = 8
            ax.annotate(
                row["model"],
                xy=(row["val_RMSE"], row["val_R2"]),
                xytext=(8, dy), textcoords="offset points",
                fontsize=8.5, va="center",
                arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.6)
                if crowded else None,
            )
            prev_rmse = row["val_RMSE"]

        target_display = target.replace("_", " ")
        ax.set_title(
            f"R² vs RMSE — Target: {target_display}\n"
            f"(averaged across FD001–FD004  |  upper-left = best: lower RMSE & higher R²)",
            fontsize=12, fontweight="bold",
        )
        ax.set_xlabel("Avg Validation RMSE  (lower = better)", fontsize=11)
        ax.set_ylabel("Avg Validation R²  (higher = better)", fontsize=11)

        # Direction annotations
        ax.annotate("RMSE lower →  better",
                    xy=(0.98, 0.04), xycoords="axes fraction",
                    ha="right", fontsize=8.5, color="#555", style="italic")
        ax.annotate("R² higher →  better",
                    xy=(0.02, 0.98), xycoords="axes fraction",
                    ha="left", fontsize=8.5, color="#555", style="italic")

        # Star in best quadrant
        ax.annotate("★ best region", xy=(avg["val_RMSE"].min(), avg["val_R2"].max()),
                    xytext=(-30, -20), textcoords="offset points",
                    fontsize=9, color="#27ae60", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.2))

        fig.tight_layout(rect=[0, 0.06, 1, 1])
        _add_note(fig, y=0.01)

    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Sprint 8.5 — Benchmark Visualizations (polished)")
    print("=" * 60)

    os.makedirs(OUT_DIR,  exist_ok=True)
    os.makedirs(OUT_TOP5, exist_ok=True)
    df = load_data()
    print(f"  Loaded {len(df)} rows from {BENCH_CSV}\n")

    def bsave(fig, name):
        savefig(fig, os.path.join(OUT_DIR, name))

    # RMSE heatmaps
    print("  [1/6] RMSE heatmaps ...")
    for target in ["RUL", "RUL_clipped"]:
        bsave(plot_heatmap(df, "val_RMSE", target, "low_good"),
              f"rmse_heatmap_{target}.png")

    # R2 heatmaps
    print("  [2/6] R2 heatmaps ...")
    for target in ["RUL", "RUL_clipped"]:
        bsave(plot_heatmap(df, "val_R2", target, "high_good"),
              f"r2_heatmap_{target}.png")

    # Full ranked bar charts (appendix)
    print("  [3/6] Full ranked bar charts (appendix) ...")
    for target in ["RUL", "RUL_clipped"]:
        bsave(plot_ranked_bars(df, target), f"bar_rmse_mae_{target}.png")

    # Top-5 simplified bar charts (presentation)
    print("  [4/6] Top-5 simplified bar charts (presentation) ...")
    for target in ["RUL", "RUL_clipped"]:
        savefig(plot_top5_bars(df, target),
                os.path.join(OUT_TOP5, f"top5_rmse_mae_{target}.png"))

    # Sprint 8 vs 8.5 improvement
    print("  [5/6] Sprint 8 vs 8.5 comparison ...")
    fig = plot_sprint_comparison(df)
    if fig is not None:
        bsave(fig, "sprint8_vs_85_improvement.png")

    # Training time
    bsave(plot_training_time(df), "training_time.png")

    # R2 vs RMSE scatter
    print("  [6/6] R2 vs RMSE scatter ...")
    for target in ["RUL", "RUL_clipped"]:
        bsave(plot_r2_vs_rmse(df, target), f"r2_vs_rmse_{target}.png")

    print(f"\n  Done.")
    print(f"  Appendix charts  -> {OUT_DIR}/")
    print(f"  Presentation top5 -> {OUT_TOP5}/top5_rmse_mae_*.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
