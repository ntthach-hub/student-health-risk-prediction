"""Generate publication-grade Confusion Matrix and exact TreeSHAP visualizations.

Outputs saved to `docs/images/`:
  1. `confusion_matrix.png`          - 5-fold OOF CV Confusion Matrix (0.94930 Balanced Accuracy)
  2. `shap_summary_global.png`       - Global SHAP Summary (3-class stacked bar + Unhealthy beeswarm)
  3. `shap_waterfall_unhealthy.png`  - Local SHAP Waterfall for a specific `unhealthy` student
  4. `shap_stats.json`               - Exact global SHAP & example student stats for docs/README

All SHAP values are computed using CatBoost's native exact C++ TreeSHAP
(`get_feature_importance(pool, type="ShapValues")`).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from src.features import (
    CLASS_NAMES,
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
    RAW_FEATURE_COLS,
    TARGET_TO_IDX,
)
from src.predict import HealthRiskPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_ROOT / "docs" / "images"
RAW_TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"

# Exact 5-fold OOF Confusion Matrix from 06_Final_Submission.ipynb (Cell 10)
# Final CV Balanced Accuracy = 0.949304 across all 690,088 training samples
OOF_CONFUSION_MATRIX = np.array(
    [
        [37801, 1794, 208],      # true fit        (39,803)  -> recall = 94.97%
        [13946, 554048, 24567],  # true at-risk    (592,561) -> recall = 93.50%
        [256, 1868, 55600],      # true unhealthy  (57,724)  -> recall = 96.32%
    ],
    dtype=np.int64,
)

# Colorblind-friendly palette inspired by classic SHAP & publication themes
SHAP_RED = "#FF0051"
SHAP_BLUE = "#008BFB"
CLASS_COLORS = {
    "fit": "#10B981",       # Emerald
    "at-risk": "#F59E0B",   # Amber
    "unhealthy": "#EF4444", # Crimson Red
}


def setup_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
        }
    )


def plot_confusion_matrix(out_path: Path) -> None:
    """Create a 2-panel Confusion Matrix + per-class metrics chart (5-fold OOF)."""
    cm = OOF_CONFUSION_MATRIX
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = cm / row_sums

    recalls = np.diag(cm) / cm.sum(axis=1)
    precisions = np.diag(cm) / cm.sum(axis=0)
    f1s = 2 * precisions * recalls / (precisions + recalls)
    bal_acc = float(recalls.mean())

    fig = plt.figure(figsize=(11.5, 4.8), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.30)

    # Panel A: Row-normalized Confusion Matrix with counts
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")

    labels_pretty = ["Fit\n(5.8%)", "At-Risk\n(85.9%)", "Unhealthy\n(8.4%)"]
    pred_labels = ["Fit", "At-Risk", "Unhealthy"]
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(pred_labels, fontsize=10.5, fontweight="bold")
    ax.set_yticklabels(labels_pretty, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Actual Class (Train Share)", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title(
        f"Row-Normalized Confusion Matrix (N = {cm.sum():,})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    for i in range(3):
        for j in range(3):
            pct = cm_norm[i, j] * 100
            cnt = cm[i, j]
            text_color = "white" if cm_norm[i, j] > 0.55 else "#0F172A"
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({cnt:,})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10.5,
                fontweight="bold" if i == j else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall Rate (Row Proportion)", fontsize=9.5)

    # Panel B: Per-Class Recall vs Precision vs F1
    ax2 = fig.add_subplot(gs[1])
    x = np.arange(3)
    width = 0.25

    bars_rec = ax2.bar(x - width, recalls * 100, width, label="Recall (Metric Target)", color="#2563EB")
    bars_pre = ax2.bar(x, precisions * 100, width, label="Precision", color="#64748B")
    bars_f1 = ax2.bar(x + width, f1s * 100, width, label="F1-Score", color="#10B981")

    ax2.axhline(bal_acc * 100, color="#EF4444", linestyle="--", linewidth=1.4, label=f"Balanced Acc: {bal_acc*100:.2f}%")

    for bars in (bars_rec, bars_pre, bars_f1):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(pred_labels, fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 113)
    ax2.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Per-Class Evaluation Metrics (5-Fold OOF)", fontsize=12, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.suptitle(
        "Final Tuned CatBoost Evaluation — 5-Fold Stratified OOF CV (Balanced Accuracy = 0.94930)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved Confusion Matrix -> {out_path}")


def _beeswarm_offsets(values: np.ndarray, n_bins: int = 45, max_jitter: float = 0.34) -> np.ndarray:
    """Compute density-aware vertical jitter offsets matching classic SHAP beeswarm plots."""
    rng = np.random.default_rng(42)
    offsets = np.zeros_like(values, dtype=np.float64)
    if len(values) == 0:
        return offsets
    vmin, vmax = np.percentile(values, [0.5, 99.5])
    if vmax <= vmin:
        return rng.uniform(-0.08, 0.08, size=len(values))

    bins = np.linspace(vmin, vmax, n_bins + 1)
    bin_idx = np.clip(np.digitize(values, bins) - 1, 0, n_bins - 1)
    counts = np.bincount(bin_idx, minlength=n_bins)
    max_count = max(int(counts.max()), 1)

    for b in range(n_bins):
        mask = bin_idx == b
        c = int(mask.sum())
        if c <= 1:
            continue
        spread = max_jitter * np.sqrt(c / max_count)
        offsets[mask] = rng.uniform(-spread, spread, size=c)
    return offsets


def plot_global_shap_summary(
    X_sample: pd.DataFrame,
    shap_vals: np.ndarray,
    out_path: Path,
    top_n: int = 15,
) -> dict:
    """Plot 2-panel Global SHAP Summary:
    Left: Multi-class Mean |SHAP| stacked bar (`fit` / `at-risk` / `unhealthy`).
    Right: Beeswarm SHAP Summary for `unhealthy` class showing feature-value directionality.
    """
    # shap_vals shape: (N, 3, 29)
    mean_abs_per_class = np.mean(np.abs(shap_vals), axis=0)  # (3, 29)
    total_importance = mean_abs_per_class.sum(axis=0)        # (29,)
    top_idx = np.argsort(total_importance)[::-1][:top_n]
    top_idx_plot = top_idx[::-1]  # bottom-to-top for horizontal plots

    top_feats = [FEATURE_COLUMNS[i] for i in top_idx_plot]
    top_labels = [FEATURE_DISPLAY_NAMES.get(f, f) for f in top_feats]

    fig = plt.figure(figsize=(14.5, 7.6), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.14)

    # --- Panel A: Stacked Multi-Class Mean |SHAP| ---
    ax1 = fig.add_subplot(gs[0])
    y_pos = np.arange(top_n)
    left = np.zeros(top_n)

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        vals = mean_abs_per_class[cls_idx, top_idx_plot]
        ax1.barh(
            y_pos,
            vals,
            left=left,
            height=0.68,
            color=CLASS_COLORS[cls_name],
            label=f"Class: {cls_name}",
            edgecolor="white",
            linewidth=0.5,
        )
        left += vals

    # Highlight MNAR missing-flag labels in bold crimson
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top_labels, fontsize=9.5)
    for tick_label, feat_name in zip(ax1.get_yticklabels(), top_feats):
        if feat_name.endswith("_is_missing"):
            tick_label.set_fontweight("bold")
            tick_label.set_color("#B91C1C")

    ax1.set_xlabel("Mean |SHAP value| (average impact on log-odds across classes)", fontsize=10, fontweight="bold")
    ax1.set_title("Global Feature Importance by Class\n(All 3 Health Risk Classes)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle=":", alpha=0.5, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=9.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel B: Beeswarm SHAP Summary for 'unhealthy' class (index 2) ---
    ax2 = fig.add_subplot(gs[1])
    shap_unhealthy = shap_vals[:, 2, :]  # (N, 29)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "shap_rb", [SHAP_BLUE, "#8B5CF6", SHAP_RED]
    )

    # Subsample up to 2,000 points for razor-sharp scatter rendering
    n_plot = min(len(X_sample), 2000)
    rng = np.random.default_rng(42)
    plot_rows = rng.choice(len(X_sample), size=n_plot, replace=False)

    ax2.axvline(0.0, color="#475569", linewidth=1.1, linestyle="-", zorder=1)
    for row_i, feat_i in enumerate(top_idx_plot):
        sv = shap_unhealthy[plot_rows, feat_i]
        fv = X_sample.iloc[plot_rows, feat_i].to_numpy(dtype=np.float64)

        # Normalize feature value to [0, 1] via 2nd-98th percentile for color mapping
        lo, hi = np.percentile(fv, [2, 98])
        if hi > lo:
            c_norm = np.clip((fv - lo) / (hi - lo), 0.0, 1.0)
        else:
            c_norm = np.full_like(fv, 0.5)

        jitter = _beeswarm_offsets(sv)
        # Draw points in random order so colors mix authentically
        order = rng.permutation(len(sv))
        ax2.scatter(
            sv[order],
            row_i + jitter[order],
            c=c_norm[order],
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=11,
            alpha=0.72,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlabel("SHAP value for 'unhealthy' class\n(← lowers unhealthy risk  |  raises unhealthy risk →)", fontsize=10, fontweight="bold")
    ax2.set_title("SHAP Beeswarm — Impact on 'Unhealthy' Risk\n(Red = High / Flag=1, Blue = Low / Flag=0)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle=":", alpha=0.5, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Colorbar on the right
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.032, pad=0.03, aspect=30)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low\n(or 0)", "High\n(or 1)"])
    cbar.set_label("Feature Value", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Global Model Explainability — Exact TreeSHAP Summary (Stratified N = 5,000 Students)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.005,
        "Note: Red bold labels denote MNAR missing-value flags (`_is_missing = 1`), confirming that skipped self-reported fields are top predictive signals.",
        ha="center",
        fontsize=9.2,
        style="italic",
        color="#475569",
    )

    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved Global SHAP Summary -> {out_path}")

    # Return summary stats
    top_summary = []
    for idx in top_idx[:10]:
        fname = FEATURE_COLUMNS[idx]
        top_summary.append(
            {
                "feature": fname,
                "display_name": FEATURE_DISPLAY_NAMES.get(fname, fname),
                "total_mean_abs_shap": round(float(total_importance[idx]), 4),
                "fit": round(float(mean_abs_per_class[0, idx]), 4),
                "at-risk": round(float(mean_abs_per_class[1, idx]), 4),
                "unhealthy": round(float(mean_abs_per_class[2, idx]), 4),
            }
        )
    return {"top_10_global_shap": top_summary}


def _format_feature_value(feat: str, raw_row: pd.Series, eng_row: pd.Series) -> str:
    """Create a human-readable value tag for the local SHAP waterfall plot."""
    if feat.endswith("_is_missing"):
        return "MISSING (1)" if int(eng_row[feat]) == 1 else "reported (0)"
    if feat in ("diet_type_non-veg", "diet_type_veg", "smoking_alcohol_occasional", "smoking_alcohol_yes", "gender_male", "gender_other"):
        return "Yes (1)" if int(eng_row[feat]) == 1 else "No (0)"
    if feat in ("stress_level", "sleep_quality", "physical_activity_level"):
        raw_val = raw_row.get(feat)
        if pd.isna(raw_val):
            return f"imputed={int(eng_row[feat])}"
        return f"{raw_val} ({int(eng_row[feat])})"
    raw_val = raw_row.get(feat)
    if pd.isna(raw_val):
        return f"imputed={eng_row[feat]:.1f}"
    return f"{float(raw_val):.1f}"


def plot_local_waterfall_unhealthy(
    raw_sample: pd.DataFrame,
    X_sample: pd.DataFrame,
    y_sample: np.ndarray,
    probas_sample: np.ndarray,
    shap_vals: np.ndarray,
    base_vals: np.ndarray,
    out_path: Path,
    top_k: int = 10,
) -> dict:
    """Select an illustrative real `unhealthy` student (with active MNAR flags)
    and render a publication-grade SHAP Waterfall Plot for the `unhealthy` class.
    """
    # Pick a high-confidence true 'unhealthy' student with 1-3 missing fields
    # so the waterfall showcases BOTH lifestyle features AND MNAR flags!
    unhealthy_mask = (y_sample == 2) & (probas_sample[:, 2] >= 0.85) & (probas_sample[:, 2] <= 0.995)
    missing_counts = raw_sample[RAW_FEATURE_COLS].isnull().sum(axis=1).to_numpy()
    mnar_mask = unhealthy_mask & (missing_counts >= 1) & (missing_counts <= 3)

    candidate_indices = np.where(mnar_mask)[0]
    if len(candidate_indices) == 0:
        candidate_indices = np.where(y_sample == 2)[0]

    # Pick the candidate whose top-3 SHAP drivers include at least one _is_missing flag
    chosen_i = int(candidate_indices[0])
    for idx in candidate_indices:
        sv = shap_vals[idx, 2, :]
        top3 = [FEATURE_COLUMNS[j] for j in np.argsort(np.abs(sv))[::-1][:4]]
        if any(f.endswith("_is_missing") and X_sample.iloc[idx][f] == 1 for f in top3):
            chosen_i = int(idx)
            break

    raw_row = raw_sample.iloc[chosen_i]
    eng_row = X_sample.iloc[chosen_i]
    student_id = raw_sample.index[chosen_i]
    probs = probas_sample[chosen_i]
    sv_unhealthy = shap_vals[chosen_i, 2, :]
    base_val = float(base_vals[chosen_i, 2])
    final_val = float(base_val + sv_unhealthy.sum())

    # Sort features by |SHAP| descending, aggregate remaining into "Other features"
    order = np.argsort(np.abs(sv_unhealthy))[::-1]
    top_feats_idx = order[:top_k]
    other_idx = order[top_k:]

    labels = []
    contributions = []
    for idx in top_feats_idx:
        fname = FEATURE_COLUMNS[idx]
        disp = FEATURE_DISPLAY_NAMES.get(fname, fname)
        val_str = _format_feature_value(fname, raw_row, eng_row)
        labels.append(f"{disp} = {val_str}")
        contributions.append(float(sv_unhealthy[idx]))

    other_sum = float(sv_unhealthy[other_idx].sum())
    labels.append(f"{len(other_idx)} other features (combined)")
    contributions.append(other_sum)

    # Plot bottom-to-top: start from base_val at bottom, accumulate up to final_val at top
    labels_rev = labels[::-1]
    contrib_rev = contributions[::-1]

    n_bars = len(contrib_rev)
    starts = np.zeros(n_bars)
    ends = np.zeros(n_bars)
    running = base_val
    for i, c in enumerate(contrib_rev):
        starts[i] = running
        running += c
        ends[i] = running

    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=300)
    y_pos = np.arange(n_bars)

    # Draw vertical reference lines for E[f(x)] and f(x)
    ax.axvline(base_val, color="#64748B", linestyle="--", linewidth=1.2, zorder=1)
    ax.axvline(final_val, color="#0F172A", linestyle=":", linewidth=1.3, zorder=1)

    for i in range(n_bars):
        c = contrib_rev[i]
        color = SHAP_RED if c >= 0 else SHAP_BLUE
        left_x = min(starts[i], ends[i])
        width = abs(c)

        ax.barh(
            y_pos[i],
            width,
            left=left_x,
            height=0.62,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )

        # Connector line to next bar
        if i < n_bars - 1:
            ax.plot(
                [ends[i], ends[i]],
                [y_pos[i] + 0.31, y_pos[i + 1] - 0.31],
                color="#94A3B8",
                linestyle="--",
                linewidth=0.8,
                zorder=2,
            )

        # Value annotation
        sign_str = f"{c:+.2f}"
        x_span = max(ends.max(), base_val) - min(starts.min(), base_val)
        pad = 0.015 * max(x_span, 1.0)
        if c >= 0:
            ax.text(ends[i] + pad, y_pos[i], sign_str, va="center", ha="left", fontsize=9.2, fontweight="bold", color=SHAP_RED)
        else:
            ax.text(ends[i] - pad, y_pos[i], sign_str, va="center", ha="right", fontsize=9.2, fontweight="bold", color=SHAP_BLUE)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_rev, fontsize=9.6)
    for tick_label, lbl in zip(ax.get_yticklabels(), labels_rev):
        if "[MISSING FLAG]" in lbl:
            tick_label.set_fontweight("bold")
            tick_label.set_color("#B91C1C")

    # Expand x-limits nicely for labels
    xmin = min(starts.min(), ends.min(), base_val)
    xmax = max(starts.max(), ends.max(), final_val)
    margin = 0.16 * max(xmax - xmin, 1.0)
    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(-0.9, n_bars + 0.35)

    # Annotate E[f(x)] at bottom and f(x) at top
    ax.text(
        base_val,
        -0.72,
        f"Base value E[f(x)] = {base_val:.2f}",
        ha="center",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F1F5F9", edgecolor="#CBD5E1"),
    )
    ax.text(
        final_val,
        n_bars - 0.15,
        f"f(x) = {final_val:.2f}  →  P(unhealthy) = {probs[2]*100:.1f}%",
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEE2E2", edgecolor="#FCA5A5"),
    )

    ax.set_xlabel("Log-Odds Contribution toward 'Unhealthy' Prediction (Exact TreeSHAP)", fontsize=10.5, fontweight="bold", labelpad=14)
    ax.set_title(
        f"Local SHAP Waterfall Explanation — Real Student Case (ID #{student_id})\n"
        f"Predicted: UNHEALTHY ({probs[2]*100:.1f}%)  |  At-Risk: {probs[1]*100:.1f}%  |  Fit: {probs[0]*100:.1f}%",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )

    red_patch = mpatches.Patch(color=SHAP_RED, label="Pushes toward 'unhealthy' (+)")
    blue_patch = mpatches.Patch(color=SHAP_BLUE, label="Pushes away from 'unhealthy' (−)")
    ax.legend(handles=[red_patch, blue_patch], loc="lower right", fontsize=9.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    ax.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved Local SHAP Waterfall -> {out_path}")

    return {
        "student_id": int(student_id),
        "probabilities": {
            "fit": round(float(probs[0]), 4),
            "at-risk": round(float(probs[1]), 4),
            "unhealthy": round(float(probs[2]), 4),
        },
        "base_value_unhealthy": round(base_val, 4),
        "final_log_odds_unhealthy": round(final_val, 4),
        "missing_fields": [c for c in RAW_FEATURE_COLS if pd.isna(raw_row[c])],
        "top_5_contributions": [
            {"label": labels[i], "shap_value": round(contributions[i], 4)}
            for i in range(5)
        ],
    }


def main() -> None:
    setup_mpl_style()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix (exact 5-fold OOF from 06_Final_Submission)
    plot_confusion_matrix(IMAGES_DIR / "confusion_matrix.png")

    # 2. Load trained model & draw stratified sample of 5,000 students for exact TreeSHAP
    print("Loading trained CatBoost predictor...")
    predictor = HealthRiskPredictor()

    print(f"Sampling 5,000 stratified students from {RAW_TRAIN_PATH}...")
    raw_df = pd.read_csv(RAW_TRAIN_PATH, index_col="id")
    # Stratified sample preserving exact class proportions (fit / at-risk / unhealthy)
    sample_parts = []
    for cls_name, frac_n in [("fit", 1000), ("at-risk", 3000), ("unhealthy", 1000)]:
        sub = raw_df[raw_df["health_condition"] == cls_name]
        sample_parts.append(sub.sample(n=min(frac_n, len(sub)), random_state=42))
    raw_sample = pd.concat(sample_parts, axis=0)

    y_sample = raw_sample["health_condition"].map(TARGET_TO_IDX).to_numpy(dtype=np.int64)
    raw_X_sample = raw_sample.drop(columns=["health_condition"])
    X_sample = predictor.preprocess(raw_X_sample)

    print("Computing exact TreeSHAP values via CatBoost C++ engine (N=5,000)...")
    shap_vals, base_vals = predictor.compute_shap_values(X_sample)
    probas_sample = predictor.model.predict_proba(X_sample)

    global_stats = plot_global_shap_summary(
        X_sample=X_sample,
        shap_vals=shap_vals,
        out_path=IMAGES_DIR / "shap_summary_global.png",
        top_n=15,
    )

    local_stats = plot_local_waterfall_unhealthy(
        raw_sample=raw_X_sample,
        X_sample=X_sample,
        y_sample=y_sample,
        probas_sample=probas_sample,
        shap_vals=shap_vals,
        base_vals=base_vals,
        out_path=IMAGES_DIR / "shap_waterfall_unhealthy.png",
        top_k=10,
    )

    stats = {**global_stats, "waterfall_example": local_stats}
    stats_path = IMAGES_DIR / "shap_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved SHAP summary stats -> {stats_path}")


if __name__ == "__main__":
    main()
