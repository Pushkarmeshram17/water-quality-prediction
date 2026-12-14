"""Chart generation utilities for Water Quality Prediction and Analysis.

Uses Matplotlib/Seaborn when installed, with a built-in high-resolution
OpenCV + NumPy renderer fallback so all project charts render reliably in
environments without Matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np
import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# Palette (BGR for OpenCV)
BG_COLOR = (255, 255, 255)
PANEL_BG = (250, 251, 253)
GRID_COLOR = (228, 232, 238)
AXIS_COLOR = (90, 98, 110)
TEXT_DARK = (33, 37, 41)
TEXT_MUTED = (108, 117, 125)
BLUE_BGR = (180, 119, 31)      # #1f77b4
TEAL_BGR = (158, 158, 28)      # #1c9e9e
CORAL_BGR = (79, 102, 224)     # #e0664f
AMBER_BGR = (40, 158, 240)     # #f09e28
PURPLE_BGR = (176, 95, 130)    # #825fb0
GREEN_BGR = (92, 168, 62)      # #3ea85c
FONT = cv2.FONT_HERSHEY_SIMPLEX


def show_chart(image_path: str | Path) -> str:
    """Display a saved PNG chart in IPython/Jupyter if available, else log path."""
    path = Path(image_path)
    try:
        from IPython.display import Image, display  # type: ignore

        display(Image(filename=str(path)))
    except ImportError:
        pass
    msg = f"[CHART_IMAGE:{path.as_posix()}]"
    print(f"Saved chart -> {path.as_posix()}")
    return msg


def _put_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.55,
    color: tuple[int, int, int] = TEXT_DARK,
    thickness: int = 1,
    align: str = "left",
    v_align: str = "baseline",
) -> None:
    """Draw anti-aliased text with horizontal and vertical alignment."""
    (w, h), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = org
    if align == "center":
        x -= w // 2
    elif align == "right":
        x -= w
    if v_align == "center":
        y += h // 2
    elif v_align == "top":
        y += h
    cv2.putText(img, text, (int(x), int(y)), FONT, scale, color, thickness, cv2.LINE_AA)


def _format_num(val: float) -> str:
    """Format tick numbers compactly for axis labels."""
    abs_v = abs(val)
    if abs_v >= 10000:
        return f"{val / 1000:.0f}k"
    if abs_v >= 1000:
        return f"{val / 1000:.1f}k"
    if abs_v >= 100:
        return f"{val:.0f}"
    if abs_v >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


def _draw_header(img: np.ndarray, title: str, subtitle: str = "") -> None:
    """Render standardized figure title and subtitle."""
    h, w = img.shape[:2]
    _put_text(img, title, (w // 2, 42), scale=0.95, color=TEXT_DARK, thickness=2, align="center")
    if subtitle:
        _put_text(img, subtitle, (w // 2, 72), scale=0.55, color=TEXT_MUTED, thickness=1, align="center")


def _blend_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """Linearly interpolate two BGR colors for t in [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(round(c1[i] * (1.0 - t) + c2[i] * t)) for i in range(3))


def _diverging_color(val: float) -> tuple[int, int, int]:
    """Map correlation in [-1, 1] to coolwarm-style BGR."""
    low = (180, 95, 50)
    mid = (248, 249, 250)
    high = (65, 72, 195)
    if val < 0:
        return _blend_color(mid, low, -val)
    return _blend_color(mid, high, val)


def _sequential_blue(t: float) -> tuple[int, int, int]:
    """Map normalized value in [0, 1] to clean white-to-navy BGR."""
    return _blend_color((245, 248, 252), (168, 92, 32), t)


def plot_class_balance_and_missing(df: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot target class balance and missing values per column."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    counts = df["Potability"].value_counts().sort_index()
    total = len(df)
    missing = df.isna().sum()
    missing_nz = missing[missing > 0].sort_values(ascending=False)

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        sns.barplot(
            x=["Non-Potable (0)", "Potable (1)"],
            y=[counts.get(0, 0), counts.get(1, 0)],
            palette=["#e0664f", "#1c9e9e"],
            ax=axes[0],
        )
        axes[0].set_title("Target Class Balance (Potability)", fontsize=13, fontweight="bold")
        axes[0].set_ylabel("Sample Count")
        for idx, val in enumerate([counts.get(0, 0), counts.get(1, 0)]):
            axes[0].text(idx, val + 25, f"{val:,} ({val / total * 100:.2f}%)", ha="center", fontweight="bold")
        axes[0].set_ylim(0, max(counts.values) * 1.18)

        bars = axes[1].barh(missing_nz.index, missing_nz.values, color="#1f77b4")
        axes[1].set_title("Missing Values by Column", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Missing Count")
        for bar, val in zip(bars, missing_nz.values):
            axes[1].text(val + 12, bar.get_y() + bar.get_height() / 2, f"{int(val)} ({val / total * 100:.2f}%)", va="center")
        axes[1].set_xlim(0, max(missing_nz.values) * 1.32)

        plt.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    img = np.full((620, 1400, 3), BG_COLOR, dtype=np.uint8)
    _draw_header(img, "Dataset Overview: Class Balance & Missing Values", f"Total Samples: {total:,} | Complete Features: 6 of 9")

    # Left panel: Class balance
    lx0, ly0, lx1, ly1 = 90, 140, 620, 540
    cv2.rectangle(img, (lx0, ly0), (lx1, ly1), PANEL_BG, -1)
    cv2.rectangle(img, (lx0, ly0), (lx1, ly1), GRID_COLOR, 1)
    _put_text(img, "Target Class Distribution", ((lx0 + lx1) // 2, ly0 - 15), scale=0.68, thickness=2, align="center")

    max_c = int(max(counts.get(0, 0), counts.get(1, 0)) * 1.2)
    for frac in (0.25, 0.5, 0.75, 1.0):
        gy = int(ly1 - frac * (ly1 - ly0 - 20))
        cv2.line(img, (lx0, gy), (lx1, gy), GRID_COLOR, 1)
        _put_text(img, f"{int(max_c * frac):,}", (lx0 - 10, gy), scale=0.45, color=TEXT_MUTED, align="right", v_align="center")

    cls_items = [("Non-Potable (0)", int(counts.get(0, 0)), CORAL_BGR), ("Potable (1)", int(counts.get(1, 0)), TEAL_BGR)]
    bar_w = 110
    centers = [lx0 + 165, lx0 + 365]
    for (label, val, col), cx in zip(cls_items, centers):
        bh = int((val / max_c) * (ly1 - ly0 - 20))
        cv2.rectangle(img, (cx - bar_w // 2, ly1 - bh), (cx + bar_w // 2, ly1), col, -1)
        _put_text(img, f"{val:,} ({val / total * 100:.1f}%)", (cx, ly1 - bh - 12), scale=0.52, thickness=2, align="center")
        _put_text(img, label, (cx, ly1 + 28), scale=0.52, align="center")

    # Right panel: Missing values
    rx0, ry0, rx1, ry1 = 790, 140, 1330, 540
    cv2.rectangle(img, (rx0, ry0), (rx1, ry1), PANEL_BG, -1)
    cv2.rectangle(img, (rx0, ry0), (rx1, ry1), GRID_COLOR, 1)
    _put_text(img, "Missing Values by Feature", ((rx0 + rx1) // 2, ry0 - 15), scale=0.68, thickness=2, align="center")

    max_m = max(int(missing_nz.max() * 1.35), 100)
    for frac in (0.25, 0.5, 0.75, 1.0):
        gx = int(rx0 + frac * (rx1 - rx0 - 20))
        cv2.line(img, (gx, ry0), (gx, ry1), GRID_COLOR, 1)
        _put_text(img, f"{int(max_m * frac)}", (gx, ry1 + 24), scale=0.45, color=TEXT_MUTED, align="center")

    n_bars = len(missing_nz)
    slot_h = (ry1 - ry0) // max(n_bars, 1)
    for idx, (col_name, val) in enumerate(missing_nz.items()):
        cy = ry0 + int((idx + 0.5) * slot_h)
        bh = min(54, slot_h // 2)
        bw = int((val / max_m) * (rx1 - rx0 - 20))
        cv2.rectangle(img, (rx0, cy - bh // 2), (rx0 + bw, cy + bh // 2), BLUE_BGR, -1)
        _put_text(img, str(col_name), (rx0 - 12, cy), scale=0.5, align="right", v_align="center")
        _put_text(img, f"{int(val)} ({val / total * 100:.1f}%)", (rx0 + bw + 10, cy), scale=0.48, thickness=2, v_align="center")

    _put_text(img, "Note: Remaining 6 features + Potability have 0 missing values.", (rx0, ry1 + 52), scale=0.46, color=TEXT_MUTED)
    cv2.imwrite(str(out), img)
    return out


def plot_feature_distributions(df: pd.DataFrame, features: Sequence[str], out_path: str | Path) -> Path:
    """Plot 3x3 grid of feature histograms split by Potability."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(3, 3, figsize=(15, 11))
        for ax, col in zip(axes.flat, features):
            for label, color, name in [(0, "#e0664f", "Non-Potable (0)"), (1, "#1c9e9e", "Potable (1)")]:
                vals = df.loc[df["Potability"] == label, col].dropna()
                ax.hist(vals, bins=25, density=True, alpha=0.45, color=color, label=name)
            ax.set_title(col, fontweight="bold")
            ax.legend(fontsize=8)
        fig.suptitle("Feature Distributions by Potability", fontsize=15, fontweight="bold", y=1.01)
        plt.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    img = np.full((1020, 1560, 3), BG_COLOR, dtype=np.uint8)
    _draw_header(img, "Feature Distributions by Potability", "Normalized histograms: Coral = Non-Potable (0), Teal = Potable (1)")

    cols_grid = 3
    pw, ph = 450, 240
    gap_x, gap_y = 45, 55
    start_x, start_y = 75, 125

    for idx, feat in enumerate(features[:9]):
        r, c = divmod(idx, cols_grid)
        x0 = start_x + c * (pw + gap_x)
        y0 = start_y + r * (ph + gap_y)
        x1, y1 = x0 + pw, y0 + ph

        cv2.rectangle(img, (x0, y0), (x1, y1), PANEL_BG, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), GRID_COLOR, 1)
        _put_text(img, feat, ((x0 + x1) // 2, y0 - 10), scale=0.6, thickness=2, align="center")

        vals_all = df[feat].dropna().to_numpy()
        vmin, vmax = float(np.min(vals_all)), float(np.max(vals_all))
        bins = np.linspace(vmin, vmax, 23)
        h0, _ = np.histogram(df.loc[df["Potability"] == 0, feat].dropna().to_numpy(), bins=bins, density=True)
        h1, _ = np.histogram(df.loc[df["Potability"] == 1, feat].dropna().to_numpy(), bins=bins, density=True)
        hmax = max(float(h0.max()), float(h1.max()), 1e-9) * 1.12

        overlay = img.copy()
        n_b = len(h0)
        bw = pw / n_b
        for b in range(n_b):
            bx0 = int(x0 + b * bw) + 1
            bx1 = int(x0 + (b + 1) * bw) - 1
            by0 = int(y1 - (h0[b] / hmax) * (ph - 15))
            by1 = int(y1 - (h1[b] / hmax) * (ph - 15))
            cv2.rectangle(overlay, (bx0, by0), (bx1, y1), CORAL_BGR, -1)
            cv2.rectangle(overlay, (bx0, by1), (bx1, y1), TEAL_BGR, -1)
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

        # Outlines for clarity
        for b in range(n_b):
            bx0 = int(x0 + b * bw) + 1
            bx1 = int(x0 + (b + 1) * bw) - 1
            by0 = int(y1 - (h0[b] / hmax) * (ph - 15))
            by1 = int(y1 - (h1[b] / hmax) * (ph - 15))
            cv2.rectangle(img, (bx0, by0), (bx1, y1), CORAL_BGR, 1)
            cv2.rectangle(img, (bx0, by1), (bx1, y1), TEAL_BGR, 1)

        # X ticks
        for frac in (0.0, 0.5, 1.0):
            tx = int(x0 + frac * pw)
            tv = vmin + frac * (vmax - vmin)
            _put_text(img, _format_num(tv), (tx, y1 + 18), scale=0.4, color=TEXT_MUTED, align="center")

    # Legend at bottom
    cv2.rectangle(img, (540, 978), (562, 996), CORAL_BGR, -1)
    _put_text(img, "Non-Potable (0)", (572, 993), scale=0.52)
    cv2.rectangle(img, (790, 978), (812, 996), TEAL_BGR, -1)
    _put_text(img, "Potable (1)", (822, 993), scale=0.52)

    cv2.imwrite(str(out), img)
    return out


def plot_feature_boxplots(df: pd.DataFrame, features: Sequence[str], out_path: str | Path) -> Path:
    """Plot 3x3 side-by-side boxplots comparing features across Potability classes."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(3, 3, figsize=(15, 11))
        for ax, col in zip(axes.flat, features):
            sns.boxplot(data=df, x="Potability", y=col, palette=["#e0664f", "#1c9e9e"], ax=ax)
            ax.set_title(col, fontweight="bold")
            ax.set_xticklabels(["Non-Potable (0)", "Potable (1)"])
        fig.suptitle("Feature Boxplots by Potability", fontsize=15, fontweight="bold", y=1.01)
        plt.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    img = np.full((1020, 1560, 3), BG_COLOR, dtype=np.uint8)
    _draw_header(img, "Feature Boxplots by Potability", "Comparing median, interquartile range (IQR), and 1.5x IQR whiskers across classes")

    pw, ph = 420, 235
    gap_x, gap_y = 75, 60
    start_x, start_y = 95, 125

    for idx, feat in enumerate(features[:9]):
        r, c = divmod(idx, 3)
        x0 = start_x + c * (pw + gap_x)
        y0 = start_y + r * (ph + gap_y)
        x1, y1 = x0 + pw, y0 + ph

        cv2.rectangle(img, (x0, y0), (x1, y1), PANEL_BG, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), GRID_COLOR, 1)
        _put_text(img, feat, ((x0 + x1) // 2, y0 - 10), scale=0.6, thickness=2, align="center")

        all_vals = df[feat].dropna().to_numpy()
        vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
        span = max(vmax - vmin, 1e-9)

        def to_y(v: float) -> int:
            return int(y1 - 12 - ((v - vmin) / span) * (ph - 24))

        for frac in (0.0, 0.5, 1.0):
            tv = vmin + frac * span
            ty = to_y(tv)
            cv2.line(img, (x0, ty), (x1, ty), GRID_COLOR, 1)
            _put_text(img, _format_num(tv), (x0 - 8, ty), scale=0.39, color=TEXT_MUTED, align="right", v_align="center")

        for cls_idx, (label, col, cx) in enumerate([(0, CORAL_BGR, x0 + 135), (1, TEAL_BGR, x0 + 285)]):
            vals = df.loc[df["Potability"] == cls_idx, feat].dropna().to_numpy()
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            iqr = q3 - q1
            w_low = max(float(vals.min()), float(q1 - 1.5 * iqr))
            w_high = min(float(vals.max()), float(q3 + 1.5 * iqr))

            y_q1, y_med, y_q3 = to_y(q1), to_y(med), to_y(q3)
            y_wl, y_wh = to_y(w_low), to_y(w_high)

            cv2.line(img, (cx, y_wh), (cx, y_q3), AXIS_COLOR, 2)
            cv2.line(img, (cx, y_q1), (cx, y_wl), AXIS_COLOR, 2)
            cv2.line(img, (cx - 22, y_wh), (cx + 22, y_wh), AXIS_COLOR, 2)
            cv2.line(img, (cx - 22, y_wl), (cx + 22, y_wl), AXIS_COLOR, 2)

            cv2.rectangle(img, (cx - 42, y_q3), (cx + 42, y_q1), col, -1)
            cv2.rectangle(img, (cx - 42, y_q3), (cx + 42, y_q1), AXIS_COLOR, 1)
            cv2.line(img, (cx - 42, y_med), (cx + 42, y_med), TEXT_DARK, 2)
            _put_text(img, f"{'Non-Pot (0)' if label == 0 else 'Potable (1)'}", (cx, y1 + 20), scale=0.42, align="center")

    cv2.imwrite(str(out), img)
    return out


def plot_correlation_heatmap(df: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot annotated Pearson correlation matrix across all features and target."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    corr = df.corr(numeric_only=True)
    cols = list(corr.columns)

    if HAS_MATPLOTLIB:
        fig, ax = plt.subplots(figsize=(10.5, 8.5))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax)
        ax.set_title("Correlation Matrix Heatmap (Features & Potability)", fontsize=14, fontweight="bold")
        plt.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    n = len(cols)
    cell = 68
    left_pad, top_pad = 220, 120
    width = left_pad + n * cell + 140
    height = top_pad + n * cell + 140
    img = np.full((height, width, 3), BG_COLOR, dtype=np.uint8)
    _draw_header(img, "Pearson Correlation Matrix Heatmap", "Linear relationships across water measurements and Potability")

    for r in range(n):
        _put_text(img, cols[r], (left_pad - 12, top_pad + r * cell + cell // 2), scale=0.48, align="right", v_align="center")
        for c in range(n):
            val = float(corr.iloc[r, c])
            x0, y0 = left_pad + c * cell, top_pad + r * cell
            bg = _diverging_color(val)
            cv2.rectangle(img, (x0, y0), (x0 + cell, y0 + cell), bg, -1)
            cv2.rectangle(img, (x0, y0), (x0 + cell, y0 + cell), (255, 255, 255), 1)
            txt_col = (255, 255, 255) if abs(val) > 0.55 else TEXT_DARK
            _put_text(img, f"{val:.2f}", (x0 + cell // 2, y0 + cell // 2), scale=0.44, color=txt_col, thickness=1, align="center", v_align="center")

    for c, col_name in enumerate(cols):
        cx = left_pad + c * cell + cell // 2
        short = col_name[:11]
        _put_text(img, short, (cx, top_pad + n * cell + 24 + (c % 2) * 20), scale=0.42, align="center")

    # Colorbar legend
    cb_x0, cb_y0, cb_w, cb_h = left_pad + n * cell + 35, top_pad, 24, n * cell
    for dy in range(cb_h):
        v = 1.0 - 2.0 * (dy / max(cb_h - 1, 1))
        cv2.line(img, (cb_x0, cb_y0 + dy), (cb_x0 + cb_w, cb_y0 + dy), _diverging_color(v), 1)
    cv2.rectangle(img, (cb_x0, cb_y0), (cb_x0 + cb_w, cb_y0 + cb_h), AXIS_COLOR, 1)
    for val, y in [(1.0, cb_y0), (0.0, cb_y0 + cb_h // 2), (-1.0, cb_y0 + cb_h)]:
        _put_text(img, f"{val:+.1f}", (cb_x0 + cb_w + 8, y), scale=0.44, v_align="center")

    cv2.imwrite(str(out), img)
    return out


def plot_model_comparison(results_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot grouped bar chart comparing model Accuracy, Precision, Recall, F1, ROC-AUC."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    if HAS_MATPLOTLIB:
        melted = results_df.melt(id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score")
        fig, ax = plt.subplots(figsize=(13, 6))
        sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax)
        ax.set_ylim(0, 1.0)
        ax.set_title("Model Performance Comparison on Held-Out Test Set", fontsize=14, fontweight="bold")
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    img = np.full((720, 1520, 3), BG_COLOR, dtype=np.uint8)
    _draw_header(img, "Model Comparison on Held-Out Test Set", "Metrics evaluated on stratified 20% test split (656 samples)")

    x0, y0, x1, y1 = 100, 145, 1450, 565
    cv2.rectangle(img, (x0, y0), (x1, y1), PANEL_BG, -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), GRID_COLOR, 1)

    for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gy = int(y1 - v * (y1 - y0 - 20))
        cv2.line(img, (x0, gy), (x1, gy), GRID_COLOR, 1)
        _put_text(img, f"{v:.1f}", (x0 - 12, gy), scale=0.45, color=TEXT_MUTED, align="right", v_align="center")

    colors = [BLUE_BGR, TEAL_BGR, CORAL_BGR, AMBER_BGR, PURPLE_BGR]
    n_models = len(results_df)
    group_w = (x1 - x0 - 40) / max(n_models, 1)
    bar_w = int(min(36, (group_w * 0.78) / len(metrics)))

    for idx, row in results_df.reset_index(drop=True).iterrows():
        gx_center = x0 + 20 + (idx + 0.5) * group_w
        start_bx = gx_center - (len(metrics) * bar_w) / 2
        for m_idx, metric in enumerate(metrics):
            val = float(row[metric])
            bx0 = int(start_bx + m_idx * bar_w) + 2
            bx1 = int(bx0 + bar_w - 4)
            bh = int(val * (y1 - y0 - 20))
            cv2.rectangle(img, (bx0, y1 - bh), (bx1, y1), colors[m_idx], -1)
            _put_text(img, f"{val:.2f}", ((bx0 + bx1) // 2, y1 - bh - 7), scale=0.35, color=TEXT_DARK, align="center")
        _put_text(img, str(row["Model"]), (int(gx_center), y1 + 28), scale=0.47, thickness=1, align="center")

    # Legend
    lx = 260
    for m_idx, metric in enumerate(metrics):
        cv2.rectangle(img, (lx, 642), (lx + 20, 660), colors[m_idx], -1)
        _put_text(img, metric, (lx + 28, 657), scale=0.5)
        lx += 210

    cv2.imwrite(str(out), img)
    return out


def plot_confusion_matrices(cms: Mapping[str, np.ndarray], out_path: str | Path) -> Path:
    """Plot confusion matrix heatmaps for all evaluated models."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    items = list(cms.items())

    if HAS_MATPLOTLIB:
        cols = min(len(items), 3)
        rows = int(np.ceil(len(items) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.3 * rows))
        axes_list = np.atleast_1d(axes).ravel()
        for ax, (name, cm) in zip(axes_list, items):
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
            ax.set_title(name, fontweight="bold")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticklabels(["Non-Potable (0)", "Potable (1)"])
            ax.set_yticklabels(["Non-Potable (0)", "Potable (1)"])
        for ax in axes_list[len(items):]:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    cols = 3 if len(items) > 4 else 2
    rows = int(np.ceil(len(items) / cols))
    cell = 115
    panel_w, panel_h = 340, 310
    width = 120 + cols * (panel_w + 50)
    height = 140 + rows * (panel_h + 45)
    img = np.full((height, width, 3), BG_COLOR, dtype=np.uint8)
    _draw_header(img, "Confusion Matrices on Held-Out Test Set", "Rows = Actual Label | Columns = Predicted Label (400 Non-Potable, 256 Potable)")

    for idx, (name, cm) in enumerate(items):
        r, c = divmod(idx, cols)
        px0 = 95 + c * (panel_w + 50)
        py0 = 135 + r * (panel_h + 45)
        mx0, my0 = px0 + 80, py0 + 40

        _put_text(img, name, (mx0 + cell, py0 + 18), scale=0.55, thickness=2, align="center")
        cmax = max(int(cm.max()), 1)
        row_sums = cm.sum(axis=1, keepdims=True)
        for mr in range(2):
            for mc in range(2):
                val = int(cm[mr, mc])
                pct = val / max(int(row_sums[mr, 0]), 1) * 100
                x0, y0 = mx0 + mc * cell, my0 + mr * cell
                bg = _sequential_blue(val / cmax)
                cv2.rectangle(img, (x0, y0), (x0 + cell, y0 + cell), bg, -1)
                cv2.rectangle(img, (x0, y0), (x0 + cell, y0 + cell), (255, 255, 255), 2)
                tcol = (255, 255, 255) if (val / cmax) > 0.52 else TEXT_DARK
                _put_text(img, f"{val}", (x0 + cell // 2, y0 + cell // 2 - 10), scale=0.68, color=tcol, thickness=2, align="center", v_align="center")
                _put_text(img, f"({pct:.1f}%)", (x0 + cell // 2, y0 + cell // 2 + 18), scale=0.42, color=tcol, align="center", v_align="center")

        _put_text(img, "Pred 0", (mx0 + cell // 2, my0 + 2 * cell + 22), scale=0.44, align="center")
        _put_text(img, "Pred 1", (mx0 + cell + cell // 2, my0 + 2 * cell + 22), scale=0.44, align="center")
        _put_text(img, "True 0", (mx0 - 10, my0 + cell // 2), scale=0.44, align="right", v_align="center")
        _put_text(img, "True 1", (mx0 - 10, my0 + cell + cell // 2), scale=0.44, align="right", v_align="center")

    cv2.imwrite(str(out), img)
    return out


def plot_feature_importance(importances: Mapping[str, pd.Series], out_path: str | Path) -> Path:
    """Plot horizontal bar charts comparing feature importances across tree models."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    items = list(importances.items())

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(1, len(items), figsize=(6.8 * len(items), 5.5))
        axes_list = np.atleast_1d(axes).ravel()
        for ax, (name, series) in zip(axes_list, items):
            s = series.sort_values(ascending=True)
            ax.barh(s.index, s.values, color="#1c9e9e")
            ax.set_title(f"{name} Feature Importance", fontweight="bold")
            ax.set_xlabel("Importance")
            for idx, val in enumerate(s.values):
                ax.text(val + 0.003, idx, f"{val:.4f}", va="center", fontsize=9)
            ax.set_xlim(0, s.max() * 1.2)
        plt.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    n_panels = len(items)
    width = 720 * n_panels + 60
    height = 660
    img = np.full((height, width, 3), BG_COLOR, dtype=np.uint8)
    _draw_header(img, "Feature Importance in Tree-Based Models", "Higher Gini importance indicates greater contribution to tree splits")

    colors = [TEAL_BGR, BLUE_BGR, PURPLE_BGR]
    for p_idx, (name, series) in enumerate(items):
        s = series.sort_values(ascending=False)
        px0 = 190 + p_idx * 710
        px1 = px0 + 470
        py0, py1 = 145, 585

        cv2.rectangle(img, (px0, py0), (px1, py1), PANEL_BG, -1)
        cv2.rectangle(img, (px0, py0), (px1, py1), GRID_COLOR, 1)
        _put_text(img, name, ((px0 + px1) // 2, py0 - 15), scale=0.62, thickness=2, align="center")

        vmax = max(float(s.max()) * 1.25, 0.05)
        for frac in (0.25, 0.5, 0.75, 1.0):
            gx = int(px0 + frac * (px1 - px0 - 20))
            cv2.line(img, (gx, py0), (gx, py1), GRID_COLOR, 1)
            _put_text(img, f"{vmax * frac:.2f}", (gx, py1 + 22), scale=0.4, color=TEXT_MUTED, align="center")

        slot_h = (py1 - py0) / len(s)
        for i, (feat, val) in enumerate(s.items()):
            cy = int(py0 + (i + 0.5) * slot_h)
            bh = int(slot_h * 0.58)
            bw = int((float(val) / vmax) * (px1 - px0 - 20))
            cv2.rectangle(img, (px0, cy - bh // 2), (px0 + bw, cy + bh // 2), colors[p_idx % len(colors)], -1)
            _put_text(img, str(feat), (px0 - 10, cy), scale=0.46, align="right", v_align="center")
            _put_text(img, f"{float(val):.4f}", (px0 + bw + 8, cy), scale=0.43, v_align="center")

    cv2.imwrite(str(out), img)
    return out
