"""Generate all publication-grade IEEE figures for the revised EffiNIDS paper (ICEEICT 2027)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

# IEEE publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "figure.titlesize": 9.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "paper" / "figures"
PKG_FIG_DIR = PROJECT_DIR / "paper" / "EffiNIDS_IEEE_Paper_Package" / "figures"
REV_DIR = PROJECT_DIR / "results" / "metrics" / "revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PKG_FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_both(fig: plt.Figure, stem: str) -> None:
    for d in (OUT_DIR, PKG_FIG_DIR):
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# Figure 1: Updated Computation-Aware EffiNIDS Workflow
# =====================================================================
print("Generating Figure 1: Updated EffiNIDS Pipeline Diagram...")
fig, ax = plt.subplots(figsize=(8.8, 3.05), dpi=300)
ax.set_xlim(0, 108)
ax.set_ylim(0, 44)
ax.axis("off")


def draw_box(x, y, w, h, text, bg="#f4f7fb", border="#1b3a57", title="", title_color=None):
    if title_color is None:
        title_color = border
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.9",
        facecolor=bg, edgecolor=border, linewidth=1.25
    )
    ax.add_patch(rect)
    if title:
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - 2.9) / 2, text, ha="center", va="center",
                fontsize=7.2, color="#222222", linespacing=1.32)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=7.2, color="#222222", linespacing=1.32)


def draw_arrow(x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.38",
                        color="#2b2b2b", lw=1.15, shrinkA=0.4, shrinkB=0.4)
    )


# Stage 1: Dataset
draw_box(1.0, 13.0, 15.5, 18.0,
         "175,341 Train\n82,332 Test\n42 Raw Fields\n(39 Num, 3 Cat)",
         bg="#f4f7fb", border="#1b3a57", title="UNSW-NB15")

# Arrows to Track A & Track B
draw_arrow(17.0, 25.0, 21.8, 32.0)
draw_arrow(17.0, 19.0, 21.8, 12.0)

# Track A: Post-OHE Path
draw_box(22.2, 25.0, 17.5, 14.0,
         "One-Hot All 3 Cats\n194 Sparse Cols\n(Train-Fit Only)",
         bg="#f8f9fa", border="#495057", title="Post-OHE Encode", title_color="#333333")
draw_arrow(40.1, 32.0, 44.3, 32.0)
draw_box(44.7, 24.0, 20.5, 16.0,
         "Baseline (194) / Random\nMI & RF-MDI (k = 5..97)\nk = 97 keeps 42/42 raw",
         bg="#f0f9fa", border="#0e7490", title="Post-OHE Selection", title_color="#0e7490")

# Track B: Pre-OHE Path
draw_box(22.2, 5.0, 17.5, 14.0,
         "Direct Raw MI &\nGrouped RF-MDI\nSelect r = 5..42 Raw",
         bg="#f2f9f0", border="#15803d", title="Pre-OHE Selection", title_color="#15803d")
draw_arrow(40.1, 12.0, 44.3, 12.0)
draw_box(44.7, 4.0, 20.5, 16.0,
         "Drop Unused Raw Fields\nSkip OHE when Cat = 0\nCompact Dense Matrix",
         bg="#eefaf2", border="#166534", title="Selective Encode", title_color="#166534")

# Merge to Random Forest
draw_arrow(65.6, 32.0, 70.5, 25.5)
draw_arrow(65.6, 12.0, 70.5, 18.5)

draw_box(71.0, 13.0, 15.0, 18.0,
         "200 Trees (Gini)\nmax_feats = sqrt\n5 Random Seeds\n(42..2024)",
         bg="#fefce8", border="#b45309", title="Random Forest", title_color="#92400e")

draw_arrow(86.4, 22.0, 90.6, 22.0)

draw_box(91.0, 8.5, 16.0, 27.0,
         "Multi-Seed Mean/SD\nMcNemar & TOST\n30-Rep Latency\n(B = 1..82,332)\nPure vs. E2E Cost\nPattern/Conflict Audit",
         bg="#fef2f2", border="#b91c1c", title="Evaluation", title_color="#991b1b")

plt.tight_layout()
save_both(fig, "pipeline")


# =====================================================================
# Figure 2: k-Sweep (Post-OHE) & Raw-Field Selection Frontier (Pre-OHE)
# =====================================================================
print("Generating Figure 2: Post-OHE k-Sweep & Pre-OHE Raw-Field Frontier...")
df_a = pd.read_csv(REV_DIR / "exp2a_encoded_k_sweep.csv")
df_b = pd.read_csv(REV_DIR / "exp2b_raw_field_sweep.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), dpi=300)

# Panel (a): Post-OHE k-sweep with raw fields retained annotated
mi_a = df_a[df_a["Method"] == "MI"].sort_values("k_encoded")
rf_a = df_a[df_a["Method"] == "RF_MDI"].sort_values("k_encoded")
rn_a = df_a[df_a["Method"] == "Random_Control"].sort_values("k_encoded")

ax1.plot(mi_a["k_encoded"], mi_a["Accuracy"] * 100, "-o", color="#0e7490", lw=1.6, ms=4.2, label="MI (Post-OHE)")
ax1.plot(rf_a["k_encoded"], rf_a["Accuracy"] * 100, "-s", color="#d95f02", lw=1.6, ms=4.2, label="RF-MDI (Post-OHE)")
ax1.plot(rn_a["k_encoded"], rn_a["Accuracy"] * 100, ":^", color="#6c757d", lw=1.2, ms=3.8, label="Random Control")

# Shade OHE-only region where all 42 raw fields are still kept
ax1.axvspan(60, 210, color="#f1f5f9", alpha=0.85, zorder=0)
ax1.axvline(60, color="#64748b", ls="--", lw=0.9)
ax1.text(112, 74.5, "42/42 raw fields\nstill required\n(OHE-only cut)", ha="center", va="center",
         fontsize=6.8, color="#334155",
         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", lw=0.7))

ax1.set_xscale("log")
xticks_a = [5, 10, 20, 39, 60, 97, 194]
ax1.set_xticks(xticks_a)
ax1.set_xticklabels([str(x) for x in xticks_a])
ax1.set_xlim(4.3, 215)
ax1.set_ylim(55, 92.5)
ax1.set_xlabel("Retained Encoded Columns $k$ (log scale)")
ax1.set_ylabel("Test Accuracy (%)")
ax1.set_title("(a) Post-OHE Encoded Column Sweep", fontsize=8.8, fontweight="bold")
ax1.grid(True, linestyle=":", alpha=0.45)
ax1.legend(loc="lower right", frameon=True, edgecolor="#cccccc", fontsize=6.9)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Annotation for active raw counts along MI curve at key k
for k_val, raw_v, dx_mult, dy in [(5, 5, 1.22, 1.5), (20, 20, 1.0, -2.7), (39, 36, 1.0, -2.7)]:
    y_val = float(mi_a.loc[mi_a["k_encoded"] == k_val, "Accuracy"].iloc[0]) * 100
    ax1.annotate(f"r={raw_v}", xy=(k_val, y_val), xytext=(k_val * dx_mult, y_val + dy),
                 ha="center", fontsize=6.4, color="#0e7490", fontweight="bold")

# Panel (b): Pre-OHE Raw-Field Sweep (Accuracy on left, E2E Batch Latency on right)
mi_b = df_b[df_b["Method"] == "Raw_MI"].sort_values("r_raw_kept")
rf_b = df_b[df_b["Method"] == "Raw_RF_MDI"].sort_values("r_raw_kept")

l1, = ax2.plot(mi_b["r_raw_kept"], mi_b["Accuracy"] * 100, "-o", color="#0e7490", lw=1.6, ms=4.2, label="Raw MI Acc")
l2, = ax2.plot(rf_b["r_raw_kept"], rf_b["Accuracy"] * 100, "-s", color="#d95f02", lw=1.6, ms=4.2, label="Raw RF-MDI Acc")
ax2.set_xlabel("Retained Raw Predictors $r$ (out of 42)")
ax2.set_ylabel("Test Accuracy (%)", color="#111111")
ax2.set_xticks([5, 10, 15, 20, 25, 30, 35, 42])
ax2.set_xlim(3.5, 43.5)
ax2.set_ylim(84.4, 88.7)
ax2.grid(True, linestyle=":", alpha=0.45)
ax2.spines["top"].set_visible(False)

ax2r = ax2.twinx()
l3, = ax2r.plot(mi_b["r_raw_kept"], mi_b["E2E_Inf_Mean_s"] * 1000, "--o", color="#0e7490", lw=1.2, ms=3.5, alpha=0.72, label="Raw MI E2E (ms)")
l4, = ax2r.plot(rf_b["r_raw_kept"], rf_b["E2E_Inf_Mean_s"] * 1000, "--s", color="#d95f02", lw=1.2, ms=3.5, alpha=0.72, label="Raw RF-MDI E2E (ms)")
ax2r.set_ylabel("Full-Batch E2E Latency (ms)", color="#475569")
ax2r.set_ylim(80, 560)
ax2r.spines["top"].set_visible(False)

# Vertical callout where proto (133 cols) enters and forces sparse CSR
ax2.axvline(22.5, color="#b91c1c", ls=":", lw=1.1)
ax2.text(22.9, 84.72, "proto (133 cols)\nenters → sparse CSR", ha="left", va="bottom",
         fontsize=6.5, color="#991b1b",
         bbox=dict(boxstyle="round,pad=0.2", fc="#fef2f2", ec="#fca5a5", lw=0.6))

ax2.set_title("(b) Pre-OHE Raw-Field Accuracy vs. Latency", fontsize=8.8, fontweight="bold")
lines = [l1, l2, l3, l4]
labels = [ln.get_label() for ln in lines]
ax2.legend(lines, labels, loc="upper left", ncol=2, frameon=True, edgecolor="#cccccc",
           fontsize=6.3, columnspacing=0.8, handlelength=1.8)

plt.tight_layout(w_pad=1.6)
save_both(fig, "k_sweep_frontier")


# =====================================================================
# Figure 3: Coupled Multi-Batch Latency Scaling & Relative E2E Speedup
# =====================================================================
print("Generating Figure 3: Coupled Multi-Batch Online & Batch Latency Scaling...")
df_lat = pd.read_csv(REV_DIR / "exp3b_coupled_latency_summary.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), dpi=300)

# Panel (a): Log-log per-record E2E latency vs batch size
e2e = df_lat[df_lat["Stage"] == "end_to_end"]

series_spec = [
    ("Baseline_194", -1, ":x", "#94a3b8", "Baseline CSR (12 thr)"),
    ("Baseline_194", 1, "-o", "#334155", "Baseline CSR (1 thr)"),
    ("Baseline_194_Dense", 1, "--^", "#0284c7", "Baseline Dense (1 thr)"),
    ("Raw_MI_5", 1, "-s", "#15803d", "Raw-MI-5 Dense (1 thr)"),
    ("Raw_MI_5", -1, "-.d", "#16a34a", "Raw-MI-5 Dense (12 thr)"),
]

for mod, nj, fmt, col, lbl in series_spec:
    sub = e2e[(e2e["Model"] == mod) & (e2e["n_jobs"] == nj)].sort_values("Batch_Size")
    ax1.errorbar(
        sub["Batch_Size"], sub["ms_per_rec_mean"], yerr=sub["ms_per_rec_std"],
        fmt=fmt, color=col, lw=1.35, ms=4.0, capsize=2.0, elinewidth=0.8, label=lbl
    )

ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xticks([1, 16, 64, 256, 1024, 82332])
ax1.set_xticklabels(["1", "16", "64", "256", "1k", "82k"])
ax1.set_xlabel("Batch Size $B$ (records per call, log scale)")
ax1.set_ylabel("Coupled E2E Latency (ms/record)")
ax1.set_title("(a) Coupled Per-Record Latency vs. Batch Size", fontsize=8.6, fontweight="bold")
ax1.grid(True, which="both", linestyle=":", alpha=0.4)
ax1.legend(loc="lower left", frameon=True, edgecolor="#cccccc", fontsize=6.2)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

ax1.set_ylim(1e-3, 1.3e2)
# Annotate thread-pool dispatch wall at B=1 (49.1 vs 15.6 ms -> 3.1x)
ax1.annotate("Thread dispatch\npenalty (3.1×)", xy=(1.05, 49.1), xytext=(5.5, 30.0),
             fontsize=6.5, color="#475569",
             arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.8))

# Panel (b): Grouped bar chart of coupled E2E % change vs Sparse Baseline across 3 key regimes
regimes_plot = [
    ("Online\n(B=1, 1 thr)", 1, 1),
    ("Micro-Batch\n(B=64, 1 thr)", 1, 64),
    ("Full Batch\n(B=82k, 12 thr)", -1, 82332),
]
models_bar = [
    ("Baseline_194_Dense", "Base-194 (Dense)", "#475569"),
    ("MI_97", "MI-97 (CSR)", "#94a3b8"),
    ("MI_97_Dense", "MI-97 (Dense)", "#6366f1"),
    ("PostOHE_MI_5", "PostOHE-MI-5 (CSR)", "#f59e0b"),
    ("Raw_RF_MDI_20", "Raw-RF-20 (Dense)", "#ea580c"),
    ("Raw_MI_10", "Raw-MI-10 (Dense)", "#0284c7"),
    ("Raw_MI_5", "Raw-MI-5 (Dense)", "#15803d"),
]

x = np.arange(len(regimes_plot))
n_m = len(models_bar)
w = 0.115

for idx, (mkey, mlbl, col) in enumerate(models_bar):
    deltas = []
    pvals = []
    for _, nj, bsz in regimes_plot:
        row = e2e[(e2e["Model"] == mkey) & (e2e["n_jobs"] == nj) & (e2e["Batch_Size"] == bsz)].iloc[0]
        deltas.append(row["Delta_vs_SparseBase_pct"])
        pvals.append(row["Paired_t_p_vs_SparseBase"])
    offset = (idx - (n_m - 1) / 2.0) * w
    bars = ax2.bar(x + offset, deltas, w, label=mlbl, color=col, edgecolor="#222222", linewidth=0.45)
    for bar, dval, pv in zip(bars, deltas, pvals):
        if pv < 0.001:
            ytxt = dval - 2.0 if dval < 0 else dval + 1.4
            va = "top" if dval < 0 else "bottom"
            ax2.text(bar.get_x() + bar.get_width() / 2, ytxt, "*", ha="center", va=va,
                     fontsize=7.2, fontweight="bold", color="#111111")

ax2.axhline(0, color="#222222", lw=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels([r[0] for r in regimes_plot], fontsize=7.3)
ax2.set_ylabel("Coupled E2E Change vs. Sparse Base (%)")
ax2.set_ylim(-80, 58)
ax2.set_title("(b) Coupled E2E Speedup (* paired $p < 0.001$)", fontsize=8.6, fontweight="bold")
ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
ax2.legend(loc="upper center", ncol=2, frameon=True, edgecolor="#cccccc", fontsize=5.8, columnspacing=0.6)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout(w_pad=1.4)
save_both(fig, "latency_batch_scaling")


# =====================================================================
# Figure 4: Top-15 Raw Predictor Rankings (Direct Raw MI vs Grouped RF-MDI)
# =====================================================================
print("Generating Figure 4: Top-15 Raw Predictor Rankings...")
raw_ranks = pd.read_csv(REV_DIR / "exp2c_raw_rankings.csv")
top_mi = raw_ranks.sort_values("Raw_MI_Score", ascending=False).head(15)
top_rf = raw_ranks.sort_values("Grouped_RF_MDI", ascending=False).head(15)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.80), dpi=300)

y_pos = np.arange(15)
mi_colors = ["#7c3aed" if t == "categorical" else "#0e7490" for t in top_mi["Type"][::-1]]
rf_colors = ["#7c3aed" if t == "categorical" else "#d95f02" for t in top_rf["Type"][::-1]]

ax1.barh(y_pos, top_mi["Raw_MI_Score"][::-1], color=mi_colors, edgecolor="#222222", linewidth=0.55)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(top_mi["Raw_Feature"][::-1], fontsize=7.5)
ax1.set_xlim(0, 0.54)
ax1.set_xlabel("Direct Raw Mutual Information Score")
ax1.set_title("(a) Top 15 Raw Fields by Direct MI", fontsize=8.8, fontweight="bold")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
# Highlight top-5 cutoff cleanly in right whitespace
ax1.axhline(9.5, color="#15803d", ls="--", lw=1.0)
ax1.text(0.53, 9.75, "Top-5\n(Raw-MI-5)", ha="right", va="bottom", fontsize=6.7, color="#15803d",
         fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="#f0fdf4", ec="#86efac", lw=0.6))

bars_rf = ax2.barh(y_pos, top_rf["Grouped_RF_MDI"][::-1], color=rf_colors, edgecolor="#222222", linewidth=0.55)
for bar, t in zip(bars_rf, top_rf["Type"][::-1]):
    if t == "categorical":
        bar.set_hatch("///")
ax2.set_yticks(y_pos)
ax2.set_yticklabels(top_rf["Raw_Feature"][::-1], fontsize=7.5)
ax2.set_xlabel("Grouped RF Mean Decrease in Impurity")
ax2.set_title("(b) Top 15 Raw Fields by Grouped RF-MDI", fontsize=8.8, fontweight="bold")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

# Legend badge for categorical vs numerical in ax2
cat_patch = patches.Patch(facecolor="#7c3aed", edgecolor="#222222", hatch="///", linewidth=0.5, label="Categorical (OHE)")
num_patch = patches.Patch(facecolor="#d95f02", edgecolor="#222222", linewidth=0.5, label="Numerical")
ax2.legend(handles=[num_patch, cat_patch], loc="lower right", frameon=True, edgecolor="#cccccc", fontsize=6.8)

plt.tight_layout(w_pad=1.6)
save_both(fig, "feature_importance")


# =====================================================================
# Also regenerate a FIXED, non-overlapping comparison_bar (backup asset)
# =====================================================================
print("Regenerating fixed comparison_bar (zero overlap)...")
exp1_sum = pd.read_csv(REV_DIR / "exp1_multiseed_summary.csv")
exp2e_raw = pd.read_csv(REV_DIR / "exp2e_top_raw_multiseed.csv")
raw5 = exp2e_raw[exp2e_raw["Model"] == "Raw_MI_5"]

bar_models = [
    ("Baseline (194)", exp1_sum[exp1_sum["Model"] == "Baseline_RF_194"].iloc[0], "#4a6984"),
    ("MI-97 (Post-OHE)", exp1_sum[exp1_sum["Model"] == "MI_RF_97"].iloc[0], "#5fa8a3"),
    ("RF-MDI-97 (Post-OHE)", exp1_sum[exp1_sum["Model"] == "RF_MDI_97"].iloc[0], "#e07a5f"),
]
fig, ax = plt.subplots(figsize=(5.6, 3.0), dpi=300)
metrics = [("Accuracy_mean", "Accuracy"), ("Attack_F1_mean", "Attack F1"),
           ("Macro_F1_mean", "Macro-F1"), ("FPR_mean", "FPR (Lower better)")]
x = np.arange(len(metrics))
w = 0.25
for i, (lbl, row, col) in enumerate(bar_models):
    vals = [row[m[0]] * 100 for m in metrics]
    rects = ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=col, edgecolor="black", linewidth=0.6)
    for rect in rects:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=6.5, rotation=0)
ax.set_ylabel("Percentage (%)")
ax.set_xticks(x)
ax.set_xticklabels([m[1] for m in metrics])
ax.set_ylim(0, 108)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False, fontsize=7.2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
save_both(fig, "comparison_bar")

print("All revised figures generated cleanly in paper/figures/ and EffiNIDS_IEEE_Paper_Package/figures/!")
