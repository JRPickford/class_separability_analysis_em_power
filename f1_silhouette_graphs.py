"""
plot_results.py
Generates three plots from experiment result CSV files:
  1. Scatter plot: model performance (F1) vs silhouette score,
     colour-coded by AES circuit type (dataset number).
  2. Bar chart: silhouette score by experiment type.
  3. Bar chart: average silhouette score by circuit type.
"""
from scipy import stats
import re
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
 
# ── Load data ──────────────────────────────────────────────────────────────────
 
model_df = pd.read_csv("001_model_comparison_all_experiments_all_datasets.csv")
sil_df   = pd.read_csv("001_feat_comparison_sampled_silhouette.csv")
 
# Rename silhouette columns to match model_df conventions
sil_df = sil_df.rename(columns={"name": "Dataset", "experiment": "Experiment"})
 
# Merge on Dataset + Experiment so every model row gets its silhouette score
merged = model_df.merge(sil_df[["Dataset", "Experiment", "silhouette_score"]],
                        on=["Dataset", "Experiment"], how="left")

# Extract the numeric circuit-type identifier from the dataset name
# e.g. "AES-T1000" → "T1000", used for colour-coding
merged["circuit_type"] = merged["Dataset"].str.extract(r"AES-(T\d+)")
sil_df["circuit_type"] = sil_df["Dataset"].str.extract(r"AES-(T\d+)")
 
print(merged)

#collate all results per experiment type (disabled vs enabled, etc.)
#graph average model perfomance per circuit type vs silhouette score per circuit type
#this graph should be a scatter plot with three points per circuit type, coloured by experiment type (disabled vs enabled, etc.)
#also calculate spearman of the above comment






# ── Spearman correlation: F1 vs silhouette score, per experiment ───────────────
 
print("\nSpearman Correlation (F1 vs Silhouette Score) per Experiment")
print("=" * 62)
spearman_rows = []
for exp in sorted(merged["Experiment"].unique()):
    subset = merged[merged["Experiment"] == exp][["F1", "silhouette_score"]].dropna()
    rho, pval = stats.spearmanr(subset["silhouette_score"], subset["F1"])
    sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
    print(f"  {exp:<30}  ρ = {rho:+.4f}   p = {pval:.4f}  {sig}  (n={len(subset)})")
    spearman_rows.append({"Experiment": exp, "rho": rho, "p_value": pval,
                          "significance": sig, "n": len(subset)})

spearman_df = pd.DataFrame(spearman_rows)
 
# ── Spearman correlation: per circuit type, averaged across experiments ────────
# The silhouette score is a dataset+experiment property (not per-model), so the
# meaningful unit of variation within a circuit is the experiment.  We therefore
# average F1 across all models for each (circuit, experiment) pair, giving 3
# data points per circuit — one per experiment — then rank-correlate avg F1
# against silhouette score across those 3 experiments.
# Note: with n=3, p-values are unreliable and are omitted.
 


print("\nSpearman Correlation (avg F1 vs Silhouette Score) per Circuit Type")
print("  (F1 averaged across all models per experiment; n=3 per circuit)")
print("=" * 66)
#calculate average F1 per circuit type + experiment
#add silhouette score to the above dataframe
avg_per_exp = merged.groupby(["circuit_type", "Experiment"])["F1"].mean().reset_index()
avg_per_exp = avg_per_exp.merge(sil_df[["circuit_type", "Experiment", "silhouette_score"]],
                                  on=["circuit_type", "Experiment"], how="left")

# ── Shared colour map (one colour per unique circuit type) ─────────────────────
 
circuit_types = sorted(merged["circuit_type"].dropna().unique(),
                       key=lambda x: int(re.sub(r"\D", "", x)))
cmap = plt.get_cmap("tab20", len(circuit_types))
colour_map = {ct: cmap(i) for i, ct in enumerate(circuit_types)}



fig4, ax4 = plt.subplots(figsize=(10, 5))
for ct in sorted(avg_per_exp["circuit_type"].dropna().unique(),
                 key=lambda x: int(re.sub(r"\D", "", x))):
    ct_data = avg_per_exp[avg_per_exp["circuit_type"] == ct][
        ["F1", "silhouette_score"]].dropna()
    ax4.scatter(
        ct_data["silhouette_score"],
        ct_data["F1"],
        color=colour_map[ct],
        alpha=0.75,
        s=80,
        label=ct,
        edgecolors="white",
        linewidths=0.5,
    )
    rho, _ = stats.spearmanr(ct_data["silhouette_score"], ct_data["F1"])
    print(f"  AES-{ct:<8}  rho = {rho:+.4f}   (n={len(ct_data)} experiments)")

ax4.set_title("Avg F1 vs Silhouette Score by Circuit Type\n(F1 averaged across all models per experiment)", fontsize=13, pad=10)
ax4.set_xlabel("Silhouette Score", fontsize=10) 
ax4.set_ylabel("Average F1 Score", fontsize=10)
ax4.grid(True, linestyle="--", alpha=0.4)
ax4.tick_params(labelsize=9)
ax4.legend(title="Circuit Type", fontsize=9, title_fontsize=9, loc="best")
fig4.tight_layout()
fig4.savefig("plot4_avg_f1_vs_silhouette_by_circuit.png", dpi=150, bbox_inches="tight")
print("Saved plot4_avg_f1_vs_silhouette_by_circuit.png")

#calculate spearman correlation of above graph and print results in a table, then save table to csv
#we only care about correlation of the graphed points, not the individual model points, so we calculate spearman on the avg_per_exp dataframe, which has one row per circuit+experiment with avg F1 and silhouette score
#do not separate by circuit type, as we want the overall correlation across all points (n=3 per circuit, 6 circuits → n=18 total)

stat, pval = stats.shapiro(avg_per_exp["F1"].dropna())
stat2, pval2 = stats.shapiro(avg_per_exp["silhouette_score"].dropna())
print("\nShapiro-Wilk Test for Normality:")
print(f"  p = {pval:.10f}  {sig}  (n={len(avg_per_exp)})")
print(f"  p = {pval2:.10f}  {sig}  (n={len(avg_per_exp)})")

print("#"*65)
rho, pval = stats.spearmanr(avg_per_exp["silhouette_score"], avg_per_exp["F1"])
sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
print(f"\nOverall Spearman Correlation (avg F1 vs Silhouette Score across all circuit types):")
print(f"  ρ = {rho:+.10f}   p = {pval:.15f}  {sig}  (n={len(avg_per_exp)})") 

print("=" * 62)


print("\nSpearman Correlation (avg F1 vs Silhouette Score) per Circuit Type")


circuit_spearman_rows = []
for ct in sorted(avg_per_exp["circuit_type"].dropna().unique(),
                 key=lambda x: int(re.sub(r"\D", "", x))):
    ct_data = avg_per_exp[avg_per_exp["circuit_type"] == ct][
        ["F1", "silhouette_score"]].dropna()
    rho, _ = stats.spearmanr(ct_data["silhouette_score"], ct_data["F1"])
    print(f"  AES-{ct:<8}  rho = {rho:+.4f}   (n={len(ct_data)} experiments)")
    circuit_spearman_rows.append({"circuit_type": f"AES-{ct}", "rho": rho,
                                  "n_experiments": len(ct_data)})

circuit_spearman_df = pd.DataFrame(circuit_spearman_rows)
 
# Save both tables to separate CSV files
spearman_df.to_csv("spearman_results_by_experiment.csv", index=False)
circuit_spearman_df.to_csv("spearman_results_by_circuit.csv", index=False)
print("  Results saved to spearman_results_by_experiment.csv")
print("  Results saved to spearman_results_by_circuit.csv\n")


 



# ══════════════════════════════════════════════════════════════════════════════
# Plot 1 – Scatter: F1 score vs silhouette score, coloured by circuit type
# ══════════════════════════════════════════════════════════════════════════════
 
experiments = merged["Experiment"].unique()
n_exp = len(experiments)
 
fig1, axes1 = plt.subplots(1, n_exp, figsize=(6 * n_exp, 5), sharey=False)
if n_exp == 1:
    axes1 = [axes1]
 
for ax, exp in zip(axes1, experiments):
    subset = merged[merged["Experiment"] == exp]
 
    for ct in circuit_types:
        ct_data = subset[subset["circuit_type"] == ct]
        if ct_data.empty:
            continue
        ax.scatter(
            ct_data["silhouette_score"],
            ct_data["F1"],
            color=colour_map[ct],
            alpha=0.75,
            s=60,
            label=ct,
            edgecolors="white",
            linewidths=0.4,
        )
 
    ax.set_title(exp.replace("_", " "), fontsize=11, pad=8)
    ax.set_xlabel("Silhouette Score", fontsize=10)
    ax.set_ylabel("F1 Score", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.tick_params(labelsize=9)
 
# Single shared legend (circuit types)
legend_handles = [
    mpatches.Patch(color=colour_map[ct], label=ct) for ct in circuit_types
]
fig1.legend(
    handles=legend_handles,
    title="Circuit Type",
    loc="lower center",
    ncol=len(circuit_types),
    fontsize=8,
    title_fontsize=9,
    bbox_to_anchor=(0.5, -0.07),
    frameon=True,
)
 
fig1.suptitle("Model Performance (F1) vs Silhouette Score\nby Experiment & Circuit Type",
              fontsize=13, y=1.02)
fig1.tight_layout()
fig1.savefig("plot1_f1_vs_silhouette.png", dpi=150, bbox_inches="tight")
print("Saved plot1_f1_vs_silhouette.png")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# Plot 2 – Bar: silhouette score by experiment type
#          (one bar group per dataset, grouped by experiment)
# ══════════════════════════════════════════════════════════════════════════════
 
exp_list  = sorted(sil_df["Experiment"].unique())
ds_list   = circuit_types                          # already sorted numerically
n_ds      = len(ds_list)
n_exp2    = len(exp_list)
 
x      = np.arange(n_ds)
width  = 0.25
offsets = np.linspace(-(n_exp2 - 1) / 2, (n_exp2 - 1) / 2, n_exp2) * width
 
exp_colours = plt.get_cmap("Set2", n_exp2)
 
fig2, ax2 = plt.subplots(figsize=(14, 5))
 
for i, exp in enumerate(exp_list):
    exp_data = sil_df[sil_df["Experiment"] == exp].copy()
    exp_data["circuit_type"] = exp_data["circuit_type"]
    scores = [
        exp_data.loc[exp_data["circuit_type"] == ct, "silhouette_score"].values[0]
        if ct in exp_data["circuit_type"].values else 0.0
        for ct in ds_list
    ]
    ax2.bar(
        x + offsets[i],
        scores,
        width,
        label=exp.replace("_", " "),
        color=exp_colours(i),
        edgecolor="white",
        linewidth=0.5,
        alpha=0.85,
    )
 
ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax2.set_xticks(x)
ax2.set_xticklabels(["AES-" + ct for ct in ds_list], rotation=30, ha="right", fontsize=9)
ax2.set_xlabel("Dataset (Circuit Type)", fontsize=10)
ax2.set_ylabel("Silhouette Score", fontsize=10)
ax2.set_title("Silhouette Score by Experiment Type", fontsize=13, pad=10)
ax2.legend(title="Experiment", fontsize=9, title_fontsize=9)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.tick_params(labelsize=9)
 
fig2.tight_layout()
fig2.savefig("plot2_silhouette_by_experiment.png", dpi=150, bbox_inches="tight")
print("Saved plot2_silhouette_by_experiment.png")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# Plot 3 – Bar: average silhouette score by circuit type
#          (averaged across all experiments)
# ══════════════════════════════════════════════════════════════════════════════
 
avg_sil = (
    sil_df.groupby("circuit_type")["silhouette_score"]
    .mean()
    .reindex(ds_list)
    .reset_index()
)
avg_sil.columns = ["circuit_type", "mean_silhouette"]
 
bar_colours = [colour_map[ct] for ct in avg_sil["circuit_type"]]
 
fig3, ax3 = plt.subplots(figsize=(10, 5))
bars = ax3.bar(
    avg_sil["circuit_type"],
    avg_sil["mean_silhouette"],
    color=bar_colours,
    edgecolor="white",
    linewidth=0.5,
    alpha=0.88,
    width=0.6,
)
 
# Label each bar with its value
for bar, val in zip(bars, avg_sil["mean_silhouette"]):
    ypos = bar.get_height() + (0.0005 if val >= 0 else -0.001)
    ax3.text(
        bar.get_x() + bar.get_width() / 2,
        ypos,
        f"{val:.4f}",
        ha="center",
        va="bottom" if val >= 0 else "top",
        fontsize=8,
    )
 
ax3.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax3.set_xlabel("Circuit Type", fontsize=10)
ax3.set_ylabel("Average Silhouette Score", fontsize=10)
ax3.set_title("Average Silhouette Score by Circuit Type\n(mean across all experiments)",
              fontsize=13, pad=10)
ax3.grid(axis="y", linestyle="--", alpha=0.4)
ax3.tick_params(axis="x", rotation=20, labelsize=9)
ax3.tick_params(axis="y", labelsize=9)
 
fig3.tight_layout()
fig3.savefig("plot3_avg_silhouette_by_circuit.png", dpi=150, bbox_inches="tight")
print("Saved plot3_avg_silhouette_by_circuit.png")