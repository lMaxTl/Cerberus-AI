import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # pip install scienceplots if needed
from matplotlib.patches import Rectangle

# Load data
df = pd.read_csv("data_plotted.csv")

timesteps = df["timestep"].values
ctp = df["cumulative_true_positives"].values
cfp = df["cumulative_false_positives"].values
is_attack = df["is_attack"].values

# Plot style
plt.rcParams.update({
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.alpha": 0.7,
    "font.family": "Computer Modern",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "figure.dpi": 300,
})

plt.style.use(["science", "ieee"])

fix_width = 3.25   # IEEE column width in inches
fix_height = 1.5
fig, ax = plt.subplots(figsize=(fix_width, fix_height))
ax.set_axisbelow(False)

line_tp, = ax.plot(
    timesteps,
    ctp,
    label="Cumulative True Positives",
    linewidth=1.0,
    color="green",
    zorder=3,
)

line_fp, = ax.plot(
    timesteps,
    cfp,
    label="Cumulative False Positives",
    linewidth=1.0,
    linestyle="--",
    color="red",
    zorder=3,
)

# Y-axis
ax.set_ylabel("Cumulative Counts")
y_max = max(ctp.max(), cfp.max()) if len(ctp) > 0 and len(cfp) > 0 else 1.0
ax.set_ylim(0, y_max * 1.05)
ax.set_yticks(np.arange(0, y_max + 201, 200))

# Attack shading
attack_indices = np.where(is_attack == 1)[0]
if len(attack_indices) > 0:
    sorted_attacks = sorted(attack_indices)
    start = sorted_attacks[0]

    for i in range(1, len(sorted_attacks)):
        if sorted_attacks[i] != sorted_attacks[i - 1] + 1:
            ax.axvspan(
                start,
                sorted_attacks[i - 1] + 1,
                color="lightcoral",
                alpha=0.25,
                edgecolor="none",
                linewidth=0,
                zorder=0,
            )
            start = sorted_attacks[i]

    # Last block
    ax.axvspan(
        start,
        sorted_attacks[-1] + 1,
        color="lightcoral",
        alpha=0.25,
        edgecolor="none",
        linewidth=0,
        zorder=0,
    )

# X-axis limits
ax.set_xlim(timesteps.min(), timesteps.max())
ax.set_xlabel("Query Index")

# Legend
attack_patch = Rectangle(
    (0, 0),
    1,
    1,
    facecolor="lightcoral",
    alpha=0.25,
    edgecolor="none",
    linewidth=0,
)

handles = [line_tp, line_fp, attack_patch]
labels = ["Cumulative True Positives",
          "Cumulative False Positives",
          "Attack period"]

leg = ax.legend(
    handles=handles,
    labels=labels,
    loc="center right",
    bbox_to_anchor=(0.98, 0.5),
    frameon=False,
)

plt.tight_layout()

# Save
plt.savefig("detection_over_time_Laurin.pdf", bbox_inches="tight")
plt.show()
