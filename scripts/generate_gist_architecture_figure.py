import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path("paper_outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(13, 5))
ax.set_xlim(0, 13)
ax.set_ylim(0, 5)
ax.axis("off")

def box(x, y, w, h, text):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.08",
        linewidth=1.4,
        edgecolor="black",
        facecolor="white"
    )
    ax.add_patch(patch)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=10, wrap=True)

def arrow(x1, y1, x2, y2):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="->",
        mutation_scale=14,
        linewidth=1.2,
        color="black"
    )
    ax.add_patch(arr)

# Main path
box(0.3, 2.0, 1.7, 1.0, "User request\n+ current state")
box(2.4, 2.0, 1.8, 1.0, "Goal-state\ninference")
box(4.6, 2.0, 1.9, 1.0, "Ambiguity /\nmissing-variable\ncheck")
box(7.0, 3.25, 1.9, 1.0, "Clarification\naction")
box(7.0, 0.75, 1.9, 1.0, "CMTF with\naccepted goal")
box(9.4, 0.75, 1.8, 1.0, "Minimal causal\ntool frontier")
box(11.6, 0.75, 1.1, 1.0, "LLM\naction")

arrow(2.0, 2.5, 2.4, 2.5)
arrow(4.2, 2.5, 4.6, 2.5)

# Split
arrow(6.5, 2.65, 7.0, 3.65)
arrow(6.5, 2.35, 7.0, 1.25)

# Clarification loops back
arrow(7.95, 3.25, 7.95, 2.95)
arrow(7.0, 3.75, 6.5, 2.75)

# CMTF path
arrow(8.9, 1.25, 9.4, 1.25)
arrow(11.2, 1.25, 11.6, 1.25)

# State update loop
box(11.2, 2.8, 1.5, 0.8, "Symbolic\nstate update")
arrow(12.15, 1.75, 12.15, 2.8)
arrow(11.2, 3.2, 1.15, 3.2)
arrow(1.15, 3.2, 1.15, 3.0)

ax.text(6.7, 3.95, "ambiguous / underspecified", fontsize=9, ha="left")
ax.text(6.7, 1.65, "goal accepted", fontsize=9, ha="left")

plt.tight_layout()
plt.savefig(OUT / "fig1_gist_cmtf_architecture.png", dpi=300, bbox_inches="tight")
plt.savefig(OUT / "fig1_gist_cmtf_architecture.pdf", bbox_inches="tight")
plt.close()

print("Wrote:")
print(OUT / "fig1_gist_cmtf_architecture.png")
print(OUT / "fig1_gist_cmtf_architecture.pdf")
