import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

IN = Path("results_gist_full_120_v3_merged_clean/gist_task_metrics.csv")
OUT = Path("paper_outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(IN)

method_order = [
    "all_tools",
    "state_aware",
    "top_goal_cmtf",
    "semantic_goal_cmtf",
    "gist_cmtf",
    "gold_goal_cmtf",
]

method_labels = {
    "all_tools": "All tools",
    "state_aware": "State-aware",
    "top_goal_cmtf": "Top-goal\nCMTF",
    "semantic_goal_cmtf": "Semantic-goal\nCMTF",
    "gist_cmtf": "GIST-CMTF",
    "gold_goal_cmtf": "Gold-goal\nCMTF",
}

summary = df.groupby("method").agg(
    success=("success", "mean"),
    wrong_goal_execution=("wrong_goal_execution", "mean"),
    avg_tools_exposed=("avg_tools_exposed", "mean"),
    tokens=("tokens", "mean"),
).reindex(method_order)

labels = [method_labels[m] for m in method_order]

def save_bar(metric, ylabel, title, filename):
    plt.figure(figsize=(8, 4.8))
    plt.bar(labels, summary[metric].values)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=300, bbox_inches="tight")
    plt.savefig(OUT / filename.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close()

save_bar("success", "Task success", "Task success by method", "fig2a_task_success.png")
save_bar("wrong_goal_execution", "Wrong-goal execution", "Wrong-goal execution by method", "fig2b_wrong_goal_execution.png")
save_bar("avg_tools_exposed", "Average visible tools per step", "Tool exposure by method", "fig2c_tools_exposed.png")
save_bar("tokens", "Average tokens per task", "Token usage by method", "fig2d_token_usage.png")

# Combined 4-panel main figure
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

panels = [
    ("success", "Task success", "A. Task success"),
    ("wrong_goal_execution", "Wrong-goal execution", "B. Wrong-goal execution"),
    ("avg_tools_exposed", "Avg. visible tools", "C. Visible tools per step"),
    ("tokens", "Avg. tokens", "D. Token usage"),
]

for ax, (metric, ylabel, title) in zip(axes.ravel(), panels):
    ax.bar(labels, summary[metric].values)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")

plt.tight_layout()
plt.savefig(OUT / "fig2_main_results_4panel.png", dpi=300, bbox_inches="tight")
plt.savefig(OUT / "fig2_main_results_4panel.pdf", bbox_inches="tight")
plt.close()

# Request-type figures
request_order = ["explicit_goal", "ambiguous_goal", "missing_variable", "clarification_required"]
key_methods = ["top_goal_cmtf", "semantic_goal_cmtf", "gist_cmtf", "gold_goal_cmtf"]
key_labels = [method_labels[m].replace("\n", " ") for m in key_methods]

req = df.groupby(["request_type", "method"]).agg(
    wrong_goal_execution=("wrong_goal_execution", "mean"),
    clarification_count=("clarification_count", "mean"),
    success=("success", "mean"),
).reset_index()

x = list(range(len(request_order)))
width = 0.18

plt.figure(figsize=(10, 5))
for i, m in enumerate(key_methods):
    vals = []
    for rt in request_order:
        row = req[(req["request_type"] == rt) & (req["method"] == m)]
        vals.append(float(row["wrong_goal_execution"].iloc[0]) if len(row) else 0.0)
    offsets = [j + (i - 1.5) * width for j in x]
    plt.bar(offsets, vals, width=width, label=key_labels[i])

plt.xticks(x, request_order, rotation=20, ha="right")
plt.ylabel("Wrong-goal execution")
plt.title("Wrong-goal execution by request type")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "fig3_wrong_goal_by_request_type.png", dpi=300, bbox_inches="tight")
plt.savefig(OUT / "fig3_wrong_goal_by_request_type.pdf", bbox_inches="tight")
plt.close()

clar_methods = ["top_goal_cmtf", "semantic_goal_cmtf", "gist_cmtf"]
clar_labels = [method_labels[m].replace("\n", " ") for m in clar_methods]
width = 0.22

plt.figure(figsize=(10, 5))
for i, m in enumerate(clar_methods):
    vals = []
    for rt in request_order:
        row = req[(req["request_type"] == rt) & (req["method"] == m)]
        vals.append(float(row["clarification_count"].iloc[0]) if len(row) else 0.0)
    offsets = [j + (i - 1) * width for j in x]
    plt.bar(offsets, vals, width=width, label=clar_labels[i])

plt.xticks(x, request_order, rotation=20, ha="right")
plt.ylabel("Clarification count")
plt.title("Clarification behavior by request type")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "fig3b_clarification_by_request_type.png", dpi=300, bbox_inches="tight")
plt.savefig(OUT / "fig3b_clarification_by_request_type.pdf", bbox_inches="tight")
plt.close()

print("Wrote figures to:", OUT)
for p in sorted(OUT.iterdir()):
    print(p)
