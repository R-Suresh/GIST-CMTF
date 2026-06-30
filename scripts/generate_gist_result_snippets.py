import pandas as pd
from pathlib import Path

df = pd.read_csv("results_gist_full_120_v3_merged_clean/gist_task_metrics.csv")
out = Path("paper_outputs/results_snippets.txt")

s = df.groupby("method").agg(
    success=("success", "mean"),
    wrong_goal_execution=("wrong_goal_execution", "mean"),
    avg_tools_exposed=("avg_tools_exposed", "mean"),
    tokens=("tokens", "mean"),
).to_dict("index")

def pct(x):
    return f"{100*x:.1f}%"

gist = s["gist_cmtf"]
gold = s["gold_goal_cmtf"]
top = s["top_goal_cmtf"]
sem = s["semantic_goal_cmtf"]
all_tools = s["all_tools"]
state = s["state_aware"]

lines = []
lines.append("Paper-ready headline results")
lines.append("============================")
lines.append("")
lines.append(
    f"GIST-CMTF achieves {pct(gist['success'])} task success, compared with "
    f"{pct(all_tools['success'])} for all-tools exposure, "
    f"{pct(state['success'])} for state-aware filtering, "
    f"{pct(top['success'])} for top-goal CMTF, "
    f"{pct(sem['success'])} for semantic-goal CMTF, and "
    f"{pct(gold['success'])} for gold-goal CMTF."
)
lines.append("")
lines.append(
    f"GIST-CMTF reduces wrong-goal execution from {pct(top['wrong_goal_execution'])} under top-goal CMTF "
    f"to {pct(gist['wrong_goal_execution'])}, a relative reduction of "
    f"{100*(top['wrong_goal_execution']-gist['wrong_goal_execution'])/top['wrong_goal_execution']:.1f}%."
)
lines.append("")
lines.append(
    f"Relative to semantic-goal CMTF, GIST-CMTF reduces wrong-goal execution from "
    f"{pct(sem['wrong_goal_execution'])} to {pct(gist['wrong_goal_execution'])}, a relative reduction of "
    f"{100*(sem['wrong_goal_execution']-gist['wrong_goal_execution'])/sem['wrong_goal_execution']:.1f}%."
)
lines.append("")
lines.append(
    f"GIST-CMTF preserves minimal tool exposure, exposing {gist['avg_tools_exposed']:.1f} tool per step on average, "
    f"compared with {state['avg_tools_exposed']:.1f} for state-aware filtering and "
    f"{all_tools['avg_tools_exposed']:.1f} for all-tools exposure."
)
lines.append("")
lines.append(
    f"GIST-CMTF uses {gist['tokens']:.0f} tokens per task on average, compared with "
    f"{all_tools['tokens']:.0f} for all-tools exposure and {state['tokens']:.0f} for state-aware filtering."
)

out.write_text("\n".join(lines))
print(out.read_text())
