import pandas as pd
from pathlib import Path

IN = Path("results_gist_full_120_v3_merged_clean/gist_task_metrics.csv")
OUT = Path("paper_outputs")
TABLES = OUT / "tables"
LATEX = OUT / "latex"

TABLES.mkdir(parents=True, exist_ok=True)
LATEX.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(IN)
df["error"] = df["error"].fillna("")

# Stable display order
method_order = [
    "all_tools",
    "state_aware",
    "top_goal_cmtf",
    "semantic_goal_cmtf",
    "gist_cmtf",
    "gold_goal_cmtf",
]

model_order = [
    "us.anthropic.claude-opus-4-8",
    "us.anthropic.claude-sonnet-4-6",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "openai.gpt-oss-120b-1:0",
    "us.amazon.nova-premier-v1:0",
    "us.amazon.nova-2-lite-v1:0",
    "us.amazon.nova-pro-v1:0",
]

# -------------------------
# Table I: Benchmark composition
# -------------------------
task_comp = (
    df[["task_id", "request_type", "domain"]]
    .drop_duplicates()
    .groupby(["request_type", "domain"])
    .size()
    .reset_index(name="tasks")
)

request_counts = (
    df[["task_id", "request_type"]]
    .drop_duplicates()
    .groupby("request_type")
    .size()
    .reset_index(name="num_tasks")
)

domain_counts = (
    df[["task_id", "domain"]]
    .drop_duplicates()
    .groupby("domain")
    .size()
    .reset_index(name="num_tasks")
)

request_counts.to_csv(TABLES / "table_1_request_type_counts.csv", index=False)
domain_counts.to_csv(TABLES / "table_1_domain_counts.csv", index=False)
task_comp.to_csv(TABLES / "table_1_request_type_by_domain.csv", index=False)

# Manual compact benchmark table
benchmark_rows = []
for rt in ["explicit_goal", "ambiguous_goal", "missing_variable", "clarification_required"]:
    n = request_counts.loc[request_counts["request_type"] == rt, "num_tasks"]
    benchmark_rows.append({
        "request_type": rt,
        "num_tasks": int(n.iloc[0]) if len(n) else 0,
        "purpose": {
            "explicit_goal": "Clear user objective; no clarification should be needed.",
            "ambiguous_goal": "Multiple plausible symbolic goals from vague user request.",
            "missing_variable": "Goal is specified but required entity/permission/state variable is absent.",
            "clarification_required": "Correct next action is clarification before downstream tool exposure.",
        }[rt]
    })

benchmark_table = pd.DataFrame(benchmark_rows)
benchmark_table.to_csv(TABLES / "table_1_benchmark_composition.csv", index=False)

# -------------------------
# Table II: Main aggregate results by method
# -------------------------
summary_method = df.groupby("method").agg(
    n=("success", "size"),
    success=("success", "mean"),
    wrong_goal_execution=("wrong_goal_execution", "mean"),
    avg_tools_exposed=("avg_tools_exposed", "mean"),
    wrong_tools=("wrong_tools", "mean"),
    premature_exposure=("premature_exposure_count", "mean"),
    premature_call=("premature_call_count", "mean"),
    clarification_count=("clarification_count", "mean"),
    unnecessary_clarification=("unnecessary_clarification", "mean"),
    input_tokens=("input_tokens", "mean"),
    output_tokens=("output_tokens", "mean"),
    tokens=("tokens", "mean"),
).reset_index()

summary_method["method"] = pd.Categorical(summary_method["method"], categories=method_order, ordered=True)
summary_method = summary_method.sort_values("method")
summary_method.to_csv(TABLES / "table_2_main_results_by_method.csv", index=False)

# Rounded display version
summary_method_display = summary_method.copy()
for col in [
    "success", "wrong_goal_execution", "avg_tools_exposed", "wrong_tools",
    "premature_exposure", "premature_call", "clarification_count",
    "unnecessary_clarification", "input_tokens", "output_tokens", "tokens"
]:
    summary_method_display[col] = summary_method_display[col].round(3)

summary_method_display.to_csv(TABLES / "table_2_main_results_by_method_display.csv", index=False)

# -------------------------
# Table III: Request-type breakdown
# -------------------------
summary_request = df.groupby(["request_type", "method"]).agg(
    n=("success", "size"),
    success=("success", "mean"),
    wrong_goal_execution=("wrong_goal_execution", "mean"),
    avg_tools_exposed=("avg_tools_exposed", "mean"),
    clarification_count=("clarification_count", "mean"),
    unnecessary_clarification=("unnecessary_clarification", "mean"),
    tokens=("tokens", "mean"),
).reset_index()

summary_request["method"] = pd.Categorical(summary_request["method"], categories=method_order, ordered=True)
summary_request = summary_request.sort_values(["request_type", "method"])
summary_request.to_csv(TABLES / "table_3_results_by_request_type.csv", index=False)

summary_request_display = summary_request.copy()
for col in ["success", "wrong_goal_execution", "avg_tools_exposed", "clarification_count", "unnecessary_clarification", "tokens"]:
    summary_request_display[col] = summary_request_display[col].round(3)
summary_request_display.to_csv(TABLES / "table_3_results_by_request_type_display.csv", index=False)

# Compact request type table for paper: only key methods
key_methods = ["all_tools", "top_goal_cmtf", "semantic_goal_cmtf", "gist_cmtf", "gold_goal_cmtf"]
summary_request_compact = summary_request[summary_request["method"].astype(str).isin(key_methods)].copy()
summary_request_compact.to_csv(TABLES / "table_3_request_type_compact.csv", index=False)

# -------------------------
# Table IV: Per-model robustness
# -------------------------
summary_model_method = df.groupby(["model", "method"]).agg(
    n=("success", "size"),
    success=("success", "mean"),
    wrong_goal_execution=("wrong_goal_execution", "mean"),
    avg_tools_exposed=("avg_tools_exposed", "mean"),
    tokens=("tokens", "mean"),
).reset_index()

summary_model_method["model"] = pd.Categorical(summary_model_method["model"], categories=model_order, ordered=True)
summary_model_method["method"] = pd.Categorical(summary_model_method["method"], categories=method_order, ordered=True)
summary_model_method = summary_model_method.sort_values(["model", "method"])
summary_model_method.to_csv(TABLES / "table_4_model_method_full.csv", index=False)

model_success_wide = summary_model_method.pivot(index="model", columns="method", values="success").reset_index()
model_success_wide.to_csv(TABLES / "table_4_model_success_wide.csv", index=False)

model_success_display = model_success_wide.copy()
for col in model_success_display.columns:
    if col != "model":
        model_success_display[col] = model_success_display[col].round(3)
model_success_display.to_csv(TABLES / "table_4_model_success_wide_display.csv", index=False)

# -------------------------
# Appendix: Error breakdown
# -------------------------
error_counts = df["error"].value_counts(dropna=False).reset_index()
error_counts.columns = ["error", "count"]
error_counts.to_csv(TABLES / "appendix_error_breakdown.csv", index=False)

# -------------------------
# Goal layer metrics
# -------------------------
goal_cols = [
    "initial_goal_correct", "goal_correct", "wrong_goal_execution",
    "clarification_count", "unnecessary_clarification"
]
goal_summary = df.groupby("method").agg(
    n=("success", "size"),
    initial_goal_correct=("initial_goal_correct", "mean"),
    final_goal_correct=("goal_correct", "mean"),
    wrong_goal_execution=("wrong_goal_execution", "mean"),
    clarification_count=("clarification_count", "mean"),
    unnecessary_clarification=("unnecessary_clarification", "mean"),
).reset_index()

goal_summary["method"] = pd.Categorical(goal_summary["method"], categories=method_order, ordered=True)
goal_summary = goal_summary.sort_values("method")
goal_summary.to_csv(TABLES / "appendix_goal_layer_metrics.csv", index=False)

# -------------------------
# LaTeX tables
# -------------------------
def latex_table(dataframe, filename, caption, label, float_format="%.3f"):
    tex = dataframe.to_latex(
        index=False,
        escape=True,
        float_format=lambda x: float_format % x
    )
    tex = tex.replace("\\begin{table}", "\\begin{table}[t]")
    tex = tex.replace("\\toprule", "\\toprule")
    wrapped = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        + dataframe.to_latex(index=False, escape=True, float_format=lambda x: float_format % x)
        + "\\end{table}\n"
    )
    Path(filename).write_text(wrapped)

latex_table(
    benchmark_table,
    LATEX / "table_1_benchmark_composition.tex",
    "Benchmark composition by request type.",
    "tab:benchmark-composition"
)

latex_table(
    summary_method_display,
    LATEX / "table_2_main_results_by_method.tex",
    "Aggregate downstream performance by filtering method.",
    "tab:main-results"
)

latex_table(
    summary_request_compact.round(3),
    LATEX / "table_3_request_type_breakdown.tex",
    "Performance by request type for key methods.",
    "tab:request-type"
)

latex_table(
    model_success_display,
    LATEX / "table_4_model_robustness.tex",
    "Task success by model and method.",
    "tab:model-robustness"
)

latex_table(
    error_counts,
    LATEX / "appendix_error_breakdown.tex",
    "Error breakdown after cleaning infrastructure-corrupted rows.",
    "tab:error-breakdown"
)

print("Wrote tables to:", TABLES)
print("Wrote LaTeX tables to:", LATEX)

print("\n=== Main result summary ===")
print(summary_method_display.to_string(index=False))

print("\n=== Model success wide ===")
print(model_success_display.to_string(index=False))

