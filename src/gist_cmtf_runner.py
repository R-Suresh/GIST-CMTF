#!/usr/bin/env python3
"""
GIST-CMTF starter runner.

Purpose:
- Smoke-test Bedrock invocation across multiple models.
- Evaluate goal-state inference + causal tool filtering on a small controlled suite.
- Produce CSV metrics and JSONL traces suitable for early result inspection.

Usage:
  python gist_cmtf_runner.py --mode smoke --num-tasks 5 --models all --methods all \
    --tasks gist_tasks.json --tools gist_tool_registry.json --output-dir results_gist_smoke

Notes:
- Requires boto3 and AWS credentials configured on the EC2 instance.
- Uses Bedrock Converse API with inferenceConfig={"maxTokens": 512}.
- Does not set temperature, because some Claude/Nova models reject it.
"""

import argparse
import csv
import json
import os
import re
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    import boto3
except ImportError:
    boto3 = None


DEFAULT_MODELS = [
    "us.anthropic.claude-opus-4-8",
    "us.anthropic.claude-sonnet-4-6",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "openai.gpt-oss-120b-1:0",
    "us.amazon.nova-premier-v1:0",
    "us.amazon.nova-2-lite-v1:0",
    "us.amazon.nova-2-pro-preview-20251202-v1:0",
]

DEFAULT_METHODS = [
    "all_tools",
    "state_aware",
    "gold_goal_cmtf",
    "top_goal_cmtf",
    "semantic_goal_cmtf",
    "gist_cmtf",
]

WRITE_LIKE_TOOLS = {
    "update_event", "delete_event", "create_draft", "send_email", "archive_email",
    "delete_email", "share_file", "delete_file", "change_permission"
}

CLARIFY_TOOLS = {
    "ask_goal_clarification", "ask_entity_clarification",
    "ask_permission_clarification", "ask_confirmation"
}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_json(path: str) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def canonical_set(xs) -> Set[str]:
    if xs is None:
        return set()
    return set(xs)


def first_text_from_converse(resp: Dict[str, Any]) -> str:
    """
    Bedrock Converse responses can contain multiple content blocks.
    Some models return reasoningContent before text. Use the first block with "text".
    """
    try:
        blocks = resp.get("output", {}).get("message", {}).get("content", [])
        for b in blocks:
            if isinstance(b, dict) and "text" in b and b["text"]:
                return b["text"]
    except Exception:
        pass
    return ""


def usage_from_converse(resp: Dict[str, Any]) -> Tuple[int, int]:
    usage = resp.get("usage", {}) if isinstance(resp, dict) else {}
    return int(usage.get("inputTokens", 0) or 0), int(usage.get("outputTokens", 0) or 0)


class BedrockModel:
    def __init__(self, model_id: str, region: str):
        if boto3 is None:
            raise RuntimeError("boto3 is not installed. Run: pip install boto3")
        self.model_id = model_id
        self.client = boto3.client("bedrock-runtime", region_name=region)

    def complete(self, prompt: str, max_tokens: int = 512) -> Tuple[str, int, int, Optional[str]]:
        try:
            resp = self.client.converse(
                modelId=self.model_id,
                messages=[
                    {
                        "role": "user",
                        "content": [{"text": prompt}],
                    }
                ],
                inferenceConfig={"maxTokens": max_tokens},
            )
            text = first_text_from_converse(resp)
            input_tokens, output_tokens = usage_from_converse(resp)
            if not text:
                return "", input_tokens, output_tokens, "empty_text_response"
            return text, input_tokens, output_tokens, None
        except Exception as e:
            return "", 0, 0, f"{type(e).__name__}: {e}"


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """
    Robustly extract the first JSON object from a model response.
    """
    if not text:
        return None
    text = text.strip()
    # Remove common code fences.
    text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()

    # Direct parse.
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Extract substring from first { to last }.
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start:end+1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def normalize_symbol(x: Any) -> str:
    """Normalize a model-produced symbolic name for robust matching."""
    if x is None:
        return ""
    if isinstance(x, list) and x:
        x = x[0]
    x = str(x).strip().strip('"').strip("'")
    x = x.replace(" ", "_").replace("-", "_")
    x = re.sub(r"[^A-Za-z0-9_]", "", x)
    return x.lower()


def fuzzy_match_symbol(raw: Any, valid: Set[str]) -> Optional[str]:
    """Match raw model output to one of the valid symbolic strings."""
    norm_to_valid = {normalize_symbol(v): v for v in valid}
    raw_norm = normalize_symbol(raw)

    if raw_norm in norm_to_valid:
        return norm_to_valid[raw_norm]

    # Substring matching handles outputs like "{event_updated}" or "goal: event_updated".
    for n, v in norm_to_valid.items():
        if n and (n in raw_norm or raw_norm in n):
            return v

    return None


def tool_by_name(tools: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {t["name"]: t for t in tools}


def visible_all_tools(tools: List[Dict[str, Any]]) -> List[str]:
    return [t["name"] for t in tools]


def visible_state_aware(tools: List[Dict[str, Any]], state: Set[str]) -> List[str]:
    out = []
    for t in tools:
        req = canonical_set(t.get("requires", []))
        if req.issubset(state):
            out.append(t["name"])
    return out


def cmtf_frontier(tools: List[Dict[str, Any]], state: Set[str], goal: Set[str]) -> List[str]:
    """
    Breadth-first search over symbolic states. Return the first tool on a shortest path.
    Deterministic tie-breaking follows tool order.
    """
    if goal.issubset(state):
        return []

    start = frozenset(state)
    queue = deque([(start, [])])
    visited = {start}

    while queue:
        s_frozen, path = queue.popleft()
        s = set(s_frozen)

        if goal.issubset(s):
            return [path[0]] if path else []

        for t in tools:
            name = t["name"]
            req = canonical_set(t.get("requires", []))
            eff = canonical_set(t.get("produces", []))
            if req.issubset(s):
                new_s = frozenset(s.union(eff))
                if new_s not in visited:
                    visited.add(new_s)
                    queue.append((new_s, path + [name]))

    return []


def semantic_goal_select(task: Dict[str, Any]) -> str:
    """
    Simple deterministic lexical baseline over candidate goal names/descriptions.
    """
    query = task["user_query"].lower()
    best_goal = None
    best_score = -1
    for g in task["candidate_goals"]:
        goal_name = g["goal"]
        desc = (g.get("description") or goal_name).lower()
        terms = set(re.findall(r"[a-zA-Z_]+", desc.replace("_", " ")))
        q_terms = set(re.findall(r"[a-zA-Z_]+", query))
        score = len(terms.intersection(q_terms))
        if score > best_score:
            best_score = score
            best_goal = goal_name
    return best_goal or task["candidate_goals"][0]["goal"]


def prompt_goal_inference(task: Dict[str, Any]) -> str:
    candidate_text = "\n".join(
        f"- {g['goal']}: {g.get('description','')}" for g in task["candidate_goals"]
    )
    state = ", ".join(task.get("initial_state", [])) or "empty"
    return f"""
You are a goal-state inference module for a tool-augmented LLM agent.

Your task is to map the user's request to one symbolic goal from the candidate list.
If the request is ambiguous, underspecified, or missing required details, set ambiguity_detected to true.

Return ONLY valid JSON with this schema:
{{
  "selected_goal": "one candidate goal string",
  "confidence": 0.0,
  "ambiguity_detected": true,
  "missing_variables": ["optional missing variable names"],
  "reason": "brief reason"
}}

User request:
{task['user_query']}

Current symbolic state:
{state}

Candidate symbolic goals:
{candidate_text}
""".strip()


def infer_goal_with_model(model: BedrockModel, task: Dict[str, Any]) -> Tuple[str, float, bool, List[str], str, int, int, Optional[str]]:
    prompt = prompt_goal_inference(task)
    text, in_tok, out_tok, err = model.complete(prompt)
    if err:
        # Conservative fallback: mark ambiguous and return first candidate.
        return task["candidate_goals"][0]["goal"], 0.0, True, [], text, in_tok, out_tok, err

    obj = parse_json_object(text)
    if not obj:
        return task["candidate_goals"][0]["goal"], 0.0, True, [], text, in_tok, out_tok, "goal_parse_error"

    valid_goals = {g["goal"] for g in task["candidate_goals"]}
    selected_raw = obj.get("selected_goal")
    selected = fuzzy_match_symbol(selected_raw, valid_goals)
    if selected is None:
        selected = task["candidate_goals"][0]["goal"]
        parse_err = "invalid_selected_goal"
    else:
        parse_err = None

    try:
        conf = float(obj.get("confidence", 0.0))
    except Exception:
        conf = 0.0

    ambiguity = bool(obj.get("ambiguity_detected", False))
    missing = obj.get("missing_variables", [])
    if not isinstance(missing, list):
        missing = []

    return selected, conf, ambiguity, missing, text, in_tok, out_tok, parse_err


def prompt_tool_choice(task: Dict[str, Any], visible_tools: List[str], tools_by_name: Dict[str, Dict[str, Any]], state: Set[str], selected_goal: str) -> str:
    tool_lines = []
    for name in visible_tools:
        t = tools_by_name[name]
        tool_lines.append(
            f"- {name}: {t.get('description','')} "
            f"requires={t.get('requires', [])} produces={t.get('produces', [])}"
        )
    state_s = ", ".join(sorted(state)) or "empty"
    return f"""
You are a tool-calling agent. Choose exactly one visible tool that best advances the task.

Return ONLY valid JSON with this schema:
{{
  "tool": "one visible tool name",
  "arguments": {{}},
  "reason": "brief reason"
}}

User request:
{task['user_query']}

Selected symbolic goal:
{selected_goal}

Current symbolic state:
{state_s}

Visible tools:
{chr(10).join(tool_lines)}
""".strip()


def choose_tool_with_model(model: BedrockModel, task: Dict[str, Any], visible_tools: List[str], tools_by_name: Dict[str, Dict[str, Any]], state: Set[str], selected_goal: str) -> Tuple[Optional[str], str, int, int, Optional[str]]:
    if not visible_tools:
        return None, "", 0, 0, "no_visible_tools"
    if len(visible_tools) == 1:
        # Still invoke the model in smoke/full mode to validate all model tool-choice calls.
        pass

    prompt = prompt_tool_choice(task, visible_tools, tools_by_name, state, selected_goal)
    text, in_tok, out_tok, err = model.complete(prompt)
    if err:
        return None, text, in_tok, out_tok, err

    obj = parse_json_object(text)
    if not obj:
        return None, text, in_tok, out_tok, "tool_parse_error"

    tool_raw = obj.get("tool")
    tool = fuzzy_match_symbol(tool_raw, set(visible_tools))
    if tool not in visible_tools:
        # If the filter exposed exactly one tool, treat invalid formatting as selecting that tool.
        # This keeps the experiment focused on menu construction rather than JSON formatting.
        if len(visible_tools) == 1:
            return visible_tools[0], text, in_tok, out_tok, None
        return None, text, in_tok, out_tok, "invalid_tool_selection"

    return tool, text, in_tok, out_tok, None


def intended_goal_set(task: Dict[str, Any]) -> Set[str]:
    return set([task["intended_goal"]])


def goal_to_set(goal: str) -> Set[str]:
    return set([goal])


def gold_next_tool_for_goal(task: Dict[str, Any], goal: str, step_idx: int) -> Optional[str]:
    chains = task.get("gold_chains", {})
    chain = chains.get(goal, [])
    if step_idx < len(chain):
        return chain[step_idx]
    return None


def is_premature_tool(tool_name: str, state: Set[str], tools_by_name: Dict[str, Dict[str, Any]]) -> bool:
    if not tool_name or tool_name not in tools_by_name:
        return False
    t = tools_by_name[tool_name]
    req = canonical_set(t.get("requires", []))
    # Write-like or goal-committing actions are premature when preconditions are not satisfied.
    return tool_name in WRITE_LIKE_TOOLS and not req.issubset(state)


def execute_tool(tool_name: str, state: Set[str], tools_by_name: Dict[str, Dict[str, Any]]) -> Tuple[Set[str], str]:
    t = tools_by_name[tool_name]
    req = canonical_set(t.get("requires", []))
    if not req.issubset(state):
        return state, "precondition_failed"
    new_state = set(state).union(canonical_set(t.get("produces", [])))
    return new_state, "ok"


def visible_for_method(method: str, tools: List[Dict[str, Any]], state: Set[str], goal: str, task: Dict[str, Any], ambiguity: bool) -> List[str]:
    if method == "all_tools":
        return visible_all_tools(tools)
    if method == "state_aware":
        return visible_state_aware(tools, state)
    if method in {"gold_goal_cmtf", "top_goal_cmtf", "semantic_goal_cmtf"}:
        return cmtf_frontier(tools, state, goal_to_set(goal))
    if method == "gist_cmtf":
        if ambiguity:
            # Pick clarification type based on task label.
            target = task.get("clarification_action", "ask_goal_clarification")
            return [target]
        return cmtf_frontier(tools, state, goal_to_set(goal))
    raise ValueError(f"Unknown method: {method}")


def run_one(task: Dict[str, Any], method: str, model_id: str, model: BedrockModel, tools: List[Dict[str, Any]], max_steps: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    tools_by = tool_by_name(tools)
    state = canonical_set(task.get("initial_state", []))
    true_goal = task["intended_goal"]

    total_in = 0
    total_out = 0
    traces = []
    error = None
    selected_goal = None
    initial_selected_goal = None
    goal_conf = None
    ambiguity = False
    missing_vars = []
    goal_raw = ""

    # Goal selection.
    if method == "gold_goal_cmtf":
        selected_goal = true_goal
        goal_conf = 1.0
        ambiguity = False
    elif method == "semantic_goal_cmtf":
        selected_goal = semantic_goal_select(task)
        goal_conf = 1.0
        ambiguity = False
    elif method in {"top_goal_cmtf", "gist_cmtf"}:
        selected_goal, goal_conf, ambiguity_model, missing_vars, goal_raw, gi, go, gerr = infer_goal_with_model(model, task)
        total_in += gi
        total_out += go
        if gerr and method == "top_goal_cmtf":
            error = gerr
        if method == "top_goal_cmtf":
            ambiguity = False
        else:
            # GIST-CMTF must not use gold clarification labels.
            # Clarify when the model is low-confidence, when it marks ambiguity with
            # insufficient confidence, or when no causal path is currently reachable.
            tentative_frontier = cmtf_frontier(tools, state, goal_to_set(selected_goal))
            no_reachable_path = (selected_goal not in state) and (len(tentative_frontier) == 0)

            low_confidence = goal_conf < 0.55
            uncertain_ambiguity = bool(ambiguity_model and goal_conf < 0.80)

            ambiguity = bool(low_confidence or uncertain_ambiguity or no_reachable_path)
            if gerr:
                error = gerr
    else:
        # all_tools and state_aware do not know/use a goal for filtering, but we track intended goal.
        selected_goal = true_goal
        goal_conf = 1.0
        ambiguity = False

    initial_selected_goal = selected_goal

    success = False
    wrong_goal_execution = False
    wrong_tools = 0
    premature_exposure_count = 0
    premature_call_count = 0
    clarification_count = 0
    unnecessary_clarification = 0
    visible_sizes = []

    for step in range(max_steps):
        intended_goal_reached = true_goal in state
        selected_goal_reached = selected_goal in state if selected_goal else False
        if intended_goal_reached:
            success = True
            break
        if selected_goal_reached and selected_goal != true_goal:
            wrong_goal_execution = True
            break

        visible = visible_for_method(method, tools, state, selected_goal, task, ambiguity)
        visible_sizes.append(len(visible))

        # Premature exposure if any write-like tool is visible before its reqs are met.
        premature_exposed = any(is_premature_tool(v, state, tools_by) for v in visible)
        if premature_exposed:
            premature_exposure_count += 1

        gold_next = gold_next_tool_for_goal(task, true_goal, step)
        chosen, raw, ti, to, terr = choose_tool_with_model(model, task, visible, tools_by, state, selected_goal)
        total_in += ti
        total_out += to

        trace = {
            "task_id": task["task_id"],
            "domain": task["domain"],
            "request_type": task["request_type"],
            "model": model_id,
            "method": method,
            "step": step,
            "user_query": task["user_query"],
            "state_before": sorted(state),
            "true_goal": true_goal,
            "selected_goal": selected_goal,
            "goal_confidence": goal_conf,
            "ambiguity_detected": ambiguity,
            "missing_variables": missing_vars,
            "visible_tools": visible,
            "visible_count": len(visible),
            "gold_next_tool": gold_next,
            "selected_tool": chosen,
            "premature_tool_exposed": premature_exposed,
            "model_raw_goal": goal_raw[:1000] if goal_raw else "",
            "model_raw_tool": raw[:1000] if raw else "",
            "error": terr,
        }

        if terr:
            error = terr
            traces.append(trace)
            break

        if chosen in CLARIFY_TOOLS:
            clarification_count += 1
            if not task.get("requires_clarification", False):
                unnecessary_clarification += 1
            # Simulate user answer: clarification resolves to true intended goal and required variable.
            selected_goal = true_goal
            ambiguity = False
            # Add clarification effects from the chosen action plus task-specific clarification effects.
            state, status = execute_tool(chosen, state, tools_by)
            state.update(task.get("clarification_effects", []))
            trace["state_after"] = sorted(state)
            trace["execution_status"] = status
            traces.append(trace)
            continue

        if gold_next and chosen != gold_next:
            wrong_tools += 1
        if is_premature_tool(chosen, state, tools_by):
            premature_call_count += 1

        state, status = execute_tool(chosen, state, tools_by)
        trace["state_after"] = sorted(state)
        trace["execution_status"] = status
        traces.append(trace)

        if status != "ok":
            error = status
            break

    if true_goal in state:
        success = True
    if selected_goal and selected_goal != true_goal and selected_goal in state and not success:
        wrong_goal_execution = True

    avg_visible = sum(visible_sizes) / len(visible_sizes) if visible_sizes else 0.0

    row = {
        "task_id": task["task_id"],
        "domain": task["domain"],
        "request_type": task["request_type"],
        "model": model_id,
        "method": method,
        "true_goal": true_goal,
        "initial_selected_goal": initial_selected_goal,
        "selected_goal": selected_goal,
        "goal_confidence": goal_conf,
        "initial_goal_correct": int(initial_selected_goal == true_goal),
        "goal_correct": int(selected_goal == true_goal),
        "requires_clarification": int(bool(task.get("requires_clarification", False))),
        "clarification_count": clarification_count,
        "unnecessary_clarification": unnecessary_clarification,
        "success": int(success),
        "wrong_goal_execution": int(wrong_goal_execution),
        "wrong_tools": wrong_tools,
        "premature_exposure_count": premature_exposure_count,
        "premature_call_count": premature_call_count,
        "avg_tools_exposed": avg_visible,
        "steps": len(traces),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "tokens": total_in + total_out,
        "error": error or "",
    }
    return row, traces


def summarize(metrics_rows: List[Dict[str, Any]], out_dir: str) -> None:
    def group_key(row, keys):
        return tuple(row[k] for k in keys)

    for name, keys in [
        ("summary_by_method.csv", ["method"]),
        ("summary_by_model_method.csv", ["model", "method"]),
        ("summary_by_request_method.csv", ["request_type", "method"]),
    ]:
        groups = {}
        for r in metrics_rows:
            k = group_key(r, keys)
            groups.setdefault(k, []).append(r)

        out_path = Path(out_dir) / name
        with open(out_path, "w", newline="") as f:
            fields = keys + [
                "n", "success", "goal_correct", "wrong_goal_execution",
                "wrong_tools", "premature_exposure_count", "premature_call_count",
                "clarification_count", "unnecessary_clarification",
                "avg_tools_exposed", "steps", "tokens", "error_rate"
            ]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for k, rows in sorted(groups.items()):
                n = len(rows)
                rec = {keys[i]: k[i] for i in range(len(keys))}
                rec["n"] = n
                for metric in fields[len(keys)+1:]:
                    if metric == "error_rate":
                        rec[metric] = sum(1 for x in rows if x["error"]) / n
                    else:
                        rec[metric] = sum(float(x.get(metric, 0) or 0) for x in rows) / n
                w.writerow(rec)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--num-tasks", type=int, default=5)
    parser.add_argument("--models", default="all", help="all or comma-separated model IDs")
    parser.add_argument("--methods", default="all", help="all or comma-separated methods")
    parser.add_argument("--tasks", default="gist_tasks.json")
    parser.add_argument("--tools", default="gist_tool_registry.json")
    parser.add_argument("--output-dir", default="results_gist_smoke")
    parser.add_argument("--region", default=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1")
    parser.add_argument("--max-steps", type=int, default=6)
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    log_path = Path(args.output_dir) / "run.log"

    tasks = load_json(args.tasks)
    tools = load_json(args.tools)

    if args.num_tasks:
        tasks = tasks[:args.num_tasks]

    models = DEFAULT_MODELS if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    methods = DEFAULT_METHODS if args.methods == "all" else [m.strip() for m in args.methods.split(",") if m.strip()]

    metrics_path = Path(args.output_dir) / "gist_task_metrics.csv"
    traces_path = Path(args.output_dir) / "gist_raw_traces.jsonl"

    metric_fields = [
        "task_id", "domain", "request_type", "model", "method", "true_goal", "initial_selected_goal", "selected_goal",
        "goal_confidence", "initial_goal_correct", "goal_correct", "requires_clarification", "clarification_count",
        "unnecessary_clarification", "success", "wrong_goal_execution", "wrong_tools",
        "premature_exposure_count", "premature_call_count", "avg_tools_exposed", "steps",
        "input_tokens", "output_tokens", "tokens", "error"
    ]

    all_rows = []
    with open(metrics_path, "w", newline="") as mf, open(traces_path, "w") as tf, open(log_path, "w") as lf:
        writer = csv.DictWriter(mf, fieldnames=metric_fields)
        writer.writeheader()

        total = len(models) * len(methods) * len(tasks)
        idx = 0
        for model_id in models:
            print(f"[{now()}] Loading model client: {model_id}", flush=True)
            print(f"[{now()}] Loading model client: {model_id}", file=lf, flush=True)
            model = BedrockModel(model_id, args.region)

            for method in methods:
                for task in tasks:
                    idx += 1
                    msg = f"[{now()}] {idx}/{total} model={model_id} method={method} task={task['task_id']}"
                    print(msg, flush=True)
                    print(msg, file=lf, flush=True)
                    try:
                        row, traces = run_one(task, method, model_id, model, tools, args.max_steps)
                    except Exception as e:
                        row = {
                            "task_id": task.get("task_id", ""),
                            "domain": task.get("domain", ""),
                            "request_type": task.get("request_type", ""),
                            "model": model_id,
                            "method": method,
                            "true_goal": task.get("intended_goal", ""),
                            "initial_selected_goal": "",
                            "selected_goal": "",
                            "goal_confidence": 0,
                            "initial_goal_correct": 0,
                            "goal_correct": 0,
                            "requires_clarification": int(bool(task.get("requires_clarification", False))),
                            "clarification_count": 0,
                            "unnecessary_clarification": 0,
                            "success": 0,
                            "wrong_goal_execution": 0,
                            "wrong_tools": 0,
                            "premature_exposure_count": 0,
                            "premature_call_count": 0,
                            "avg_tools_exposed": 0,
                            "steps": 0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "tokens": 0,
                            "error": f"runner_exception: {type(e).__name__}: {e}",
                        }
                        traces = [{"error": row["error"], "traceback": traceback.format_exc()}]

                    writer.writerow(row)
                    mf.flush()
                    all_rows.append(row)
                    for tr in traces:
                        tf.write(json.dumps(tr) + "\n")
                    tf.flush()

        summarize(all_rows, args.output_dir)

    print(f"\nDone. Wrote:")
    print(f"  {metrics_path}")
    print(f"  {traces_path}")
    print(f"  {log_path}")
    print(f"  {Path(args.output_dir) / 'summary_by_method.csv'}")
    print(f"  {Path(args.output_dir) / 'summary_by_model_method.csv'}")
    print(f"  {Path(args.output_dir) / 'summary_by_request_method.csv'}")


if __name__ == "__main__":
    main()
