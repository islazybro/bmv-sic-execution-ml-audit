from importlib.resources import files
from pathlib import Path
import json


def config(name, override=None):
    source = Path(override) if override else files("reto_quant_v2") / "config" / f"{name}.json"
    return json.loads(source.read_text(encoding="utf-8"))


def profile(rules, name, budget=None):
    spec = rules["profiles"][name]
    low, high = min(spec["budgets"]), max(spec["budgets"])
    budget = low if budget is None else float(budget)
    if not low <= budget <= high:
        raise ValueError("INVALID_RISK_BUDGET")
    return budget, float(spec["ruin"])
