"""
prompt_builder.py
--------------------
Loads the .txt prompt templates in this folder and fills them in with the
actual analysis/KPI data. Keeping prompts as plain text files (instead of
inline Python strings) makes them easy to tune without touching code.
"""

import json
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent


def _load(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text()


def _to_json(data: dict) -> str:
    return json.dumps(data, indent=2, default=str)


def get_system_prompt() -> str:
    return _load("system_prompt")


def get_chat_system_prompt() -> str:
    return _load("chat_system_prompt")


def build_insights_prompt(analysis: dict, kpis: dict, cleaning_notes: list[str]) -> str:
    template = _load("insights_prompt")
    return template.format(
        cleaning_notes="\n".join(f"- {step}" for step in cleaning_notes) or "None",
        analysis_json=_to_json(analysis),
        kpis_json=_to_json(kpis),
    )


def build_recommendations_prompt(kpis: dict, insights: dict) -> str:
    template = _load("recommendations_prompt")
    return template.format(
        kpis_json=_to_json(kpis),
        insights_json=_to_json(insights),
    )


def build_executive_summary_prompt(kpis: dict, insights: dict, recommendations: dict) -> str:
    template = _load("executive_summary_prompt")
    return template.format(
        kpis_json=_to_json(kpis),
        insights_json=_to_json(insights),
        recommendations_json=_to_json(recommendations),
    )
