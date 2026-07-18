"""
pipeline.py
------------
Chains together Phase 1: Read -> Clean -> Analyze -> Charts -> KPIs, and
Phase 2: LLM Insights -> Recommendations -> Executive Summary.

This is what app/main.py calls for a given uploaded file.
"""

from pathlib import Path

from .data_loader import load_data, preview
from .data_cleaner import clean_data
from .data_analyzer import analyze_data
from .chart_generator import generate_charts
from .kpi_calculator import calculate_kpis


def run_phase1(file_path: str, charts_dir: str = "charts") -> dict:
    """Runs the full Phase 1 pipeline and returns a structured result dict."""
    raw_df = load_data(file_path)
    raw_preview = preview(raw_df)

    cleaned_df, cleaning_report = clean_data(raw_df)
    analysis = analyze_data(cleaned_df)
    kpis = calculate_kpis(cleaned_df)
    chart_paths = generate_charts(cleaned_df, analysis, output_dir=charts_dir)

    return {
        "source_file": Path(file_path).name,
        "raw_preview": raw_preview,
        "cleaning_report": cleaning_report.as_dict(),
        "analysis": analysis,
        "kpis": kpis,
        "chart_paths": chart_paths,
        "cleaned_dataframe": cleaned_df,  # kept in-memory for Phase 2/3, not JSON-serializable
    }


def run_phase2(phase1_result: dict, agent=None) -> dict:
    """
    Runs the LLM analysis stage on top of an existing Phase 1 result.
    Accepts an optional pre-built BusinessAnalystAgent (useful for reusing
    one client / for tests that inject a MockLLMClient).
    """
    from agents.business_analyst_agent import BusinessAnalystAgent

    agent = agent or BusinessAnalystAgent()
    return agent.run(
        analysis=phase1_result["analysis"],
        kpis=phase1_result["kpis"],
        cleaning_notes=phase1_result["cleaning_report"]["cleaning_steps"],
    )


def run_full_pipeline(file_path: str, charts_dir: str = "charts", agent=None) -> dict:
    """Runs Phase 1 then Phase 2 and returns the combined result."""
    phase1_result = run_phase1(file_path, charts_dir=charts_dir)
    phase2_result = run_phase2(phase1_result, agent=agent)
    return {**phase1_result, **phase2_result}


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python -m utils.pipeline <path_to_file> [--phase1-only]")
        sys.exit(1)

    if "--phase1-only" in sys.argv:
        result = run_phase1(sys.argv[1])
    else:
        result = run_full_pipeline(sys.argv[1])

    printable = {k: v for k, v in result.items() if k != "cleaned_dataframe"}
    print(json.dumps(printable, indent=2, default=str))
