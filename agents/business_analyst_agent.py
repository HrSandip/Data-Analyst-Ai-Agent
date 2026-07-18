"""
business_analyst_agent.py
----------------------------
Phase 2 - LLM Integration -> Business Insights -> Recommendations -> Executive Summary

Takes the structured output of Phase 1 (analysis + kpis + cleaning_report) and
runs three grounded LLM calls in sequence, each one building on the last:

    analysis + kpis  -->  insights
    kpis + insights  -->  recommendations
    kpis + insights + recommendations  -->  executive summary

Each call is a separate, focused prompt rather than one giant prompt — this
keeps outputs more reliable and lets each step reference the previous step's
actual output instead of re-deriving it.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from prompts.prompt_builder import (
    get_system_prompt,
    build_insights_prompt,
    build_recommendations_prompt,
    build_executive_summary_prompt,
)
from utils.llm_client import get_llm_client, LLMError


class BusinessAnalystAgent:
    def __init__(self, llm_client=None):
        self.llm = llm_client or get_llm_client()
        self.system_prompt = get_system_prompt()

    def generate_insights(self, analysis: dict, kpis: dict, cleaning_notes: list[str]) -> dict:
        prompt = build_insights_prompt(analysis, kpis, cleaning_notes)
        return self.llm.complete(system=self.system_prompt, user=prompt, json_mode=True)

    def generate_recommendations(self, kpis: dict, insights: dict) -> dict:
        prompt = build_recommendations_prompt(kpis, insights)
        return self.llm.complete(system=self.system_prompt, user=prompt, json_mode=True)

    def generate_executive_summary(self, kpis: dict, insights: dict, recommendations: dict) -> str:
        prompt = build_executive_summary_prompt(kpis, insights, recommendations)
        return self.llm.complete(system=self.system_prompt, user=prompt, json_mode=False)

    def run(self, analysis: dict, kpis: dict, cleaning_notes: list[str]) -> dict:
        """Runs the full Phase 2 chain and returns everything together."""
        try:
            insights = self.generate_insights(analysis, kpis, cleaning_notes)
            recommendations = self.generate_recommendations(kpis, insights)
            executive_summary = self.generate_executive_summary(kpis, insights, recommendations)
        except LLMError as e:
            # Surface a clean error rather than a raw stack trace to API/CLI callers
            raise LLMError(f"Phase 2 (LLM analysis) failed: {e}") from e

        return {
            "insights": insights,
            "recommendations": recommendations,
            "executive_summary": executive_summary,
        }


if __name__ == "__main__":
    import json

    if len(sys.argv) < 2:
        print("Usage: python -m agents.business_analyst_agent <path_to_file>")
        sys.exit(1)

    from utils.pipeline import run_phase1

    phase1_result = run_phase1(sys.argv[1])
    agent = BusinessAnalystAgent()
    phase2_result = agent.run(
        analysis=phase1_result["analysis"],
        kpis=phase1_result["kpis"],
        cleaning_notes=phase1_result["cleaning_report"]["cleaning_steps"],
    )
    print(json.dumps(phase2_result, indent=2, default=str))
