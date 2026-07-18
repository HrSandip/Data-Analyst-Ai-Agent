"""
streamlit_app.py
--------------------
A single-page website that combines all three phases:

  Phase 1: upload -> clean -> analyze -> charts -> KPIs
  Phase 2: AI insights -> recommendations -> executive summary
  Phase 3: chat with the live data, download the professional .docx report

Runs as its own process (separate from the FastAPI app in app/main.py) and
calls the same underlying pipeline/agent code directly — no HTTP hop needed
since Streamlit and the pipeline run in the same Python process.

Run with:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import uuid
from pathlib import Path

import streamlit as st
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from utils.pipeline import run_phase1, run_phase2
from utils.llm_client import LLMError
from utils.report_generator import build_report
from utils.excel_dashboard_generator import build_excel_dashboard, DashboardError
from agents.tools import DataContext
from agents.chat_agent import ChatWithDataAgent
from agents.conversation_memory import ConversationMemory
from prompts.prompt_builder import get_chat_system_prompt

UPLOAD_DIR = BASE_DIR / "uploads"
CHARTS_DIR = BASE_DIR / "charts"
REPORTS_DIR = BASE_DIR / "reports"
for _dir in (UPLOAD_DIR, CHARTS_DIR, REPORTS_DIR):
    _dir.mkdir(exist_ok=True)

st.set_page_config(page_title="AI Business Analyst Agent", page_icon="📊", layout="wide")

# ---- session state ----------------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "phase1" not in st.session_state:
    st.session_state.phase1 = None
if "phase2" not in st.session_state:
    st.session_state.phase2 = None
if "memory" not in st.session_state:
    st.session_state.memory = None
if "chat_agent" not in st.session_state:
    st.session_state.chat_agent = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "dashboard_path" not in st.session_state:
    st.session_state.dashboard_path = None
if "dashboard_summary" not in st.session_state:
    st.session_state.dashboard_summary = None

# Suggested questions shown as quick-tap buttons in the Chat tab. Edit this
# list to change which questions appear — any natural-language question the
# agent's tools can answer works here.
SUGGESTED_QUESTIONS = [
    "What are the top 5 products by revenue?",
    "Which region has the highest profit margin?",
    "Show me the 5 largest single orders",
    "How did revenue trend by month?",
    "What's the correlation between quantity and revenue?",
    "Break down revenue by region and product",
    "What's the average order value?",
    "Which product has the most orders?",
    "Plot revenue by region as a bar chart",
    "Show me a pie chart of orders by category",
]

# ---- sidebar: upload + LLM status -------------------------------------------

st.title("📊 AI Business Analyst Agent")
st.caption("Upload business data → clean & analyze → AI insights → chat with your data → professional report")

with st.sidebar:
    st.header("1. Upload data")
    uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
    analyze_clicked = st.button("Analyze Data", type="primary", disabled=uploaded is None, width="stretch")

    st.divider()
    use_mock = os.getenv("USE_MOCK_LLM", "false").lower() == "true"
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    key_env_name = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}.get(provider, "OPENAI_API_KEY")
    has_key = bool(os.getenv(key_env_name))
    if use_mock:
        st.info("🧪 USE_MOCK_LLM=true — AI Insights/Chat/Report will return placeholder text.")
    elif has_key:
        st.success(f"✅ {provider.title()} API key detected.")
    else:
        st.warning(f"⚠️ No {key_env_name} set in .env (LLM_PROVIDER={provider}) — AI Insights, Chat, and Report generation will fail until you add one (or set USE_MOCK_LLM=true to test offline).")

    if st.session_state.phase1 is not None:
        st.divider()
        if st.button("🔄 Start over (clear session)", width="stretch"):
            for key in ("phase1", "phase2", "memory", "chat_agent"):
                st.session_state[key] = None
            st.rerun()

# ---- run phase 1 on click ----------------------------------------------------

if analyze_clicked and uploaded is not None:
    session_charts_dir = CHARTS_DIR / st.session_state.session_id
    session_charts_dir.mkdir(exist_ok=True)
    dest = UPLOAD_DIR / f"{st.session_state.session_id}_{uploaded.name}"
    dest.write_bytes(uploaded.getvalue())

    with st.spinner("Reading, cleaning, and analyzing your data..."):
        try:
            st.session_state.phase1 = run_phase1(str(dest), charts_dir=str(session_charts_dir))
            st.session_state.phase2 = None
            st.session_state.memory = None
            st.session_state.chat_agent = None
        except Exception as e:
            st.error(f"Failed to process file: {e}")

phase1 = st.session_state.phase1

if phase1 is None:
    st.info("👈 Upload a CSV or Excel file in the sidebar and click **Analyze Data** to get started.")
    st.stop()

# ---- main tabs ----------------------------------------------------------------

tab_overview, tab_charts, tab_insights, tab_chat, tab_report = st.tabs(
    ["📋 Overview & KPIs", "📈 Charts", "🧠 AI Insights", "💬 Chat with Data", "📄 Professional Report"]
)

# --- Tab 1: Overview & KPIs ---
with tab_overview:
    st.subheader(f"Source file: {phase1['source_file']}")

    col1, col2 = st.columns([1, 1.4])
    with col1:
        st.markdown("**Dataset shape**")
        st.write(f"{phase1['analysis']['shape']['rows']} rows x {phase1['analysis']['shape']['columns']} columns")
        st.markdown("**Data cleaning log**")
        for step in phase1["cleaning_report"]["cleaning_steps"]:
            st.markdown(f"- {step}")

    with col2:
        st.markdown("**Key metrics**")
        metrics = phase1["kpis"].get("metrics", {})
        if not metrics:
            st.write("No KPIs could be confidently detected from the column names in this dataset.")
        else:
            scalar_items = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
            cols = st.columns(2)
            for i, (k, v) in enumerate(scalar_items.items()):
                label = k.replace("_", " ").title()
                value = f"{v:,.2f}" if isinstance(v, (int, float)) else str(v)
                cols[i % 2].metric(label, value)

    st.markdown("**Raw data preview**")
    st.dataframe(phase1["raw_preview"]["head"], width="stretch")

# --- Tab 2: Charts ---
with tab_charts:
    if not phase1["chart_paths"]:
        st.write("No charts were generated for this dataset.")
    else:
        cols = st.columns(2)
        for i, path in enumerate(phase1["chart_paths"]):
            cols[i % 2].image(path, width="stretch")

# --- Tab 3: AI Insights ---
with tab_insights:
    if st.session_state.phase2 is None:
        if st.button("✨ Generate AI Insights, Recommendations & Executive Summary"):
            with st.spinner("Calling the LLM for insights, recommendations, and an executive summary..."):
                try:
                    st.session_state.phase2 = run_phase2(phase1)
                except LLMError as e:
                    st.error(str(e))

    phase2 = st.session_state.phase2
    if phase2:
        st.markdown("### Executive Summary")
        st.write(phase2["executive_summary"])

        st.markdown("### Key Insights")
        for item in phase2["insights"].get("key_insights", []):
            st.markdown(f"- {item}")

        patterns = phase2["insights"].get("notable_patterns", [])
        if patterns:
            st.markdown("### Notable Patterns")
            for item in patterns:
                st.markdown(f"- {item}")

        risks = phase2["insights"].get("risks", [])
        if risks:
            st.markdown("### Risks")
            for item in risks:
                st.markdown(f"- {item}")

        st.markdown("### Recommendations")
        for rec in phase2["recommendations"].get("recommendations", []):
            priority = str(rec.get("priority", "medium")).title()
            with st.expander(f"[{priority}] {rec.get('title', '')}"):
                st.write(rec.get("rationale", ""))
                if rec.get("expected_impact"):
                    st.write(f"**Expected impact:** {rec['expected_impact']}")

# --- Tab 4: Chat with Data ---
with tab_chat:
    if st.session_state.memory is None:
        st.session_state.memory = ConversationMemory(system_prompt=get_chat_system_prompt())

    chat_init_error = None
    if st.session_state.chat_agent is None:
        try:
            session_charts_dir = CHARTS_DIR / st.session_state.session_id
            data_context = DataContext(
                df=phase1["cleaned_dataframe"],
                analysis=phase1["analysis"],
                kpis=phase1["kpis"],
                charts_dir=str(session_charts_dir),
            )
            st.session_state.chat_agent = ChatWithDataAgent(data_context=data_context, memory=st.session_state.memory)
        except LLMError as e:
            chat_init_error = str(e)

    if chat_init_error:
        st.error(f"⚠️ Chat isn't available: {chat_init_error}")
    else:
        chat_mode = st.radio(
            "Mode",
            ["💬 Chat", "📊 Build Excel Dashboard"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if chat_mode == "📊 Build Excel Dashboard":
            st.caption(
                "Builds a downloadable .xlsx with a Raw Data table, a KPI summary, a category "
                "breakdown (with bar chart), and a monthly trend (with line chart). All numbers "
                "are live formulas, not hardcoded values — edit the data and the workbook "
                "recalculates in Excel."
            )
            df = phase1["cleaned_dataframe"]
            non_numeric_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

            col_a, col_b = st.columns(2)
            category_choice = col_a.selectbox(
                "Breakdown column (bar chart)", ["Auto-detect"] + non_numeric_cols
            )
            date_choice = col_b.selectbox(
                "Date column (trend chart)", ["Auto-detect"] + non_numeric_cols
            )

            if st.button("📊 Generate Dashboard"):
                with st.spinner("Building your dashboard..."):
                    try:
                        output_path = REPORTS_DIR / f"{st.session_state.session_id}_dashboard.xlsx"
                        included = build_excel_dashboard(
                            df,
                            str(output_path),
                            category_column=None if category_choice == "Auto-detect" else category_choice,
                            date_column=None if date_choice == "Auto-detect" else date_choice,
                        )
                        st.session_state.dashboard_path = str(output_path)
                        st.session_state.dashboard_summary = included
                    except DashboardError as e:
                        st.error(f"⚠️ {e}")

            if st.session_state.get("dashboard_path"):
                included = st.session_state.dashboard_summary
                st.success("Dashboard ready.")
                summary_lines = [f"- **Raw Data**: {included['raw_data_rows']} rows"]
                if included["kpi_summary"]:
                    summary_lines.append("- **KPI Summary**: totals/averages/min/max for every numeric column")
                if included["breakdown"]:
                    summary_lines.append(f"- **Breakdown**: by `{included['breakdown']}`, with bar chart")
                if included["trend"]:
                    summary_lines.append(f"- **Trend**: monthly, by `{included['trend']}`, with line chart")
                st.markdown("\n".join(summary_lines))
                with open(st.session_state.dashboard_path, "rb") as f:
                    st.download_button(
                        "⬇️ Download Dashboard (.xlsx)",
                        data=f.read(),
                        file_name="dashboard.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )
            continue_chat = False
        else:
            continue_chat = True

        if continue_chat:
            st.caption(
                "Ask questions like \"top 3 products by revenue\", \"average order value in the North region\", "
                "or \"correlation between quantity and cost\" — or ask it to plot/chart/visualize something "
                "(bar, line, pie, scatter, histogram, box) and it'll draw it right here."
            )

            st.markdown("**Quick questions:**")
            button_cols = st.columns(4)
            for i, question in enumerate(SUGGESTED_QUESTIONS):
                if button_cols[i % 4].button(question, key=f"suggested_q_{i}", use_container_width=True):
                    st.session_state.pending_question = question

            for turn in st.session_state.memory.history_for_display():
                with st.chat_message(turn["role"]):
                    st.write(turn["content"])
                    for chart_path in turn.get("chart_paths") or []:
                        if Path(chart_path).exists():
                            st.image(chart_path)

            typed_message = st.chat_input("Ask a question, or ask me to plot/chart something...")
            user_message = st.session_state.pending_question or typed_message
            st.session_state.pending_question = None

            if user_message:
                with st.chat_message("user"):
                    st.write(user_message)
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            result = st.session_state.chat_agent.ask(user_message)
                            reply_text, reply_charts = result["text"], result["chart_paths"]
                        except LLMError as e:
                            reply_text, reply_charts = f"⚠️ {e}", []
                    st.write(reply_text)
                    for chart_path in reply_charts:
                        if Path(chart_path).exists():
                            st.image(chart_path)

# --- Tab 5: Professional Report ---
with tab_report:
    st.write("Generates a polished .docx report: title page, KPI tables, embedded charts, insights, and a color-coded recommendations table.")

    if st.button("📄 Generate Professional Report"):
        if st.session_state.phase2 is None:
            with st.spinner("Running AI analysis first (insights/recommendations/summary)..."):
                try:
                    st.session_state.phase2 = run_phase2(phase1)
                except LLMError as e:
                    st.error(str(e))
                    st.stop()

        phase2 = st.session_state.phase2
        output_path = REPORTS_DIR / f"{st.session_state.session_id}.docx"
        with st.spinner("Building the report..."):
            build_report(
                source_file=phase1["source_file"],
                kpis=phase1["kpis"],
                analysis=phase1["analysis"],
                cleaning_report=phase1["cleaning_report"],
                chart_paths=phase1["chart_paths"],
                insights=phase2["insights"],
                recommendations=phase2["recommendations"],
                executive_summary=phase2["executive_summary"],
                output_path=str(output_path),
            )
        st.success("Report generated!")
        with open(output_path, "rb") as f:
            st.download_button(
                "⬇️ Download Report (.docx)",
                f,
                file_name=f"business_report_{Path(phase1['source_file']).stem}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
