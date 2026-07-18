"""
app/main.py
------------
FastAPI entrypoint.

Phase 1 endpoints:
  POST /analyze               -> stateless: upload file, run cleaning/analysis/KPIs/charts
Phase 2 endpoints:
  POST /generate-report        -> stateless: Phase 1 + LLM insights/recommendations/summary
Phase 3 endpoints:
  POST /upload                 -> creates a session (Phase 1 only, cheap) for later chat/report use
  POST /chat                   -> ask a follow-up question about an uploaded dataset (tool-calling agent)
  POST /generate-professional-report -> builds the final .docx report for a session
  POST /generate-excel-dashboard -> builds a formula-driven .xlsx dashboard (KPIs, breakdown, trend + charts)
  GET  /charts/{name}          -> serve a generated chart image
  GET  /reports/{name}         -> download a generated .docx report or .xlsx dashboard

Run with:
  uvicorn app.main:app --reload
"""

import shutil
import sys
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.pipeline import run_phase1, run_full_pipeline
from utils.data_loader import DataLoadError
from utils.llm_client import LLMError
from utils.report_generator import build_report
from utils.excel_dashboard_generator import build_excel_dashboard, DashboardError
from agents.business_analyst_agent import BusinessAnalystAgent
from agents.chat_agent import ChatWithDataAgent
from agents.conversation_memory import ConversationMemory
from agents.tools import DataContext
from prompts.prompt_builder import get_chat_system_prompt
from app.session_store import create_session, get_session, SessionNotFoundError

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
CHARTS_DIR = BASE_DIR / "charts"
REPORTS_DIR = BASE_DIR / "reports"
UPLOAD_DIR.mkdir(exist_ok=True)
CHARTS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

app = FastAPI(title="AI Business Analyst Agent", version="0.3.0 (Phase 3)")


class ChatRequest(BaseModel):
    session_id: str
    message: str


class SessionRequest(BaseModel):
    session_id: str


class DashboardRequest(BaseModel):
    session_id: str
    category_column: str | None = None
    date_column: str | None = None


@app.get("/")
def root():
    return {
        "status": "ok",
        "phase": "3 - Agents / Conversation Memory / Chat with Data / Professional Report",
        "endpoints": [
            "/analyze (POST, multipart file) - stateless Phase 1",
            "/generate-report (POST, multipart file) - stateless Phase 1 + 2",
            "/upload (POST, multipart file) - creates a session for chat/report use",
            "/chat (POST, {session_id, message}) - ask follow-up questions about the data",
            "/generate-professional-report (POST, {session_id}) - builds the final .docx report",
            "/generate-excel-dashboard (POST, {session_id, category_column?, date_column?}) - builds a .xlsx dashboard",
            "/charts/{filename} (GET)",
            "/reports/{filename} (GET)",
        ],
    }


# ---- Phase 1 / 2: stateless, one-shot -------------------------------------

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    dest = UPLOAD_DIR / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = run_phase1(str(dest), charts_dir=str(CHARTS_DIR))
    except DataLoadError as e:
        raise HTTPException(status_code=400, detail=str(e))

    result.pop("cleaned_dataframe", None)
    result["chart_urls"] = [f"/charts/{Path(p).name}" for p in result["chart_paths"]]
    return result


@app.post("/generate-report")
async def generate_report(file: UploadFile = File(...)):
    dest = UPLOAD_DIR / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = run_full_pipeline(str(dest), charts_dir=str(CHARTS_DIR))
    except DataLoadError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))

    result.pop("cleaned_dataframe", None)
    result["chart_urls"] = [f"/charts/{Path(p).name}" for p in result["chart_paths"]]
    return result


# ---- Phase 3: stateful session, chat, final report -------------------------

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """Runs Phase 1 and stores the result as a session for later /chat or /generate-professional-report calls."""
    dest = UPLOAD_DIR / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        phase1_result = run_phase1(str(dest), charts_dir=str(CHARTS_DIR))
    except DataLoadError as e:
        raise HTTPException(status_code=400, detail=str(e))

    session = create_session(phase1_result)

    return {
        "session_id": session.session_id,
        "source_file": session.source_file,
        "cleaning_report": session.cleaning_report,
        "kpis": session.kpis,
        "chart_urls": [f"/charts/{Path(p).name}" for p in session.chart_paths],
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        session = get_session(req.session_id)
    except SessionNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    if session.memory is None:
        session.memory = ConversationMemory(system_prompt=get_chat_system_prompt())

    data_context = DataContext(df=session.df, analysis=session.analysis, kpis=session.kpis, charts_dir=str(CHARTS_DIR))
    agent = ChatWithDataAgent(data_context=data_context, memory=session.memory)

    try:
        result = agent.ask(req.message)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))

    chart_urls = [f"/charts/{Path(p).name}" for p in result["chart_paths"]]
    return {
        "response": result["text"],
        "chart_urls": chart_urls,
        "history": session.memory.history_for_display(),
    }


@app.post("/generate-professional-report")
async def generate_professional_report(req: SessionRequest):
    try:
        session = get_session(req.session_id)
    except SessionNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    if session.phase2_result is None:
        try:
            agent = BusinessAnalystAgent()
            session.phase2_result = agent.run(
                analysis=session.analysis,
                kpis=session.kpis,
                cleaning_notes=session.cleaning_report["cleaning_steps"],
            )
        except LLMError as e:
            raise HTTPException(status_code=502, detail=str(e))

    output_path = REPORTS_DIR / f"{session.session_id}.docx"
    build_report(
        source_file=session.source_file,
        kpis=session.kpis,
        analysis=session.analysis,
        cleaning_report=session.cleaning_report,
        chart_paths=session.chart_paths,
        insights=session.phase2_result["insights"],
        recommendations=session.phase2_result["recommendations"],
        executive_summary=session.phase2_result["executive_summary"],
        output_path=str(output_path),
    )

    return {
        "session_id": session.session_id,
        "report_url": f"/reports/{output_path.name}",
    }


@app.post("/generate-excel-dashboard")
async def generate_excel_dashboard(req: DashboardRequest):
    try:
        session = get_session(req.session_id)
    except SessionNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    output_path = REPORTS_DIR / f"{session.session_id}_dashboard.xlsx"
    try:
        included = build_excel_dashboard(
            session.df,
            str(output_path),
            category_column=req.category_column,
            date_column=req.date_column,
        )
    except DashboardError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "session_id": session.session_id,
        "dashboard_url": f"/reports/{output_path.name}",
        "included": included,
    }


@app.get("/charts/{filename}")
def get_chart(filename: str):
    path = CHARTS_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chart not found")
    return FileResponse(path)


@app.get("/reports/{filename}")
def get_report(filename: str):
    path = REPORTS_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    media_type = (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        if filename.endswith(".xlsx")
        else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    return FileResponse(path, media_type=media_type, filename=filename)
