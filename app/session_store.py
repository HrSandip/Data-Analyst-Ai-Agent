"""
session_store.py
-------------------
Phase 3 - lets the API remember a dataset (and its chat history) across
multiple requests, identified by a session_id, so the user doesn't have
to re-upload the file for every chat message or report request.

In-memory + single-process, which is fine for a demo/local deployment.
For production with multiple workers, replace SESSIONS with a shared
store (Redis, DB) — the DataFrame would need to be persisted (e.g.
parquet in blob storage) rather than kept in a Python dict.
"""

import uuid
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class SessionData:
    session_id: str
    source_file: str
    df: pd.DataFrame
    analysis: dict
    kpis: dict
    cleaning_report: dict
    chart_paths: list
    phase2_result: dict | None = None
    memory: object | None = None  # agents.conversation_memory.ConversationMemory, set lazily


SESSIONS: dict[str, SessionData] = {}


class SessionNotFoundError(Exception):
    pass


def create_session(phase1_result: dict) -> SessionData:
    session_id = str(uuid.uuid4())
    session = SessionData(
        session_id=session_id,
        source_file=phase1_result["source_file"],
        df=phase1_result["cleaned_dataframe"],
        analysis=phase1_result["analysis"],
        kpis=phase1_result["kpis"],
        cleaning_report=phase1_result["cleaning_report"],
        chart_paths=phase1_result["chart_paths"],
    )
    SESSIONS[session_id] = session
    return session


def get_session(session_id: str) -> SessionData:
    session = SESSIONS.get(session_id)
    if session is None:
        raise SessionNotFoundError(f"Unknown session_id '{session_id}'. Upload a file via /upload first.")
    return session
