"""
conversation_memory.py
-------------------------
Phase 3 - Conversation Memory.

Keeps the message history for one chat session, in the exact shape the
OpenAI API expects (system/user/assistant/tool messages), and trims it so
long conversations don't blow up the context window or cost.

This is in-memory and per-process — fine for a demo/single-instance
deployment. For production, swap the storage in SessionData (app/session_store.py)
for Redis/a database so history survives restarts and works across workers.
"""


class ConversationMemory:
    def __init__(self, system_prompt: str, max_turns: int = 12):
        """
        max_turns: how many user/assistant/tool exchanges to retain. Older
        messages are dropped (the system prompt is always kept).
        """
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.messages: list[dict] = [{"role": "system", "content": system_prompt}]

    def add_user(self, content: str):
        self.messages.append({"role": "user", "content": content})
        self._trim()

    def add_assistant(self, message: dict):
        """message must already be in OpenAI format: {role, content, [tool_calls]}"""
        self.messages.append(message)

    def add_tool_result(self, tool_call_id: str, content: str):
        self.messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": content})

    def attach_charts(self, chart_paths: list[str]):
        """Attaches generated chart image paths to the most recent final assistant message, for display only."""
        if not chart_paths:
            return
        for m in reversed(self.messages):
            if m["role"] == "assistant" and m.get("content"):
                m["chart_paths"] = chart_paths
                return

    def get_messages(self) -> list[dict]:
        """API-bound messages — strips the display-only 'chart_paths' key the UI attaches for rendering."""
        return [{k: v for k, v in m.items() if k != "chart_paths"} for m in self.messages]

    def history_for_display(self) -> list[dict]:
        """User-facing transcript (skips system/tool plumbing messages), including any generated chart paths."""
        return [
            {"role": m["role"], "content": m["content"], "chart_paths": m.get("chart_paths", [])}
            for m in self.messages
            if m["role"] in ("user", "assistant") and m.get("content")
        ]

    def _trim(self):
        # crude but effective: cap total non-system messages; a "turn" here
        # is roughly 2-4 messages (user, assistant w/ tool_calls, tool, assistant)
        max_messages = self.max_turns * 4
        if len(self.messages) > max_messages + 1:
            self.messages = [self.messages[0]] + self.messages[-max_messages:]
