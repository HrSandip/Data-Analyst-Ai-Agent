"""
chat_agent.py
---------------
Phase 3 - Chat with Data.

Runs a standard OpenAI function-calling loop: ask the model, if it wants
to call a tool then execute it against the live DataContext and feed the
result back, repeat until the model returns a final text answer (or the
iteration cap is hit, to guarantee the request always terminates).
"""

import json

from agents.tools import DataContext, ToolError, TOOLS_SCHEMA
from utils.llm_client import get_llm_client

MAX_TOOL_ITERATIONS = 5


class ChatAgentError(Exception):
    pass


class ChatWithDataAgent:
    def __init__(self, data_context: DataContext, memory, llm_client=None):
        self.data_context = data_context
        self.memory = memory
        self.llm = llm_client or get_llm_client()

    def ask(self, user_message: str) -> dict:
        """
        Sends a user message through the tool-calling loop and returns
        {"text": final reply, "chart_paths": [any charts generated along the way]}.
        """
        self.memory.add_user(user_message)
        chart_paths: list[str] = []

        for _ in range(MAX_TOOL_ITERATIONS):
            assistant_msg = self.llm.chat(messages=self.memory.get_messages(), tools=TOOLS_SCHEMA)
            self.memory.add_assistant(assistant_msg)

            tool_calls = assistant_msg.get("tool_calls")
            if not tool_calls:
                text = assistant_msg.get("content") or "(no response)"
                self.memory.attach_charts(chart_paths)
                return {"text": text, "chart_paths": chart_paths}

            for call in tool_calls:
                fn_name = call["function"]["name"]
                raw_args = call["function"].get("arguments") or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}

                try:
                    result = self.data_context.call_tool(fn_name, args)
                    if fn_name == "generate_chart" and result.get("chart_path"):
                        chart_paths.append(result["chart_path"])
                except ToolError as e:
                    result = {"error": str(e)}
                except TypeError as e:
                    # e.g. model passed a wrong/missing argument name
                    result = {"error": f"Invalid arguments for {fn_name}: {e}"}

                self.memory.add_tool_result(call["id"], json.dumps(result, default=str))

        text = (
            "I wasn't able to finish answering that within the allotted tool calls — "
            "try asking a more specific or narrower question."
        )
        self.memory.attach_charts(chart_paths)
        return {"text": text, "chart_paths": chart_paths}
