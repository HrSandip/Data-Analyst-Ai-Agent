"""
llm_client.py
---------------
Thin wrapper around OpenAI-Chat-Completions-compatible APIs.

Supports three real providers, all through the same `openai` Python
package (each ships an official or well-documented OpenAI-compatible
endpoint, so no separate SDK is needed):

    - OpenAI directly            (OpenAILLMClient)
    - Google Gemini, free tier   (GeminiLLMClient)
    - Groq, free tier            (GroqLLMClient)

Also ships a MockLLMClient with the exact same interface, so the rest of
the pipeline (prompt building, JSON parsing, report assembly) can be
developed and tested without any API key or network access. Switch to
it by setting USE_MOCK_LLM=true in your .env.

Which real provider is used is controlled by LLM_PROVIDER in .env:
    LLM_PROVIDER=openai   (default)
    LLM_PROVIDER=gemini
    LLM_PROVIDER=groq
"""

import json
import os

from dotenv import load_dotenv

load_dotenv()


class LLMError(Exception):
    """Raised for missing credentials or malformed LLM responses."""


class ChatCompletionsLLMClient:
    """
    Base class for any provider reachable through the OpenAI Chat
    Completions wire format. Subclasses just set the class attributes
    below and, for non-OpenAI providers, a base_url.
    """

    PROVIDER_NAME = "OpenAI"
    ENV_KEY_NAME = "OPENAI_API_KEY"
    ENV_MODEL_NAME = "OPENAI_MODEL"
    DEFAULT_MODEL = "gpt-4o-mini"
    BASE_URL: str | None = None  # None = OpenAI's default endpoint
    GET_KEY_URL = "https://platform.openai.com/api-keys"
    BILLING_URL = "https://platform.openai.com/settings/organization/billing"
    LIMITS_URL = "https://platform.openai.com/settings/organization/limits"
    MODELS_URL = "https://platform.openai.com/docs/models"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise LLMError("The 'openai' package is not installed. Run: pip install openai") from e

        key = api_key or os.getenv(self.ENV_KEY_NAME)
        if not key:
            raise LLMError(
                f"{self.ENV_KEY_NAME} is not set. Get a free key at {self.GET_KEY_URL} and "
                f"add it to your .env file, e.g. {self.ENV_KEY_NAME}=..., or set "
                f"USE_MOCK_LLM=true to develop offline."
            )

        self.model = model or os.getenv(self.ENV_MODEL_NAME, self.DEFAULT_MODEL)
        client_kwargs = {"api_key": key}
        if self.BASE_URL:
            client_kwargs["base_url"] = self.BASE_URL
        self.client = OpenAI(**client_kwargs)

    def _translate_error(self, e: Exception) -> LLMError:
        """Turns the provider's own exception types into a friendly, actionable LLMError."""
        import openai

        if isinstance(e, openai.NotFoundError):
            return LLMError(
                f"{self.PROVIDER_NAME} returned 404: the model '{self.model}' doesn't exist "
                f"or is no longer available (providers retire model names over time). Set "
                f"{self.ENV_MODEL_NAME} in your .env to a currently-supported model name — "
                f"check {self.MODELS_URL} for the current list."
            )
        if isinstance(e, openai.AuthenticationError):
            return LLMError(
                f"{self.PROVIDER_NAME} rejected your API key (authentication error). "
                f"Double-check {self.ENV_KEY_NAME} in your .env file — it may be invalid, "
                f"revoked, or have a typo/extra whitespace."
            )
        if isinstance(e, openai.RateLimitError):
            # Covers both "insufficient_quota" (no billing/credits) and true rate limiting.
            if "insufficient_quota" in str(e) or "quota" in str(e).lower():
                return LLMError(
                    f"{self.PROVIDER_NAME} reports insufficient quota on this account "
                    f"(error 429). The API key is valid but the account has no billing "
                    f"set up or no remaining credit/quota left — it is not a code problem. "
                    f"Check {self.BILLING_URL}, or set USE_MOCK_LLM=true in .env to keep "
                    f"developing without live API calls."
                )
            return LLMError(
                f"{self.PROVIDER_NAME} rate-limited this request (429). You're sending "
                f"requests faster than your plan allows — wait a moment and try again, "
                f"or check your limits at {self.LIMITS_URL}."
            )
        if isinstance(e, openai.APIConnectionError):
            return LLMError(f"Couldn't reach the {self.PROVIDER_NAME} API — check your internet connection. ({e})")
        if isinstance(e, openai.APIError):
            return LLMError(f"{self.PROVIDER_NAME} API error: {e}")
        return LLMError(f"Unexpected error calling {self.PROVIDER_NAME}: {e}")

    def complete(self, system: str, user: str, json_mode: bool = False, temperature: float = 0.3):
        """
        Sends a system+user message to the model.
        Returns a parsed dict if json_mode=True, otherwise the raw text string.
        """
        import openai

        kwargs = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                **kwargs,
            )
        except openai.OpenAIError as e:
            raise self._translate_error(e) from e

        content = response.choices[0].message.content

        if json_mode:
            try:
                return json.loads(content)
            except json.JSONDecodeError as e:
                raise LLMError(f"Model did not return valid JSON: {e}\nRaw response: {content}") from e

        return content

    def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.3) -> dict:
        """
        Multi-turn chat with optional function-calling tools. Returns the
        assistant message in a plain-dict shape:
            {"role": "assistant", "content": str | None, "tool_calls": list | None}
        `tool_calls`, when present, is already in the shape the OpenAI-wire
        format expects to receive back on the next turn.
        """
        import openai

        kwargs = {}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=messages,
                **kwargs,
            )
        except openai.OpenAIError as e:
            raise self._translate_error(e) from e

        msg = response.choices[0].message

        tool_calls = None
        if msg.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]

        result = {"role": "assistant", "content": msg.content}
        if tool_calls:
            result["tool_calls"] = tool_calls
        return result


class OpenAILLMClient(ChatCompletionsLLMClient):
    """OpenAI's own API — no base_url override, uses the class defaults above."""


class GeminiLLMClient(ChatCompletionsLLMClient):
    """
    Google Gemini, via Google's official OpenAI-compatibility endpoint
    (https://ai.google.dev/gemini-api/docs/openai). Reuses all the request/
    response/error-handling logic above unchanged — only the endpoint,
    key, and default model differ.

    Get a free API key (no credit card required) at https://aistudio.google.com/app/apikey.
    Gemini's free tier covers the Flash models used here, within daily/per-minute quotas.
    """

    PROVIDER_NAME = "Gemini"
    ENV_KEY_NAME = "GEMINI_API_KEY"
    ENV_MODEL_NAME = "GEMINI_MODEL"
    DEFAULT_MODEL = "gemini-3.5-flash"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
    GET_KEY_URL = "https://aistudio.google.com/app/apikey"
    BILLING_URL = "https://aistudio.google.com/app/apikey (check your quota/plan there)"
    LIMITS_URL = "https://ai.google.dev/gemini-api/docs/rate-limits"
    MODELS_URL = "https://ai.google.dev/gemini-api/docs/models"


class GroqLLMClient(ChatCompletionsLLMClient):
    """
    Groq — free tier (no credit card), fast open-weight models (Llama,
    Qwen, etc.) served on Groq's own LPU hardware, via their OpenAI-
    compatible endpoint. Handy fallback if Gemini's key/project setup is
    giving you trouble, since it's a completely separate account/key.

    Get a free API key (no credit card required) at https://console.groq.com/keys.
    """

    PROVIDER_NAME = "Groq"
    ENV_KEY_NAME = "GROQ_API_KEY"
    ENV_MODEL_NAME = "GROQ_MODEL"
    DEFAULT_MODEL = "llama-3.3-70b-versatile"
    BASE_URL = "https://api.groq.com/openai/v1"
    GET_KEY_URL = "https://console.groq.com/keys"
    BILLING_URL = "https://console.groq.com/settings/billing (free tier has no billing to set up)"
    LIMITS_URL = "https://console.groq.com/docs/rate-limits"
    MODELS_URL = "https://console.groq.com/docs/models"


class MockLLMClient:
    """
    Deterministic, offline stand-in for OpenAILLMClient. Produces
    plausible-shaped output derived from the actual prompt content so you
    can verify the pipeline wiring without spending API calls.
    """

    def complete(self, system: str, user: str, json_mode: bool = False, temperature: float = 0.3):
        if json_mode:
            if "expected_impact" in user:  # this is the recommendations prompt
                return {
                    "recommendations": [
                        {
                            "title": "[MOCK] Investigate top revenue driver",
                            "rationale": "[MOCK] Derived from the highest-revenue segment in the KPI data.",
                            "priority": "high",
                            "expected_impact": "[MOCK] Potential margin improvement if replicated.",
                        },
                        {
                            "title": "[MOCK] Address month-over-month decline",
                            "rationale": "[MOCK] Based on the latest trend figures.",
                            "priority": "medium",
                            "expected_impact": "[MOCK] Stabilize revenue trajectory.",
                        },
                    ]
                }
            # otherwise assume it's the insights prompt
            return {
                "key_insights": [
                    "[MOCK] Insight generated offline — replace by setting a real OPENAI_API_KEY.",
                ],
                "notable_patterns": [
                    "[MOCK] Pattern placeholder.",
                ],
                "risks": [],
            }

        return (
            "[MOCK EXECUTIVE SUMMARY] This is placeholder text generated by MockLLMClient "
            "because USE_MOCK_LLM=true or no API key was configured. Set OPENAI_API_KEY in "
            "your .env and USE_MOCK_LLM=false to generate a real, data-grounded summary."
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.3) -> dict:
        """
        Scripted stand-in for the tool-calling loop: on the first turn (no
        prior tool result in the conversation) it calls the first available
        tool; once a tool result is present, it returns a canned final
        answer referencing that result. Lets the whole agent loop be
        exercised offline.
        """
        already_called_tool = any(m["role"] == "tool" for m in messages)

        if tools and not already_called_tool:
            first_tool = tools[0]["function"]["name"]
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "mock_call_1",
                        "type": "function",
                        "function": {"name": first_tool, "arguments": "{}"},
                    }
                ],
            }

        last_tool_content = next((m["content"] for m in reversed(messages) if m["role"] == "tool"), "")
        return {
            "role": "assistant",
            "content": f"[MOCK] Based on the tool result ({last_tool_content[:80]}...), here's a placeholder answer.",
        }


def get_llm_client():
    """
    Factory: returns a MockLLMClient if USE_MOCK_LLM=true, otherwise a
    real client for whichever provider LLM_PROVIDER names (default: openai).
    """
    if os.getenv("USE_MOCK_LLM", "false").lower() == "true":
        return MockLLMClient()

    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider == "gemini":
        return GeminiLLMClient()
    if provider == "groq":
        return GroqLLMClient()
    if provider == "openai":
        return OpenAILLMClient()
    raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Use 'openai', 'gemini', or 'groq' (or set USE_MOCK_LLM=true).")
