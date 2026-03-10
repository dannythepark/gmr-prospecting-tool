"""
Async LLM calls to the Databricks Foundation Model API via SDK.
Runs in a thread pool to avoid blocking the event loop.
"""

import asyncio
import json
import time
import logging

from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

from sql import get_ws_client

logger = logging.getLogger("gmr-prospecting")

DEFAULT_MODEL = "databricks-claude-haiku-4-5"

# Per-token pricing ($ per token) for cost tracking
MODEL_PRICING = {
    "databricks-claude-haiku-4-5": {"input": 1.00 / 1_000_000, "output": 5.00 / 1_000_000, "label": "Claude Haiku 4.5"},
    "databricks-claude-sonnet-4-5": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000, "label": "Claude Sonnet 4.5"},
    "databricks-claude-opus-4-6": {"input": 15.00 / 1_000_000, "output": 75.00 / 1_000_000, "label": "Claude Opus 4.6"},
    "databricks-meta-llama-3-3-70b-instruct": {"input": 0.65 / 1_000_000, "output": 2.00 / 1_000_000, "label": "Llama 3.3 70B"},
    "databricks-gemini-2-5-pro": {"input": 2.50 / 1_000_000, "output": 15.00 / 1_000_000, "label": "Gemini 2.5 Pro"},
}


def get_available_models() -> list[dict]:
    """Return list of available models with pricing info."""
    return [
        {
            "id": model_id,
            "label": info["label"],
            "input_cost_per_million": round(info["input"] * 1_000_000, 2),
            "output_cost_per_million": round(info["output"] * 1_000_000, 2),
            "is_default": model_id == DEFAULT_MODEL,
        }
        for model_id, info in MODEL_PRICING.items()
    ]


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute cost based on model pricing. Falls back to Haiku pricing."""
    pricing = MODEL_PRICING.get(model, MODEL_PRICING[DEFAULT_MODEL])
    return round(input_tokens * pricing["input"] + output_tokens * pricing["output"], 6)


def _chat_sync(
    prompt: str,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 2000,
) -> tuple[str, int, int]:
    """Synchronous LLM call — runs in thread pool."""
    preview = prompt.replace("\n", " ")[:120]
    logger.info(f"LLM [{model}]: {preview}...")
    start = time.time()

    w = get_ws_client()
    resp = w.serving_endpoints.query(
        name=model,
        messages=[ChatMessage(role=ChatMessageRole.USER, content=prompt)],
        max_tokens=max_tokens,
    )

    text = resp.choices[0].message.content
    usage = resp.usage
    input_tokens = usage.prompt_tokens
    output_tokens = usage.completion_tokens
    elapsed = round(time.time() - start, 1)

    cost = compute_cost(model, input_tokens, output_tokens)
    logger.info(
        f"LLM OK [{elapsed}s] {input_tokens}in/{output_tokens}out tokens "
        f"${cost:.4f} — {preview[:60]}"
    )
    return text, input_tokens, output_tokens


# Sync version for batch notebook
chat = _chat_sync


async def chat_async(
    prompt: str,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 2000,
) -> tuple[str, int, int]:
    """Async wrapper — offloads blocking SDK call to thread pool."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _chat_sync, prompt, model, max_tokens)


def parse_json_response(text: str) -> dict:
    """Parse JSON from an LLM response, stripping code fences if present."""
    clean = text.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1] if "\n" in clean else clean[3:]
        clean = clean.rsplit("```", 1)[0]
    return json.loads(clean)
