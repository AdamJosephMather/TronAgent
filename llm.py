"""Model adapter. OpenRouter (OpenAI-compatible chat completions)."""

import os
import tronsecrets

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = tronsecrets.MODEL
if not MODEL:
    MODEL = "~deepseek/deepseek-flash-latest"

# Rough $/Mtoken for the "Estimated cost" tail in the prompt. Overridable.
INPUT_COST_PER_MTOK = 0.10
OUTPUT_COST_PER_MTOK = 0.40

# Hard ceiling on a single completion. The OpenAI SDK default is 600s;
# without this a hung upstream request blocks the single-threaded message
# loop and looks exactly like 'Tron ignored my message'.
# Overridable via env for slower reasoning models.
LLM_TIMEOUT_SECONDS = int(os.environ.get('TRON_LLM_TIMEOUT', '180'))
LLM_MAX_RETRIES = int(os.environ.get('TRON_LLM_MAX_RETRIES', '2'))


def complete(prompt) -> str:
    """Send the full prompt, return the raw model response text.

    prompt may be a plain string or an OpenAI content-parts list (text +
    image_url parts, as built by context.build) for multimodal prompts.
    """
    from openai import OpenAI  # imported lazily so tests don't need it

    api_key = tronsecrets.OPENROUTER_API_KEY
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(base_url=BASE_URL, api_key=api_key,
                   timeout=LLM_TIMEOUT_SECONDS,
                   max_retries=LLM_MAX_RETRIES)
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content or ""


def estimate_cost_usd(prompt_tokens: int, output_tokens: int = 0) -> float:
    return (prompt_tokens / 1e6) * INPUT_COST_PER_MTOK + (output_tokens / 1e6) * OUTPUT_COST_PER_MTOK
