"""Open-weight models the Studio can run, with OpenRouter prices (USD per 1M
tokens: input, cached input, output; checked 2026-11-25 from
openrouter.ai/api/v1/models).

The course's LM wrapper only knows OpenAI prices, so register() adds these to
its price table at startup. HW1 itself is not changed.
"""

from __future__ import annotations

OPEN_MODELS = {
    "openai/gpt-oss-120b": {"label": "gpt-oss-120b", "maker": "OpenAI (open weights)", "price": (0.05, 0.05, 0.25),
                            "size": "117B (5B active)", "local": "1 GPU (80 GB)"},
    "nvidia/nemotron-3-super-120b-a12b": {"label": "Nemotron 3 Super 120B", "maker": "NVIDIA", "price": (0.075, 0.075, 0.40),
                                          "tag": "call", "size": "120B (12B active)", "local": "1 GPU (80 GB)"},
    "google/gemma-4-31b-it": {"label": "Gemma 4 31B", "maker": "Google", "price": (0.20, 0.20, 0.40),
                              "size": "31B", "local": "1 workstation GPU"},
    "mistralai/mistral-small-2603": {"label": "Mistral Small 4", "maker": "Mistral", "price": (0.15, 0.15, 0.60),
                                     "size": "119B", "local": "1 workstation GPU"},  # model id = release 2603
    "amazon/ergo-1.0": {"label": "Amazon Ergo 1.0", "maker": "Amazon", "price": (1.00, 1.00, 3.00),  # listed 2026-12-01
                        "size": "1.1T (55B active)", "local": "GPU rack (~8 GPUs)"},
}


def register() -> None:
    from cs329z_hw1 import llm

    for model_id, info in OPEN_MODELS.items():
        llm.PRICES[model_id.rsplit("/", 1)[-1]] = info["price"]


def configure(session, model_id: str) -> None:
    """Per-model harness settings (today: the call tag)."""
    tag = OPEN_MODELS.get(model_id, {}).get("tag")
    if tag:
        session.use_call_tag(tag)
