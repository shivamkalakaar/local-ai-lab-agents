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

# Models tested only in the harness benchmark, on our own GPUs. They are not offered in the Studio.
# Prices checked 2026-12-10 from openrouter.ai/api/v1/models (used only for cost estimates).
BENCHMARK_MODELS = {
    "nvidia/nemotron-3.5-lightning": {"label": "Nemotron 3.5 Lightning 30B-A3B", "maker": "NVIDIA",
                                      "price": (0.025, 0.005, 0.10), "tag": "call", "size": "30B (3B active)",
                                      "local": "1 workstation GPU"},  # llama.cpp b13146 turns <tool_call> into junk text (smoke 2115647)
    "qwen/qwen4-35b-a3b": {"label": "Qwen4 35B-A3B", "maker": "Qwen (Alibaba)", "price": (0.024, 0.0012, 0.144),
                           "size": "35B (3B active)", "local": "1 workstation GPU (4-bit)"},
    "qwen/qwen3.8-27b": {"label": "Qwen3.8 27B", "maker": "Qwen (Alibaba)", "price": (0.06, 0.059, 1.96),
                         "size": "27B", "local": "1 workstation GPU"},
    "google/gemma-4-26b-a4b-it": {"label": "Gemma 4 26B A4B", "maker": "Google", "price": (0.09, 0.045, 0.27),
                                  "size": "26B (4B active)", "local": "1 workstation GPU"},
    "nvidia/nemotron-3.5-super-vl": {"label": "Nemotron 3.5 Super VL 120B-A12B", "maker": "NVIDIA",
                                     "price": (0.15, 0.02, 0.47), "size": "120B (12B active)",
                                     "local": "2 workstation GPUs (4-bit)"},
}
ALL_MODELS = {**OPEN_MODELS, **BENCHMARK_MODELS}


def register() -> None:
    from cs329z_hw1 import llm

    for model_id, info in OPEN_MODELS.items():
        llm.PRICES[model_id.rsplit("/", 1)[-1]] = info["price"]


def configure(session, model_id: str) -> None:
    """Per-model harness settings (today: the call tag)."""
    tag = OPEN_MODELS.get(model_id, {}).get("tag")
    if tag:
        session.use_call_tag(tag)
