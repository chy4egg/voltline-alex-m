"""Exercise 00: your first traced LLM call.

Implement `ask` so it sends `question` to the model and returns the answer text.
Then run it and find the trace in Langfuse:

    uv run python -m exercises.ex00_setup.hello "What does Voltline sell?"
"""

from __future__ import annotations

import sys

from langchain_core.runnables import RunnableConfig
from langfuse import model

from voltline.models import get_model  # noqa: F401
from voltline.observability import flush, run_config

SYSTEM_PROMPT = "You are a helpful assistant for Voltline, an electronics retailer. Answer in one or two sentences."


def ask(question: str, config: RunnableConfig | None = None) -> str:
    model = get_model()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    answer = model.invoke(
        messages,
        config=config,
    )
    return answer.text


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Say hello to the Voltline team."
    print(ask(q, config=run_config(session_id="ex00", tags=["ex00"])))
    flush()
