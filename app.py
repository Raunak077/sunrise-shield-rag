"""Gradio chat UI. All logic lives in rag.py; this file only formats the output."""
import gradio as gr

from config import DISCLAIMER
from rag import guarded_answer


def chat_fn(message, history):
    try:
        answer, docs, status = guarded_answer(message)
    except Exception:
        return "The service is busy or hit a limit. Please try again in a minute."

    if status != "answered":
        return answer  # refusals: no sources, no disclaimer

    sources, seen = [], set()
    for d in docs:
        page = d.metadata.get("page")
        key = (d.metadata.get("source", "Unknown").split("/")[-1],
               page + 1 if page is not None else None)
        if key not in seen:
            seen.add(key)
            sources.append(key)
    src_lines = "\n".join(f"- {name}, page {p}" for name, p in sources)
    return f"{answer}\n\n**Sources:**\n{src_lines}\n\n{DISCLAIMER}"


demo = gr.ChatInterface(
    fn=chat_fn,
    title="Sunrise Shield Insurance Assistant",
    description="Answers come only from the Sunrise Shield handbook (a fictional demo document).",
    examples=[
        "What is the grace period for annual premium payment?",
        "What is the co-payment for customers aged 61 and above?",
        "Is dental treatment covered?",
        "What is the capital of France?",
    ],
)

if __name__ == "__main__":
    demo.launch()
