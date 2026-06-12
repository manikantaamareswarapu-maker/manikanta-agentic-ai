import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
from app.rag import load_index, rag_query, get_session_cost

index, chunks = load_index()


def chat(message, history):
    result = rag_query(message, index, chunks)

    if result["out_of_scope"]:
        reply = "I don't know, this doesn't seem to be covered in the book."
    else:
        reply = result["answer"]
        model_doesnt_know = (
            "don't have enough" in reply.lower() or
            "does not contain" in reply.lower() or
            "not mentioned" in reply.lower() or
            "cannot answer" in reply.lower()
        )
        if result["sources"] and "Sources:" not in reply and not model_doesnt_know:
            src = ", ".join(f"{s['source']} p.{s['page']}" for s in result["sources"])
            reply += f"\n\nSources: {src}"
        if model_doesnt_know:
            reply = "I don't know, this doesn't seem to be covered in the book."

    total = get_session_cost()
    reply += f"\n\n[Budget used: ${total:.4f} / $5.00]"
    return reply


header_html = """
<style>
.header-box { display: flex; align-items: center; gap: 16px; padding: 20px 0 16px 0; border-bottom: 1px solid #2a2a2a; margin-bottom: 20px; }
.logo-circle { width: 52px; height: 52px; border-radius: 14px; background: linear-gradient(135deg, #6366f1, #8b5cf6); display: flex; align-items: center; justify-content: center; font-size: 24px; }
.header-text h1 { font-size: 28px !important; font-weight: 700 !important; color: #a78bfa !important; margin: 0 !important; padding: 0 !important; }
.header-text p { font-size: 13px !important; color: #555 !important; margin: 4px 0 0 0 !important; }
footer { display: none !important; }
</style>
<div class="header-box">
    <div class="logo-circle">🧠</div>
    <div class="header-text">
        <h1>Manikanta AI</h1>
        <p>Powered by Dive into Deep Learning · Ask anything from the textbook</p>
    </div>
</div>
"""

with gr.Blocks(title="Manikanta AI") as demo:
    gr.HTML(header_html)
    gr.ChatInterface(
        fn=chat,
        examples=[
            "What is dropout and what problem does it address?",
            "What are vanishing gradients and why are they a problem?",
            "What are the three gates in an LSTM?",
            "What makes the Transformer different from RNNs?",
            "What is the current price of NVIDIA stock?",
        ],
        submit_btn="Send ➤",
    )

if __name__ == "__main__":
    demo.launch(server_port=7860)