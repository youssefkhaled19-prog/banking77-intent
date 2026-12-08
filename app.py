"""Gradio demo: type a customer message, see the predicted banking intent.

Run the notebook first (it saves the fine-tuned model to models/transformer), then:
    python app.py
and open the local URL it prints (usually http://127.0.0.1:7860).
"""
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(__file__).resolve().parent / "models" / "transformer"
if not MODEL_DIR.exists():
    raise SystemExit(f"No model found at {MODEL_DIR}. Run banking77_intent.ipynb first.")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
id2label = model.config.id2label


def predict(text: str) -> dict:
    if not text or not text.strip():
        return {}
    enc = tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        probs = model(**enc).logits.softmax(dim=-1)[0]
    top = probs.topk(5)
    return {id2label[int(i)].replace("_", " "): float(p) for p, i in zip(top.values, top.indices)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=2, label="Customer message", placeholder="e.g. My card still hasn't arrived"),
    outputs=gr.Label(num_top_classes=5, label="Predicted intent (top 5)"),
    title="Banking77 Intent Detection",
    description="Fine-tuned transformer that classifies a banking customer message into one of 77 intents.",
    examples=[
        ["My card still hasn't arrived, it's been two weeks."],
        ["Why was I charged a fee for withdrawing cash?"],
        ["I transferred money to my friend but she hasn't received it."],
        ["How do I top up my account using Apple Pay?"],
        ["The exchange rate on my last payment looks wrong."],
        ["I think someone has stolen my phone, what should I do?"],
    ],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
