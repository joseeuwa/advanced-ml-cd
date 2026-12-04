"""Serve CardiffNLP's fine-tuned RoBERTa classifier with ONNX Runtime."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ASSETS = Path(__file__).resolve().parent / "assets"
LABELS = ("negative", "neutral", "positive")


def normalize(text):
    words = text.split()
    return " ".join(
        "@user" if word.startswith("@") and len(word) > 1 else
        "http" if word.startswith("http") else word
        for word in words
    )


class SentimentModel:
    version = "cardiff-roberta-int8-f3ec4d0"

    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(ASSETS / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"),
                                      pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(ASSETS / "sentiment.onnx"),
                                            sess_options=options,
                                            providers=["CPUExecutionProvider"])

    def predict(self, texts):
        encodings = self.tokenizer.encode_batch([normalize(text) for text in texts])
        inputs = {
            "input_ids": np.asarray([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encodings], dtype=np.int64),
        }
        logits = self.session.run(["logits"], inputs)[0]
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores /= scores.sum(axis=1, keepdims=True)
        return [
            {"label": LABELS[int(row.argmax())], "confidence": round(float(row.max()), 6)}
            for row in scores
        ]
