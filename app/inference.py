"""Lightweight ONNX Runtime inference engine for Render deployment (no PyTorch required)."""

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from src.text_utils import combine_title_and_text


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class FakeNewsOnnxPredictor:
    """Loads quantized ONNX model and fast Rust tokenizer for low-RAM inference."""

    def __init__(self, deploy_dir: Path = Path("artifacts/deploy")):
        self.deploy_dir = deploy_dir
        self.ready = False
        self.error: str | None = None
        self.session: ort.InferenceSession | None = None
        self.tokenizer: Tokenizer | None = None
        self.meta: dict = {}
        self.max_length = 256
        self._load()

    def _load(self) -> None:
        meta_path = self.deploy_dir / "deploy_meta.json"
        tok_path = self.deploy_dir / "tokenizer.json"
        if not meta_path.exists() or not tok_path.exists():
            self.error = (
                f"Deployment artifacts missing in '{self.deploy_dir}'. "
                "Run training and export_onnx.py first."
            )
            return

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model_path = self.deploy_dir / self.meta.get("model_file", "model_int8.onnx")
        if not model_path.exists():
            self.error = f"ONNX model file not found: {model_path}"
            return

        self.max_length = int(self.meta.get("max_length", 256))
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.enable_padding(length=self.max_length)

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        sess_options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.ready = True

    def predict(self, title: str, text: str) -> dict:
        """Predict Real vs Fake news with confidence and latency."""
        if not self.ready or self.session is None or self.tokenizer is None:
            raise RuntimeError(self.error or "Model is not loaded.")

        cleaned = combine_title_and_text(title, text, strip_source_leakage=True)
        if not cleaned:
            raise ValueError("Please provide a headline or article text.")

        start = time.perf_counter()
        encoded = self.tokenizer.encode(cleaned)
        input_ids = np.array([encoded.ids], dtype=np.int64)
        attention_mask = np.array([encoded.attention_mask], dtype=np.int64)

        logits = self.session.run(
            ["logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]
        probs = _softmax(logits)[0]
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        prob_real = float(probs[0])
        prob_fake = float(probs[1])
        pred_idx = 0 if prob_real >= prob_fake else 1
        label = "Real" if pred_idx == 0 else "Fake"
        confidence = max(prob_real, prob_fake)

        return {
            "label": label,
            "verdict": f"Likely {label}",
            "confidence": round(confidence, 4),
            "probabilities": {
                "Real": round(prob_real, 4),
                "Fake": round(prob_fake, 4),
            },
            "latency_ms": latency_ms,
            "model": self.meta.get("source_checkpoint", "distilbert-int8"),
            "mode": "onnx-int8",
        }
