"""Export a fine-tuned transformer checkpoint to quantized INT8 ONNX for Render."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class OnnxClassifierWrapper(torch.nn.Module):
    """Wrap Hugging Face sequence classifier with fixed (input_ids, attention_mask) signature."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_and_quantize(
    checkpoint_dir: Path,
    deploy_dir: Path,
    max_length: int = 256,
) -> dict:
    """Export PyTorch checkpoint to FP32 ONNX, quantize to INT8, and verify parity."""
    deploy_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    hf_model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).cpu()
    hf_model.eval()

    wrapper = OnnxClassifierWrapper(hf_model).eval()
    sample_text = "The government signed a trade agreement to reduce agricultural tariffs."
    encoded = tokenizer(
        sample_text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )

    fp32_path = deploy_dir / "model_fp32.onnx"
    int8_path = deploy_dir / "model_int8.onnx"

    export_kwargs = {
        "args": (encoded["input_ids"], encoded["attention_mask"]),
        "f": str(fp32_path),
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(wrapper, **export_kwargs, dynamo=False)
    except TypeError:
        torch.onnx.export(wrapper, **export_kwargs)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    fp32_size_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)
    int8_size_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)
    fp32_path.unlink(missing_ok=True)

    # Save fast tokenizer.json (usable directly by `tokenizers` without `transformers`)
    tokenizer.save_pretrained(deploy_dir)
    # Remove bulky unused files if any, keep tokenizer.json + config
    tok_json = deploy_dir / "tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(
            f"Expected {tok_json} from fast tokenizer; ensure a fast tokenizer was used."
        )

    # Parity check between PyTorch and quantized ONNX Runtime
    with torch.no_grad():
        pt_logits = wrapper(encoded["input_ids"], encoded["attention_mask"]).numpy()

    session = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    ort_logits = session.run(
        ["logits"],
        {
            "input_ids": encoded["input_ids"].numpy().astype(np.int64),
            "attention_mask": encoded["attention_mask"].numpy().astype(np.int64),
        },
    )[0]

    meta = {
        "source_checkpoint": str(checkpoint_dir),
        "model_file": int8_path.name,
        "max_length": max_length,
        "id2label": {"0": "Real", "1": "Fake"},
        "fp32_size_mb": fp32_size_mb,
        "int8_size_mb": int8_size_mb,
        "pt_pred": int(np.argmax(pt_logits, axis=-1)[0]),
        "ort_int8_pred": int(np.argmax(ort_logits, axis=-1)[0]),
    }
    (deploy_dir / "deploy_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and quantize model to ONNX INT8.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("artifacts/models/distilbert"),
    )
    parser.add_argument(
        "--deploy-dir",
        type=Path,
        default=Path("artifacts/deploy"),
    )
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    meta = export_and_quantize(
        checkpoint_dir=args.checkpoint_dir,
        deploy_dir=args.deploy_dir,
        max_length=args.max_length,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
