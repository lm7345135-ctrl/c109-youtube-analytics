import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from dotenv import load_dotenv
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT_DIR / "data" / "outputs" / "quantization"
MODEL_NAME = "intfloat/multilingual-e5-small"
MAX_COSINE_DROP = 0.02

SAMPLE_TEXTS = [
    "passage: デアリングタクトの三冠達成は本当に鳥肌が立った",
    "passage: ミホノブルボンの逃げ切り演出が最高すぎる",
    "passage: ヴィルシーナの勝負服デザインと表情が雅で好き",
    "passage: ラッキーライラックのストーリーで泣いた",
    "passage: ぱかチューブの最新回、テンポが良くて何回も見た",
    "passage: ライブ演出のカメラワークが神がかっていた",
    "passage: 今回のガチャ天井まで行ったけど後悔はない",
    "passage: 海外勢のコメントも熱量が高くて盛り上がる",
    "passage: Uma Musume 7th Event stage lighting was incredible!",
    "passage: 笠松のオグリキャップ記念イベントにも行ってみたい",
]


class E5OnnxWrapper(torch.nn.Module):
    """Transformers の forward 引数衝突を防ぎ、last_hidden_state のみを返すラッパー"""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return outputs.last_hidden_state


def mean_pool_and_normalize(last_hidden_state: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
    summed = np.sum(last_hidden_state * mask, axis=1)
    counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
    emb = summed / counts
    norm = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.clip(norm, a_min=1e-9, a_max=None)


def benchmark_onnx_session(session: ort.InferenceSession, encoded: dict, n_runs: int = 10) -> tuple[np.ndarray, float]:
    inputs = {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
    }
    out = session.run(None, inputs)[0]
    t0 = time.perf_counter()
    for _ in range(n_runs):
        out = session.run(None, inputs)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    emb = mean_pool_and_normalize(out, inputs["attention_mask"])
    return emb, round(elapsed_ms, 2)


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fp32_path = OUT_DIR / "multilingual_e5_small_fp32.onnx"
    int8_path = OUT_DIR / "multilingual_e5_small_int8.onnx"

    print(f"[1/4] Loading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModel.from_pretrained(MODEL_NAME)
    base_model.eval()
    wrapper = E5OnnxWrapper(base_model).eval()

    dummy = tokenizer(SAMPLE_TEXTS[:2], padding=True, truncation=True, max_length=128, return_tensors="pt")
    print(f"[2/4] Exporting FP32 ONNX -> {fp32_path}")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "last_hidden_state": {0: "batch", 1: "seq"},
            },
            opset_version=14,
            dynamo=False,
        )

    print(f"[3/4] Quantizing to INT8 -> {int8_path}")
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)

    print("[4/4] Benchmarking FP32 vs INT8 on CPU ...")
    encoded = tokenizer(SAMPLE_TEXTS, padding=True, truncation=True, max_length=128, return_tensors="np")
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    emb_fp32, lat_fp32 = benchmark_onnx_session(sess_fp32, encoded)
    emb_int8, lat_int8 = benchmark_onnx_session(sess_int8, encoded)

    cos_sims = np.sum(emb_fp32 * emb_int8, axis=1)
    mean_cos = float(np.mean(cos_sims))
    min_cos = float(np.min(cos_sims))
    max_drop = round(1.0 - min_cos, 6)

    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)
    int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)
    size_reduction_pct = round((1.0 - int8_mb / fp32_mb) * 100.0, 2)
    speedup = round(lat_fp32 / max(lat_int8, 0.01), 2)
    passed_gate = max_drop <= MAX_COSINE_DROP

    report = {
        "model_name": MODEL_NAME,
        "fp32_size_mb": fp32_mb,
        "int8_size_mb": int8_mb,
        "size_reduction_pct": size_reduction_pct,
        "fp32_cpu_latency_ms": lat_fp32,
        "int8_cpu_latency_ms": lat_int8,
        "cpu_speedup_ratio": speedup,
        "mean_cosine_similarity": round(mean_cos, 6),
        "min_cosine_similarity": round(min_cos, 6),
        "max_cosine_drop": max_drop,
        "quality_gate_passed": passed_gate,
    }

    report_path = OUT_DIR / "onnx_int8_benchmark.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] ONNX INT8 Report:", json.dumps(report, ensure_ascii=False, indent=2))

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        try:
            import mlflow

            mlflow.set_tracking_uri(tracking_uri)
            with mlflow.start_run(run_name="phase3-6c_onnx_int8_quantization"):
                mlflow.log_params({"model_name": MODEL_NAME, "quant_type": "QInt8_dynamic"})
                mlflow.log_metrics(
                    {
                        "fp32_size_mb": fp32_mb,
                        "int8_size_mb": int8_mb,
                        "size_reduction_pct": size_reduction_pct,
                        "fp32_cpu_latency_ms": lat_fp32,
                        "int8_cpu_latency_ms": lat_int8,
                        "cpu_speedup_ratio": speedup,
                        "mean_cosine_similarity": mean_cos,
                        "max_cosine_drop": max_drop,
                    }
                )
                mlflow.log_artifact(str(report_path), artifact_path="quantization")
            print("[OK] Logged ONNX metrics to MLflow")
        except Exception as e:
            print(f"[WARN] MLflow logging skipped: {e}")

    hf_token = os.getenv("HF_TOKEN")
    hf_repo = os.getenv("HF_REPO_ID", "NadaKasa/c109-youtube-analytics-artifacts")
    if hf_token and passed_gate:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
            api.upload_file(
                path_or_fileobj=str(int8_path),
                path_in_repo="onnx/multilingual_e5_small_int8.onnx",
                repo_id=hf_repo,
                repo_type="model",
            )
            api.upload_file(
                path_or_fileobj=str(report_path),
                path_in_repo="onnx/onnx_int8_benchmark.json",
                repo_id=hf_repo,
                repo_type="model",
            )
            print(f"[OK] Uploaded INT8 ONNX & report to HF Hub: {hf_repo}")
        except Exception as e:
            print(f"[WARN] HF Hub upload skipped: {e}")


if __name__ == "__main__":
    main()