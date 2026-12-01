import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import torch
from google import genai
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sentence_transformers import SentenceTransformer
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
LLM_DIR = ROOT_DIR / "data" / "outputs" / "llm"
ADAPTER_DIR = LLM_DIR / "qlora_adapter"

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL_ID = "intfloat/multilingual-e5-small"
GEMINI_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-3.8-flash",
]


def ensure_datasets() -> tuple[list[dict], list[dict]]:
    """ローカルになければ HF Hub からデータセットを取得"""
    LLM_DIR.mkdir(parents=True, exist_ok=True)
    train_path = LLM_DIR / "instruction_train.jsonl"
    golden_path = LLM_DIR / "golden_benchmark.json"

    repo_id = os.environ.get("HF_REPO_ID", "NadaKasa/c109-youtube-analytics-artifacts")
    hf_token = os.environ.get("HF_TOKEN")

    if not train_path.exists():
        dl = hf_hub_download(
            repo_id=repo_id,
            filename="latest/llm/instruction_train.jsonl",
            repo_type="dataset",
            token=hf_token,
        )
        train_path.write_text(Path(dl).read_text(encoding="utf-8"), encoding="utf-8")

    if not golden_path.exists():
        dl = hf_hub_download(
            repo_id=repo_id,
            filename="latest/llm/golden_benchmark.json",
            repo_type="dataset",
            token=hf_token,
        )
        golden_path.write_text(Path(dl).read_text(encoding="utf-8"), encoding="utf-8")

    train_records = [
        json.loads(line)
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    golden_records = json.loads(golden_path.read_text(encoding="utf-8"))
    return train_records, golden_records


def format_prompt(tokenizer, instruction: str, input_text: str) -> str:
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": input_text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class SFTDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_len: int = 512) -> None:
        self.samples = []
        for r in records:
            prompt = format_prompt(tokenizer, r["instruction"], r["input"])
            full_text = prompt + r["output"] + tokenizer.eos_token
            enc = tokenizer(
                full_text,
                truncation=True,
                max_length=max_len,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].squeeze(0)
            attention_mask = enc["attention_mask"].squeeze(0)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def char_rouge_l(pred: str, ref: str) -> float:
    """日本語対応の軽量文字ベース ROUGE-L (F1)"""
    p, r = pred.strip(), ref.strip()
    if not p or not r:
        return 0.0
    m, n = len(p), len(r)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if p[i - 1] == r[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[n]
    prec = lcs / m
    rec = lcs / n
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def generate_local(model, tokenizer, instruction: str, input_text: str) -> tuple[str, float]:
    prompt = format_prompt(tokenizer, instruction, input_text)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768).to(model.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency = time.perf_counter() - t0
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, latency


def generate_gemini(client: genai.Client | None, instruction: str, input_text: str) -> tuple[str, float, str]:
    if client is None:
        return "", 0.0, "skipped"
    prompt = f"{instruction}\n\n{input_text}"
    t0 = time.perf_counter()
    for m_name in GEMINI_MODELS:
        try:
            resp = client.models.generate_content(model=m_name, contents=prompt)
            return (resp.text or "").strip(), time.perf_counter() - t0, m_name
        except Exception:
            time.sleep(1)
            continue
    return "", time.perf_counter() - t0, "unavailable"


def judge_faithfulness(client: genai.Client | None, context: str, answer: str) -> float:
    """LLM-as-a-Judge 忠実度スコア (1.0〜5.0)"""
    if client is None or not answer.strip():
        return 0.0
    prompt = (
        "以下の【根拠】に対して【回答】が事実に基づき忠実に要約されているかを1〜5の整数1文字のみで採点してください。\n"
        f"【根拠】\n{context[:1200]}\n\n【回答】\n{answer[:500]}\n\nスコア(1〜5の数字1文字のみ):"
    )
    for m_name in GEMINI_MODELS:
        try:
            resp = client.models.generate_content(model=m_name, contents=prompt)
            digits = [c for c in (resp.text or "") if c in "12345"]
            if digits:
                return float(digits[0])
        except Exception:
            time.sleep(1)
            continue
    return 0.0


def evaluate_predictions(
    embedder: SentenceTransformer,
    client: genai.Client | None,
    golden: list[dict],
    preds: list[dict],
) -> dict:
    latencies, rouges, sims, cites, judges = [], [], [], [], []
    for g, p in zip(golden, preds):
        ans = p["prediction"]
        latencies.append(p["latency_sec"])
        rouges.append(char_rouge_l(ans, g["output"]))

        # 根拠コメントID引用チェック
        expected_ids = g.get("expected_comment_ids", [])
        cited = any(cid in ans for cid in expected_ids)
        cites.append(1.0 if cited else 0.0)

        # 意味整合性（コサイン類似度）
        if ans:
            vecs = embedder.encode(
                [f"query: {ans}", f"passage: {g['output']}"],
                normalize_embeddings=True,
            )
            sims.append(float(np.dot(vecs[0], vecs[1])))
        else:
            sims.append(0.0)

        judges.append(judge_faithfulness(client, g["input"], ans))

    valid_judges = [j for j in judges if j > 0]
    return {
        "n_samples": len(golden),
        "avg_latency_sec": round(float(np.mean(latencies)), 4),
        "avg_rouge_l": round(float(np.mean(rouges)), 4),
        "avg_semantic_sim": round(float(np.mean(sims)), 4),
        "citation_rate": round(float(np.mean(cites)), 4),
        "avg_judge_score": round(float(np.mean(valid_judges)), 4) if valid_judges else 0.0,
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU が検出されません。Google Colab のランタイムを T4 GPU に切り替えて実行してください。")

    train_records, golden_records = ensure_datasets()
    print(f"[INFO] Loaded Train={len(train_records)}, Golden={len(golden_records)}")

    # 1. 4bit 量子化ベースモデル読み込み
    print(f"[INFO] Loading base model (4bit NF4): {BASE_MODEL_ID}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    # 2. QLoRA アダプタ設定 & 学習
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = SFTDataset(train_records, tokenizer, max_len=512)
    train_args = TrainingArguments(
        output_dir=str(LLM_DIR / "qlora_checkpoints"),
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = Trainer(model=model, args=train_args, train_dataset=train_ds)
    t_train = time.perf_counter()
    train_out = trainer.train()
    train_sec = round(time.perf_counter() - t_train, 2)
    train_loss = round(float(train_out.training_loss), 4)
    print(f"[OK] QLoRA training done in {train_sec}s (loss={train_loss})")

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    # 3. 統一ベンチマークハーネス（Base vs QLoRA vs Gemini API）
    model.eval()
    eval_subset = golden_records[:5]  # 無料枠レート制限に配慮し固定5件で統一評価
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_client = genai.Client(api_key=gemini_key) if gemini_key else None

    print("[INFO] Running Unified Benchmark (1/3: Base Model)...")
    base_preds = []
    with model.disable_adapter():
        for g in eval_subset:
            ans, lat = generate_local(model, tokenizer, g["instruction"], g["input"])
            base_preds.append({"id": g["id"], "prediction": ans, "latency_sec": lat})

    print("[INFO] Running Unified Benchmark (2/3: QLoRA Model)...")
    qlora_preds = []
    for g in eval_subset:
        ans, lat = generate_local(model, tokenizer, g["instruction"], g["input"])
        qlora_preds.append({"id": g["id"], "prediction": ans, "latency_sec": lat})

    print("[INFO] Running Unified Benchmark (3/3: Gemini API)...")
    gemini_preds = []
    for g in eval_subset:
        ans, lat, used_m = generate_gemini(gemini_client, g["instruction"], g["input"])
        gemini_preds.append({"id": g["id"], "prediction": ans, "latency_sec": lat, "used_model": used_m})

    embedder = SentenceTransformer(EMBED_MODEL_ID)
    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "base_model_id": BASE_MODEL_ID,
        "qlora_train_sec": train_sec,
        "qlora_train_loss": train_loss,
        "models": {
            "base_local": evaluate_predictions(embedder, gemini_client, eval_subset, base_preds),
            "qlora_local": evaluate_predictions(embedder, gemini_client, eval_subset, qlora_preds),
            "gemini_api": evaluate_predictions(embedder, gemini_client, eval_subset, gemini_preds),
        },
    }

    summary_path = LLM_DIR / "benchmark_summary.json"
    details_path = LLM_DIR / "benchmark_details.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    details_path.write_text(
        json.dumps(
            {"base_local": base_preds, "qlora_local": qlora_preds, "gemini_api": gemini_preds},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n=== Unified Benchmark Summary ===")
    print(json.dumps(summary["models"], ensure_ascii=False, indent=2))

    # 4. DagsHub MLflow 記録
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("c109-youtube-nlp-pipeline")
        run_name = f"phase3_4_qlora_bench_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "base_model_id": BASE_MODEL_ID,
                    "lora_r": 8,
                    "lora_alpha": 16,
                    "epochs": 3,
                    "n_train": len(train_records),
                    "n_eval": len(eval_subset),
                }
            )
            flat_metrics = {"qlora_train_loss": train_loss, "qlora_train_sec": train_sec}
            for m_key, m_vals in summary["models"].items():
                for k, v in m_vals.items():
                    if isinstance(v, (int, float)):
                        flat_metrics[f"{m_key}_{k}"] = float(v)
            mlflow.log_metrics(flat_metrics)
            mlflow.log_artifact(str(summary_path))
            mlflow.log_artifact(str(details_path))
            print("[OK] Logged QLoRA & Benchmark metrics to DagsHub MLflow")

    # 5. Hugging Face Hub へ LoRA アダプタ＆ベンチマーク結果アップロード
    hf_token = os.environ.get("HF_TOKEN")
    repo_id = os.environ.get("HF_REPO_ID", "NadaKasa/c109-youtube-analytics-artifacts")
    if hf_token:
        api = HfApi(token=hf_token)
        api.upload_folder(
            folder_path=str(ADAPTER_DIR),
            path_in_repo="latest/llm/qlora_adapter",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Upload Phase 3-4 QLoRA adapter",
        )
        for p in [summary_path, details_path]:
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"latest/llm/{p.name}",
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Upload Phase 3-4 {p.name}",
            )
        print(f"[OK] Uploaded QLoRA adapter & benchmark results to HF Hub ({repo_id})")


if __name__ == "__main__":
    main()