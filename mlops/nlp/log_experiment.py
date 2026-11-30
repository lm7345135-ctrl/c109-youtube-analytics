import json
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT_DIR / "data" / "outputs"
RAG_DIR = OUTPUT_DIR / "rag"
CONFIG_PATH = ROOT_DIR / "mlops" / "configs" / "nlp_pipeline.yaml"


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _read_json_if_exists(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def log_to_mlflow(
    cluster_summary: dict,
    prophet_summary: dict,
    rag_summary: dict,
    rag_smoke: list,
    monitoring_report: dict,
) -> str:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI が未設定です。.env または環境変数を確認してください。")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("c109-youtube-nlp-pipeline")

    run_name = f"phase3_run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    with mlflow.start_run(run_name=run_name) as run:
        # パラメータ記録
        best_params = cluster_summary.get("best_params", {})
        mlflow.log_params(
            {
                "n_samples": cluster_summary.get("n_samples", 0),
                "device": cluster_summary.get("device", "unknown"),
                "umap_n_neighbors": best_params.get("n_neighbors"),
                "umap_min_dist": round(float(best_params.get("min_dist", 0.0)), 6),
                "hdbscan_min_cluster_size": best_params.get("min_cluster_size"),
                "rag_embedding_model": rag_summary.get("embedding_model", "none"),
            }
        )

        # メトリクス記録（NLP + Prophet + RAG + Monitoring）
        metrics = {
            "optuna_best_score": float(cluster_summary.get("best_score", 0.0)),
            "n_clusters": float(cluster_summary.get("n_clusters", 0)),
            "noise_ratio": float(cluster_summary.get("noise_ratio", 0.0)),
            "rag_n_parents": float(rag_summary.get("n_parents", 0)),
            "rag_n_children": float(rag_summary.get("n_children", 0)),
            "monitoring_alert_count": float(len(monitoring_report.get("alerts", []))),
            "monitoring_schema_violations": float(monitoring_report.get("schema_violations", 0)),
        }
        if prophet_summary:
            total_7d_heat = sum(float(v.get("predicted_7d_total_heat", 0.0)) for v in prophet_summary.values())
            metrics["prophet_total_7d_heat"] = round(total_7d_heat, 4)
            for cid, meta in prophet_summary.items():
                metrics[f"cluster_{cid}_7d_heat"] = float(meta.get("predicted_7d_total_heat", 0.0))

        if rag_smoke:
            ok_runs = [r for r in rag_smoke if r.get("status") == "ok"]
            metrics["rag_smoke_ok_count"] = float(len(ok_runs))
            if ok_runs:
                metrics["rag_max_nli_score"] = max(float(r.get("nli_score", 0.0)) for r in ok_runs)

        mlflow.log_metrics(metrics)

        # タグ記録
        mlflow.set_tags(
            {
                "phase": "phase3-mlops-rag-monitoring",
                "embedding_model": "intfloat/multilingual-e5-small",
                "forecast_model": "prophet_with_regressors",
                "rag_architecture": "parent_child_faiss_4guards",
            }
        )

        # アーティファクト記録（設定YAML + 各種JSON/Parquet）
        for path in [
            CONFIG_PATH,
            OUTPUT_DIR / "cluster_summary.json",
            OUTPUT_DIR / "prophet_summary.json",
            OUTPUT_DIR / "clustered_comments.parquet",
            OUTPUT_DIR / "prophet_forecast.parquet",
            OUTPUT_DIR / "monitoring_report.json",
            RAG_DIR / "rag_index_summary.json",
            RAG_DIR / "rag_smoke_test.json",
        ]:
            if path.exists():
                mlflow.log_artifact(str(path))

        return run.info.run_id


def upload_to_huggingface() -> str:
    token = os.environ.get("HF_TOKEN")
    repo_id = os.environ.get("HF_REPO_ID")
    if not token or not repo_id:
        raise RuntimeError("HF_TOKEN または HF_REPO_ID が未設定です。.env または環境変数を確認してください。")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)

    target_files = [
        "cluster_summary.json",
        "prophet_summary.json",
        "clustered_comments.parquet",
        "prophet_forecast.parquet",
        "monitoring_report.json",
        "rag/child_comments.index",
        "rag/child_metadata.json",
        "rag/parent_store.json",
        "rag/rag_index_summary.json",
        "rag/rag_smoke_test.json",
    ]
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    for rel_path in target_files:
        fpath = OUTPUT_DIR / rel_path
        if fpath.exists():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=f"latest/{rel_path}",
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Update {rel_path} ({stamp})",
            )

    return f"https://huggingface.co/datasets/{repo_id}"


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")

    cluster_path = OUTPUT_DIR / "cluster_summary.json"
    if not cluster_path.exists():
        raise FileNotFoundError(f"{cluster_path} が見つかりません。先にクラスタリングを実行してください。")

    cluster_summary = _read_json_if_exists(cluster_path, {})
    prophet_summary = _read_json_if_exists(OUTPUT_DIR / "prophet_summary.json", {})
    rag_summary = _read_json_if_exists(RAG_DIR / "rag_index_summary.json", {})
    rag_smoke = _read_json_if_exists(RAG_DIR / "rag_smoke_test.json", [])
    monitoring_report = _read_json_if_exists(OUTPUT_DIR / "monitoring_report.json", {})

    print("[INFO] Logging experiment to DagsHub MLflow...")
    run_id = log_to_mlflow(
        cluster_summary,
        prophet_summary,
        rag_summary,
        rag_smoke,
        monitoring_report,
    )
    print(f"[OK] MLflow Run ID: {run_id}")
    print("[OK] DagsHub Experiments: https://dagshub.com/lm7345135-ctrl/c109-youtube-analytics/experiments")

    print("[INFO] Uploading versioned artifacts to Hugging Face Hub...")
    hf_url = upload_to_huggingface()
    print(f"[OK] Hugging Face Dataset: {hf_url}")


if __name__ == "__main__":
    main()