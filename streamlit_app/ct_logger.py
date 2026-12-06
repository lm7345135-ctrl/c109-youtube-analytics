import datetime
import json
import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = ROOT_DIR / "data" / "outputs" / "ct" / "ab_feedback_logs.jsonl"


def append_local_jsonl(record: dict[str, Any], log_path: Path = DEFAULT_LOG_PATH) -> Path:
    """選好ログをローカル JSONL へ追記保存（オフライン・CI 環境でも確実に永続化）"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_path


def load_to_bigquery_batch(
    records: list[dict[str, Any]],
    table_id: str,
    bq_client: Any = None,
) -> dict[str, Any]:
    """
    無料枠ガードレール準拠: 課金対象の Streaming Insert を使わず、
    無料枠内の Batch Load Job (load_table_from_json) で BigQuery へロードする。
    """
    if not records:
        return {"status": "skipped", "reason": "empty_records"}

    if bq_client is None:
        try:
            from google.cloud import bigquery  # type: ignore
        except ImportError:
            return {"status": "local_only", "reason": "google-cloud-bigquery not installed"}
        try:
            bq_client = bigquery.Client()
        except Exception as e:
            return {"status": "local_only", "reason": f"bigquery auth unavailable: {e}"}

    try:
        from google.cloud import bigquery  # type: ignore

        job_config = bigquery.LoadJobConfig(
            write_disposition="WRITE_APPEND",
            autodetect=True,
        )
    except Exception:
        job_config = None

    job = bq_client.load_table_from_json(records, table_id, job_config=job_config)
    if hasattr(job, "result"):
        job.result()
    return {"status": "bigquery_batch_loaded", "table_id": table_id, "rows": len(records)}


def log_ab_vote(
    winner: str,
    loser: str,
    topic: str,
    chosen_text: str,
    rejected_text: str,
    log_path: Path = DEFAULT_LOG_PATH,
    bq_table_id: str | None = None,
    bq_client: Any = None,
) -> dict[str, Any]:
    """A/B テスト投票結果を CT（継続的学習）用選好ペア形式で保存"""
    record = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "topic": topic,
        "winner_arm": winner,
        "loser_arm": loser,
        "chosen_response": chosen_text,
        "rejected_response": rejected_text,
    }
    saved_path = append_local_jsonl(record, log_path=log_path)

    table_id = bq_table_id or os.getenv("BQ_AB_LOG_TABLE", "").strip()
    if table_id:
        bq_res = load_to_bigquery_batch([record], table_id=table_id, bq_client=bq_client)
    else:
        bq_res = {"status": "local_only", "reason": "BQ_AB_LOG_TABLE not configured"}

    return {
        "record": record,
        "local_path": str(saved_path),
        "bigquery": bq_res,
    }