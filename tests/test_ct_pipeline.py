import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = ROOT_DIR / "streamlit_app"
SCRIPTS_DIR = ROOT_DIR / "scripts"


class _DummyLoadJob:
    def __init__(self):
        self.completed = False

    def result(self):
        self.completed = True
        return self


class _DummyBQClient:
    def __init__(self):
        self.loaded_calls = []

    def load_table_from_json(self, records, table_id, job_config=None):
        self.loaded_calls.append((records, table_id, job_config))
        return _DummyLoadJob()


def test_bigquery_batch_load_used_instead_of_streaming(tmp_path):
    """BigQuery 永続化が無料枠の Batch Load (load_table_from_json) を使うこと"""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from ct_logger import log_ab_vote

    dummy_client = _DummyBQClient()
    log_file = tmp_path / "ab_logs.jsonl"
    res = log_ab_vote(
        winner="qlora_local",
        loser="gemini_api",
        topic="島0: テスト",
        chosen_text="良い要約A",
        rejected_text="要約B",
        log_path=log_file,
        bq_table_id="proj.dataset.ab_feedback_logs",
        bq_client=dummy_client,
    )

    assert log_file.exists()
    assert res["bigquery"]["status"] == "bigquery_batch_loaded"
    assert len(dummy_client.loaded_calls) == 1
    assert dummy_client.loaded_calls[0][1] == "proj.dataset.ab_feedback_logs"


def test_ct_pipeline_quality_gate_below_and_above_threshold(tmp_path):
    """CT パイプラインが最小サンプル数ゲートを正しく判定し選好JSONLを生成すること"""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    from ct_logger import log_ab_vote
    from ct_retrain_pipeline import run_ct_pipeline

    log_file = tmp_path / "ab_logs.jsonl"
    dataset_file = tmp_path / "qlora_pref.jsonl"
    report_file = tmp_path / "ct_report.json"

    for i in range(3):
        log_ab_vote(
            winner="qlora_local" if i % 2 == 0 else "gemini_api",
            loser="gemini_api" if i % 2 == 0 else "qlora_local",
            topic=f"島{i}",
            chosen_text=f"採用要約{i}",
            rejected_text=f"不採用要約{i}",
            log_path=log_file,
        )

    # 閾値 5 件に対して 3 件 → 再学習はスキップ
    rep_low = run_ct_pipeline(log_file, dataset_file, report_file, min_samples=5)
    assert rep_low["valid_preference_pairs"] == 3
    assert rep_low["trigger_retrain"] is False

    # 閾値 3 件に対して 3 件 → 再学習をトリガー
    rep_ok = run_ct_pipeline(log_file, dataset_file, report_file, min_samples=3)
    assert rep_ok["valid_preference_pairs"] == 3
    assert rep_ok["trigger_retrain"] is True
    assert dataset_file.exists()
    assert report_file.exists()