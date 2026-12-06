import argparse
import datetime
import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = ROOT_DIR / "data" / "outputs" / "ct" / "ab_feedback_logs.jsonl"
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "outputs" / "ct" / "qlora_preference_dataset.jsonl"
DEFAULT_REPORT_PATH = ROOT_DIR / "data" / "outputs" / "ct" / "ct_trigger_report.json"


def load_feedback_logs(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def build_preference_dataset(logs: list[dict[str, Any]], out_path: Path) -> int:
    """A/B 選好ログを QLoRA (SFT / DPO) 学習用の instruction / chosen / rejected 形式へ変換"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for rec in logs:
            chosen = str(rec.get("chosen_response", "")).strip()
            rejected = str(rec.get("rejected_response", "")).strip()
            topic = str(rec.get("topic", "トピック要約")).strip()
            if not chosen or not rejected:
                continue
            sample = {
                "prompt": f"以下のYouTubeコメントクラスター「{topic}」のファン反応を、根拠ID付きで簡潔に要約してください。",
                "chosen": chosen,
                "rejected": rejected,
                "winner_arm": rec.get("winner_arm", "unknown"),
                "timestamp_utc": rec.get("timestamp_utc", ""),
            }
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            count += 1
    return count


def run_ct_pipeline(
    log_path: Path = DEFAULT_LOG_PATH,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    min_samples: int = 10,
) -> dict[str, Any]:
    """
    継続的学習（CT）品質ゲート＆再学習トリガー評価:
    - 選好ログを QLoRA 学習用 JSONL へ変換
    - サンプル数が min_samples 以上なら trigger_retrain=True を発行
    """
    logs = load_feedback_logs(log_path)
    dataset_count = build_preference_dataset(logs, dataset_path)

    qlora_wins = sum(1 for r in logs if r.get("winner_arm") == "qlora_local")
    gemini_wins = sum(1 for r in logs if r.get("winner_arm") == "gemini_api")
    total = qlora_wins + gemini_wins
    qlora_win_rate = round(qlora_wins / total, 4) if total > 0 else 0.0

    # 品質ゲート: 一定件数の選好ログが蓄積されたら QLoRA 再学習（Colab/Kaggle T4 GPU）をトリガー
    trigger_retrain = dataset_count >= min_samples
    reason = (
        f"Collected {dataset_count} preference pairs (>= {min_samples}); ready for QLoRA CT retrain."
        if trigger_retrain
        else f"Collected {dataset_count} preference pairs (< {min_samples}); waiting for more human feedback."
    )

    report = {
        "evaluated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_feedback_logs": len(logs),
        "valid_preference_pairs": dataset_count,
        "min_samples_threshold": min_samples,
        "qlora_win_rate": qlora_win_rate,
        "trigger_retrain": trigger_retrain,
        "reason": reason,
        "dataset_path": str(dataset_path),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous Training (CT) pipeline for QLoRA preference data")
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--min-samples", type=int, default=10)
    args = parser.parse_args()

    report = run_ct_pipeline(
        log_path=args.log_path,
        dataset_path=args.dataset_path,
        report_path=args.report_path,
        min_samples=args.min_samples,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()