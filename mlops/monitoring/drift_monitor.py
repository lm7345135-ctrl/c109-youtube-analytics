import json
import os
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT_DIR / "data" / "outputs"


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def send_slack_alert(alerts: list[str]) -> bool:
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL", "").strip()
    if not webhook_url:
        print("[WARN] SLACK_WEBHOOK_URL が未設定のため Slack 送信をスキップしました。")
        return False

    payload = {
        "text": "*[MLOps Drift / Guardrail Alert]*\n" + "\n".join(f"- {a}" for a in alerts)
    }
    resp = requests.post(webhook_url, json=payload, timeout=10)
    resp.raise_for_status()
    return True


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    alerts: list[str] = []

    cluster_path = OUTPUT_DIR / "cluster_summary.json"
    noise_ratio = 0.0
    n_clusters = 0
    if cluster_path.exists():
        c_data = json.loads(cluster_path.read_text(encoding="utf-8"))
        noise_ratio = float(c_data.get("noise_ratio", 0.0))
        n_clusters = int(c_data.get("n_clusters", 0))
        if noise_ratio > 0.45:
            alerts.append(f"HDBSCAN ノイズ比率が閾値超過: {noise_ratio:.2%} (> 45%)")
        if n_clusters < 1:
            alerts.append("有効なクラスタが 0 件です（クラスタ崩壊の可能性）")

    rag_path = OUTPUT_DIR / "rag" / "rag_smoke_test.json"
    schema_violations = 0
    if rag_path.exists():
        rag_runs = json.loads(rag_path.read_text(encoding="utf-8"))
        schema_violations = sum(1 for r in rag_runs if r.get("schema_violation"))
        if schema_violations > 0:
            alerts.append(f"LLM JSON Schema 違反を検知: {schema_violations} 件")

    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "noise_ratio": noise_ratio,
        "n_clusters": n_clusters,
        "schema_violations": schema_violations,
        "alerts": alerts,
        "slack_notified": False,
    }

    if alerts:
        print("[ALERT] 異常を検知しました:", alerts)
        report["slack_notified"] = send_slack_alert(alerts)
    else:
        print(f"[OK] ドリフト・スキーマ違反なし (noise_ratio={noise_ratio:.2%}, n_clusters={n_clusters})")

    out_path = OUTPUT_DIR / "monitoring_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved monitoring report to {out_path}")


if __name__ == "__main__":
    main()