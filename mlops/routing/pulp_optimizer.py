import json
from datetime import datetime, timezone
from pathlib import Path

import pulp

ROOT_DIR = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = ROOT_DIR / "data" / "outputs" / "llm" / "benchmark_summary.json"
ROUTING_DIR = ROOT_DIR / "data" / "outputs" / "routing"

# Phase 3-4 実測ベンチマーク結果（ローカルにJSON未取得時のフォールバック初期値）
DEFAULT_BENCHMARK_MODELS = {
    "base_local": {
        "avg_latency_sec": 8.2633,
        "avg_rouge_l": 0.3603,
        "avg_semantic_sim": 0.9077,
        "citation_rate": 0.8,
        "avg_judge_score": 1.2,
    },
    "qlora_local": {
        "avg_latency_sec": 7.1398,
        "avg_rouge_l": 0.6652,
        "avg_semantic_sim": 0.9523,
        "citation_rate": 0.6,
        "avg_judge_score": 3.0,
    },
    "gemini_api": {
        "avg_latency_sec": 0.8077,
        "avg_rouge_l": 0.4716,
        "avg_semantic_sim": 0.9011,
        "citation_rate": 1.0,
        "avg_judge_score": 4.4,
    },
}

# 1,000クエリあたりの想定コスト係数（無料枠/ローカル推論の相対コスト）
UNIT_COST_PER_1K = {
    "base_local": 0.10,
    "qlora_local": 0.12,
    "gemini_api": 1.00,
}


def compute_composite_quality(m: dict) -> float:
    """忠実度(50%) + 意味類似度(30%) + 引用率(20%) の総合品質スコア (0.0〜1.0)"""
    judge_norm = float(m.get("avg_judge_score", 0.0)) / 5.0
    sem = float(m.get("avg_semantic_sim", 0.0))
    cite = float(m.get("citation_rate", 0.0))
    return round(0.5 * judge_norm + 0.3 * sem + 0.2 * cite, 4)


def load_model_metrics() -> dict[str, dict]:
    if BENCHMARK_PATH.exists():
        data = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
        models = data.get("models")
        if models:
            return models
    return DEFAULT_BENCHMARK_MODELS


def solve_traffic_allocation(
    max_avg_latency_sec: float = 4.0,
    max_gemini_share: float = 0.60,
    max_cost_per_1k: float = 0.70,
    min_exploration_share: float = 0.05,
) -> dict:
    models = load_model_metrics()
    arms = list(models.keys())

    qualities = {a: compute_composite_quality(models[a]) for a in arms}
    latencies = {a: float(models[a]["avg_latency_sec"]) for a in arms}
    costs = {a: float(UNIT_COST_PER_1K.get(a, 0.5)) for a in arms}

    prob = pulp.LpProblem("LLM_Traffic_Allocation", pulp.LpMaximize)
    shares = {a: pulp.LpVariable(f"share_{a}") for a in arms}

    # 目的関数: 期待総合品質スコアの最大化
    prob += pulp.lpSum(qualities[a] * shares[a] for a in arms), "Expected_Quality"

    # 上下限制約（PuLP のバージョン差異を回避するため制約式で定義）
    for a in arms:
        prob += shares[a] >= min_exploration_share, f"Min_Share_{a}"
        prob += shares[a] <= 1.0, f"Max_Share_{a}"

    # 制約1: 配分比率の合計 = 1.0
    prob += pulp.lpSum(shares[a] for a in arms) == 1.0, "Total_Share"

    # 制約2: 加重平均レイテンシ <= SLA 上限
    prob += (
        pulp.lpSum(latencies[a] * shares[a] for a in arms) <= max_avg_latency_sec,
        "Latency_SLA",
    )

    # 制約3: 1,000クエリあたりコスト <= 予算上限
    prob += (
        pulp.lpSum(costs[a] * shares[a] for a in arms) <= max_cost_per_1k,
        "Cost_Budget",
    )

    # 制約4: 無料枠保護のための Gemini API 最大シェア上限
    if "gemini_api" in shares:
        prob += shares["gemini_api"] <= max_gemini_share, "Gemini_FreeTier_Cap"

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    status = pulp.LpStatus[prob.status]

    allocation = {a: round(float(pulp.value(shares[a]) or 0.0), 4) for a in arms}
    expected_quality = round(sum(qualities[a] * allocation[a] for a in arms), 4)
    expected_latency = round(sum(latencies[a] * allocation[a] for a in arms), 4)
    expected_cost = round(sum(costs[a] * allocation[a] for a in arms), 4)

    result = {
        "solved_at": datetime.now(timezone.utc).isoformat(),
        "solver_status": status,
        "constraints": {
            "max_avg_latency_sec": max_avg_latency_sec,
            "max_gemini_share": max_gemini_share,
            "max_cost_per_1k": max_cost_per_1k,
            "min_exploration_share": min_exploration_share,
        },
        "arm_qualities": qualities,
        "optimal_allocation": allocation,
        "expected_metrics": {
            "quality_score": expected_quality,
            "avg_latency_sec": expected_latency,
            "cost_per_1k": expected_cost,
        },
    }
    return result


def main() -> None:
    ROUTING_DIR.mkdir(parents=True, exist_ok=True)
    result = solve_traffic_allocation()
    out_path = ROUTING_DIR / "pulp_allocation.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] PuLP Solver Status: {result['solver_status']}")
    print("[OK] Optimal Allocation:", json.dumps(result["optimal_allocation"], ensure_ascii=False))
    print("[OK] Expected Metrics:", json.dumps(result["expected_metrics"], ensure_ascii=False))
    print(f"[OK] Saved to {out_path}")


if __name__ == "__main__":
    main()