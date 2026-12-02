import json
import math
import random
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT_DIR / "data" / "outputs" / "llm"

CITATION_PATTERN = re.compile(r"\[C\d+\]")


def compute_mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n == 1:
        return round(mean, 4), 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return round(mean, 4), round(math.sqrt(var), 4)


def bootstrap_ci(
    values: list[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """ノンパラメトリック・ブートストラップ信頼区間を算出"""
    if not values:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, int(alpha * n_resamples))
    hi_idx = min(n_resamples - 1, int((1.0 - alpha) * n_resamples))
    mean, std = compute_mean_std(values)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci_low": round(means[lo_idx], 4),
        "ci_high": round(means[hi_idx], 4),
    }


def paired_permutation_pvalue(
    scores_a: list[float],
    scores_b: list[float],
    n_permutations: int = 5000,
    seed: int = 42,
) -> dict:
    """対応あり並べ替え検定（両側 p 値）: 小標本でも分布仮定不要で有意差を検証"""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("scores_a and scores_b must have the same non-zero length")
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    obs_diff = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        perm_mean = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(perm_mean) >= abs(obs_diff) - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_permutations + 1)
    return {
        "mean_diff": round(obs_diff, 4),
        "p_value": round(p_val, 4),
        "significant_at_0_05": p_val < 0.05,
    }


def enforce_citation_guardrail(
    answer_text: str,
    retrieved_comment_ids: list[str],
    min_similarity: float = 0.70,
    top_similarity: float = 0.85,
) -> dict:
    """
    Phase 3-4 の課題（QLoRA 単体での引用率 60% 低下）を補完する決定論的引用ガード。
    - 類似度閾値未満なら回答棄却（定型フォールバック）
    - 生成文に [Cxxx] 引用が欠落していれば、最上位の根拠コメント ID を末尾へ自動付与し JSON 構造化
    """
    if top_similarity < min_similarity or not retrieved_comment_ids:
        return {
            "status": "abstained",
            "answer": "根拠となるコメントの類似度が閾値未満のため、回答を棄却しました。",
            "citations": [],
            "guardrail_repaired": False,
        }

    found = CITATION_PATTERN.findall(answer_text)
    valid_tags = [f"[{cid}]" if not cid.startswith("[") else cid for cid in retrieved_comment_ids]
    repaired = False

    if not found:
        primary_tag = valid_tags[0]
        answer_text = f"{answer_text.strip()}（根拠: {primary_tag}）"
        found = [primary_tag]
        repaired = True

    return {
        "status": "grounded",
        "answer": answer_text,
        "citations": found,
        "guardrail_repaired": repaired,
    }
