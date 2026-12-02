from mlops.llm.statistical_eval import (
    bootstrap_ci,
    enforce_citation_guardrail,
    paired_permutation_pvalue,
)


def test_bootstrap_ci_bounds():
    vals = [0.70, 0.75, 0.80, 0.85, 0.90, 0.78, 0.82, 0.88, 0.76, 0.84]
    stats = bootstrap_ci(vals, n_resamples=1000, confidence=0.95, seed=42)
    assert stats["n"] == 10
    assert stats["ci_low"] <= stats["mean"] <= stats["ci_high"]
    assert stats["std"] > 0


def test_paired_permutation_detects_improvement():
    base = [0.35, 0.40, 0.32, 0.38, 0.41, 0.36, 0.39, 0.34, 0.37, 0.33]
    qlora = [0.65, 0.70, 0.62, 0.68, 0.72, 0.64, 0.69, 0.66, 0.67, 0.63]
    res = paired_permutation_pvalue(base, qlora, n_permutations=2000, seed=42)
    assert res["mean_diff"] > 0.25
    assert res["significant_at_0_05"] is True


def test_citation_guardrail_repairs_missing_citation():
    res = enforce_citation_guardrail(
        answer_text="デアリングタクトの三冠演出が高く評価されています。",
        retrieved_comment_ids=["C101", "C102"],
        top_similarity=0.88,
    )
    assert res["status"] == "grounded"
    assert res["guardrail_repaired"] is True
    assert "[C101]" in res["answer"]
    assert res["citations"] == ["[C101]"]


def test_citation_guardrail_abstains_on_low_similarity():
    res = enforce_citation_guardrail(
        answer_text="推測ですがおそらくこうです。",
        retrieved_comment_ids=["C101"],
        min_similarity=0.70,
        top_similarity=0.45,
    )
    assert res["status"] == "abstained"
    assert res["citations"] == []