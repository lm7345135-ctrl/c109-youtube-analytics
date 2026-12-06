import time
from typing import Any

import numpy as np
import pandas as pd
import pulp


def _prepare_candidates(df: pd.DataFrame, max_candidates: int = 80) -> pd.DataFrame:
    if len(df) == 0:
        return df.copy()
    work = df.copy().reset_index(drop=True)
    work["token_cost"] = work["text"].astype(str).str.len().clip(lower=15, upper=250).astype(int)
    likes = work["like_count"].fillna(0).astype(float)
    replies = work["reply_count"].fillna(0).astype(float)
    sent = work["sentiment"].fillna(0.5).astype(float) if "sentiment" in work.columns else 0.5
    work["heat_score"] = np.log1p(likes) * 2.0 + np.log1p(replies) * 1.5 + sent * 1.0

    # 各クラスターから上位3件は必ず候補に含め、残りを熱量上位で埋める
    must_idx: list[int] = []
    if "cluster" in work.columns:
        for _, grp in work.groupby("cluster"):
            must_idx.extend(grp.sort_values("heat_score", ascending=False).head(3).index.tolist())
    must_set = set(must_idx)
    rest = work.drop(index=list(must_set)).sort_values("heat_score", ascending=False)
    remain = max(0, max_candidates - len(must_set))
    selected_idx = list(must_set) + rest.head(remain).index.tolist()
    return work.loc[selected_idx].reset_index(drop=True)


def solve_portfolio_pulp(
    df: pd.DataFrame,
    max_items: int = 6,
    max_tokens: int = 320,
    diversity_bonus: float = 4.0,
    min_one_per_cluster: bool = True,
) -> dict[str, Any]:
    """
    PuLP (整数線形計画法) による代表コメント最適ポートフォリオ抽出。
    min_one_per_cluster=True の場合、各クラスターから最低1件以上の選出制約を適用する
    （件数・トークン予算が不足する場合は安全に自動緩和）。
    """
    t0 = time.perf_counter()
    cand = _prepare_candidates(df)
    if len(cand) == 0:
        return {
            "selected": cand,
            "objective": 0.0,
            "total_tokens": 0,
            "clusters_covered": 0,
            "elapsed_ms": 0.0,
            "min_one_enforced": False,
        }

    clusters = sorted(cand["cluster"].unique().tolist())

    def _run_ilp(enforce_min_one: bool) -> tuple[int, list[int], float]:
        prob = pulp.LpProblem("CommentPortfolio", pulp.LpMaximize)
        x = [pulp.LpVariable(f"x_{i}", cat="Binary") for i in range(len(cand))]
        y = {c: pulp.LpVariable(f"y_{c}", cat="Binary") for c in clusters}

        prob += (
            pulp.lpSum(float(cand.loc[i, "heat_score"]) * x[i] for i in range(len(cand)))
            + float(diversity_bonus) * pulp.lpSum(y[c] for c in clusters)
        )
        prob += pulp.lpSum(x) <= int(max_items)
        prob += pulp.lpSum(int(cand.loc[i, "token_cost"]) * x[i] for i in range(len(cand))) <= int(max_tokens)

        for c in clusters:
            idxs = cand.index[cand["cluster"] == c].tolist()
            prob += y[c] <= pulp.lpSum(x[i] for i in idxs)
            if enforce_min_one:
                prob += pulp.lpSum(x[i] for i in idxs) >= 1

        status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
        chosen = [i for i in range(len(cand)) if pulp.value(x[i]) == 1]
        obj = float(pulp.value(prob.objective) or 0.0)
        return status, chosen, obj

    can_enforce = bool(min_one_per_cluster and int(max_items) >= len(clusters))
    enforced = False
    status, chosen_idx, obj_val = _run_ilp(can_enforce)
    if can_enforce and status == pulp.LpStatusOptimal:
        enforced = True
    elif can_enforce:
        # トークン予算不足等で解なしの場合は自動で緩和して再求解
        status, chosen_idx, obj_val = _run_ilp(False)

    sel = cand.iloc[chosen_idx].sort_values("like_count", ascending=False).copy()
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "selected": sel,
        "objective": round(obj_val, 3),
        "total_tokens": int(sel["token_cost"].sum()) if len(sel) else 0,
        "clusters_covered": int(sel["cluster"].nunique()) if len(sel) else 0,
        "elapsed_ms": elapsed_ms,
        "min_one_enforced": enforced,
    }


def solve_portfolio_ga(
    df: pd.DataFrame,
    max_items: int = 6,
    max_tokens: int = 320,
    diversity_bonus: float = 4.0,
    pop_size: int = 40,
    generations: int = 45,
) -> dict[str, Any]:
    """遺伝的アルゴリズム (GA) によるメタヒューリスティクス近似解"""
    t0 = time.perf_counter()
    cand = _prepare_candidates(df)
    n = len(cand)
    if n == 0:
        return {"selected": cand, "objective": 0.0, "total_tokens": 0, "clusters_covered": 0, "elapsed_ms": 0.0}

    rng = np.random.default_rng(42)
    heats = cand["heat_score"].to_numpy(dtype=float)
    tokens = cand["token_cost"].to_numpy(dtype=int)
    clusters = cand["cluster"].to_numpy()

    def fitness(ind: np.ndarray) -> float:
        idx = np.where(ind == 1)[0]
        if len(idx) == 0 or len(idx) > max_items or int(tokens[idx].sum()) > max_tokens:
            return -1e6
        return float(heats[idx].sum() + diversity_bonus * len(np.unique(clusters[idx])))

    def repair(ind: np.ndarray) -> np.ndarray:
        idx = np.where(ind == 1)[0].tolist()
        rng.shuffle(idx)
        kept = []
        tok = 0
        for i in idx:
            if len(kept) < max_items and tok + tokens[i] <= max_tokens:
                kept.append(i)
                tok += int(tokens[i])
        out = np.zeros(n, dtype=int)
        out[kept] = 1
        return out

    pop = [repair((rng.random(n) < min(0.25, max_items / max(1, n))).astype(int)) for _ in range(pop_size)]
    best_ind = pop[0]
    best_fit = fitness(best_ind)

    for _ in range(generations):
        fits = np.array([fitness(ind) for ind in pop])
        top_order = np.argsort(fits)[::-1]
        if fits[top_order[0]] > best_fit:
            best_fit = float(fits[top_order[0]])
            best_ind = pop[top_order[0]].copy()

        elites = [pop[i].copy() for i in top_order[: max(4, pop_size // 4)]]
        next_pop = elites.copy()
        while len(next_pop) < pop_size:
            p1 = elites[int(rng.integers(0, len(elites)))]
            p2 = elites[int(rng.integers(0, len(elites)))]
            mask = rng.random(n) < 0.5
            child = np.where(mask, p1, p2)
            mut = rng.random(n) < (1.0 / max(10, n))
            child = np.bitwise_xor(child, mut.astype(int))
            next_pop.append(repair(child))
        pop = next_pop

    chosen_idx = np.where(best_ind == 1)[0].tolist()
    sel = cand.iloc[chosen_idx].sort_values("like_count", ascending=False).copy()
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "selected": sel,
        "objective": round(max(0.0, best_fit), 3),
        "total_tokens": int(sel["token_cost"].sum()) if len(sel) else 0,
        "clusters_covered": int(sel["cluster"].nunique()) if len(sel) else 0,
        "elapsed_ms": elapsed_ms,
    }


def recommend_islands_bayesian(
    df: pd.DataFrame,
    kappa: float = 1.2,
    island_feedback: dict[int, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """ベイズ最適化（UCB 獲得関数）＋ユーザー深掘りクリック報酬による注目「島」レコメンド"""
    if len(df) == 0:
        return pd.DataFrame()
    feedback = island_feedback or {}
    total_clicks = sum(int(v.get("clicks", 0)) for v in feedback.values())

    rows = []
    for cid, grp in df.groupby("cluster"):
        cid_int = int(cid)
        label = str(grp["cluster_label"].iloc[0]) if "cluster_label" in grp.columns else f"島{cid_int}"
        n = len(grp)
        mean_like = float(grp["like_count"].mean())
        sent_std = float(grp["sentiment"].std(ddof=0)) if "sentiment" in grp.columns else 0.05

        fb = feedback.get(cid_int, {"clicks": 0, "reward_sum": 0.0})
        clicks = int(fb.get("clicks", 0))
        reward_sum = float(fb.get("reward_sum", 0.0))

        base_mean = np.log1p(mean_like) * 0.65 + sent_std * 3.0
        post_mean = (base_mean + reward_sum) / (1.0 + clicks)
        exploration = float(kappa) * np.sqrt(np.log(total_clicks + 2.0) / (clicks + 1.0)) + (0.6 / np.sqrt(n))
        ucb = post_mean + exploration

        island_type = "🔥 意見対立・議論の島" if sent_std >= 0.08 else "✨ 深い共感・熱量の島"
        rows.append(
            {
                "cluster": cid_int,
                "島ラベル": label,
                "タイプ判定": island_type,
                "コメント数": n,
                "感情標準偏差(対立度)": round(sent_std, 3),
                "深掘り学習回数": clicks,
                "ベイズ獲得スコア(UCB)": round(float(ucb), 3),
            }
        )

    return pd.DataFrame(rows).sort_values("ベイズ獲得スコア(UCB)", ascending=False).reset_index(drop=True)