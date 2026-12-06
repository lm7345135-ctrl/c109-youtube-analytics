import math
import time
from typing import Any

import numpy as np
import pandas as pd
import pulp


def _prepare_candidates(df: pd.DataFrame, max_pool: int = 60) -> pd.DataFrame:
    """最適化の計算量を抑えつつ高品質な候補プールを作成"""
    pool = df.copy()
    if "comment_id" not in pool.columns:
        pool["comment_id"] = [f"C{i:04d}" for i in range(len(pool))]
    pool["token_cost"] = pool["text"].astype(str).str.len().clip(lower=15, upper=250)
    pool["heat_score"] = (
        np.log1p(pool["like_count"].clip(lower=0)) * 2.0
        + np.log1p(pool["reply_count"].clip(lower=0)) * 1.5
        + pool["sentiment"].clip(lower=0, upper=1) * 1.0
    )
    return pool.sort_values("heat_score", ascending=False).head(max_pool).reset_index(drop=True)


def solve_portfolio_pulp(
    df: pd.DataFrame,
    max_items: int = 8,
    max_tokens: int = 350,
    diversity_bonus: float = 4.0,
) -> dict[str, Any]:
    """PuLP（整数線形計画法）による代表コメント最適ポートフォリオ抽出"""
    t0 = time.perf_counter()
    pool = _prepare_candidates(df)
    n = len(pool)
    if n == 0:
        return {"selected": pool, "objective": 0.0, "total_tokens": 0, "clusters_covered": 0, "elapsed_ms": 0.0}

    prob = pulp.LpProblem("CommentPortfolioKnapsack", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_{i}", cat="Binary") for i in range(n)]
    clusters = sorted(pool["cluster"].unique().tolist())
    y = {c: pulp.LpVariable(f"y_{c}", cat="Binary") for c in clusters}

    prob += (
        pulp.lpSum(float(pool.loc[i, "heat_score"]) * x[i] for i in range(n))
        + pulp.lpSum(diversity_bonus * y[c] for c in clusters)
    )

    prob += pulp.lpSum(x) <= max_items
    prob += pulp.lpSum(int(pool.loc[i, "token_cost"]) * x[i] for i in range(n)) <= max_tokens

    for c in clusters:
        idxs = pool.index[pool["cluster"] == c].tolist()
        prob += y[c] <= pulp.lpSum(x[i] for i in idxs)

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    chosen_idx = [i for i in range(n) if pulp.value(x[i]) and pulp.value(x[i]) > 0.5]
    selected = pool.iloc[chosen_idx].copy()

    return {
        "solver": "PuLP (Exact ILP)",
        "status": pulp.LpStatus[prob.status],
        "selected": selected,
        "objective": round(float(pulp.value(prob.objective) or 0.0), 3),
        "total_tokens": int(selected["token_cost"].sum()),
        "clusters_covered": int(selected["cluster"].nunique()),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def solve_portfolio_ga(
    df: pd.DataFrame,
    max_items: int = 8,
    max_tokens: int = 350,
    diversity_bonus: float = 4.0,
    pop_size: int = 40,
    generations: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """遺伝的アルゴリズム（メタヒューリスティクス）による組合せ最適化"""
    t0 = time.perf_counter()
    pool = _prepare_candidates(df)
    n = len(pool)
    if n == 0:
        return {"selected": pool, "objective": 0.0, "total_tokens": 0, "clusters_covered": 0, "elapsed_ms": 0.0}

    rng = np.random.default_rng(seed)
    heats = pool["heat_score"].to_numpy(dtype=float)
    tokens = pool["token_cost"].to_numpy(dtype=int)
    clusters = pool["cluster"].to_numpy()

    def repair(chrom: np.ndarray) -> np.ndarray:
        c = chrom.copy()
        while c.sum() > max_items or int((c * tokens).sum()) > max_tokens:
            ones = np.where(c == 1)[0]
            if len(ones) == 0:
                break
            ratios = heats[ones] / np.maximum(tokens[ones], 1)
            drop_idx = ones[int(np.argmin(ratios))]
            c[drop_idx] = 0
        return c

    def fitness(chrom: np.ndarray) -> float:
        ones = np.where(chrom == 1)[0]
        if len(ones) == 0:
            return 0.0
        return float(heats[ones].sum()) + diversity_bonus * float(len(set(clusters[ones])))

    population = []
    for _ in range(pop_size):
        chrom = (rng.random(n) < min(0.35, max_items / max(n, 1))).astype(int)
        population.append(repair(chrom))

    best_chrom = max(population, key=fitness)
    best_fit = fitness(best_chrom)

    for _ in range(generations):
        scores = np.array([fitness(c) for c in population])
        order = np.argsort(scores)[::-1]
        if scores[order[0]] > best_fit:
            best_fit = float(scores[order[0]])
            best_chrom = population[order[0]].copy()

        next_pop = [population[order[0]].copy(), population[order[1]].copy()]
        while len(next_pop) < pop_size:
            p1_idx = int(rng.choice(order[: max(4, pop_size // 2)]))
            p2_idx = int(rng.choice(order[: max(4, pop_size // 2)]))
            p1, p2 = population[p1_idx], population[p2_idx]
            cut = int(rng.integers(1, max(2, n)))
            child = np.concatenate([p1[:cut], p2[cut:]])
            mut_mask = rng.random(n) < (1.5 / max(n, 1))
            child = np.where(mut_mask, 1 - child, child)
            next_pop.append(repair(child))
        population = next_pop

    chosen_idx = np.where(best_chrom == 1)[0].tolist()
    selected = pool.iloc[chosen_idx].copy()

    return {
        "solver": "Genetic Algorithm (Metaheuristics)",
        "status": "Converged",
        "selected": selected,
        "objective": round(best_fit, 3),
        "total_tokens": int(selected["token_cost"].sum()),
        "clusters_covered": int(selected["cluster"].nunique()),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def recommend_islands_bayesian(
    df: pd.DataFrame,
    kappa: float = 1.2,
    island_feedback: dict[int, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """
    ベイズ最適化の獲得関数（UCB / クリック報酬更新付き）で注目すべき「島」を動的推薦。
    - 事前特徴（平均いいね・返信数・感情分散）に加え、ユーザーの深掘りクリック報酬を事後平均へ反映。
    """
    feedback = island_feedback or {}
    total_clicks = sum(int(v.get("clicks", 0)) for v in feedback.values())
    rows = []
    total_n = max(1, len(df))

    for cid, grp in df.groupby("cluster"):
        cid_int = int(cid)
        label = grp["cluster_label"].iloc[0] if "cluster_label" in grp.columns else f"島{cid_int}"
        n = len(grp)
        mean_like = float(grp["like_count"].mean())
        mean_reply = float(grp["reply_count"].mean())
        mean_sent = float(grp["sentiment"].mean())
        sent_std = float(grp["sentiment"].std(ddof=0)) if n > 1 else 0.0

        prior_value = math.log1p(mean_like) * 0.55 + mean_reply * 0.35 + sent_std * 2.5

        fb = feedback.get(cid_int, {"clicks": 0, "reward_sum": 0.0})
        clicks = int(fb.get("clicks", 0))
        reward_sum = float(fb.get("reward_sum", 0.0))
        posterior_mean = (prior_value * 2.0 + reward_sum * 3.0) / (2.0 + clicks)

        exploration = kappa * math.sqrt(math.log(total_n + total_clicks + 2) / (1.0 + clicks + n * 0.05))
        ucb_acquisition = posterior_mean + exploration

        if sent_std >= 0.095 or mean_reply >= 1.8:
            island_type = "🔥 意見対立・議論の島"
        elif mean_sent >= 0.85:
            island_type = "💎 深い共感の島"
        else:
            island_type = "🌱 注目トレンドの島"

        rows.append(
            {
                "cluster": cid_int,
                "島ラベル": label,
                "タイプ判定": island_type,
                "コメント数": n,
                "平均いいね": round(mean_like, 1),
                "感情標準偏差(対立度)": round(sent_std, 3),
                "深掘り学習回数": clicks,
                "ベイズ獲得スコア(UCB)": round(ucb_acquisition, 3),
            }
        )
    return pd.DataFrame(rows).sort_values("ベイズ獲得スコア(UCB)", ascending=False).reset_index(drop=True)