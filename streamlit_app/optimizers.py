import time
from typing import Any

import numpy as np
import pandas as pd
import pulp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def compute_learning_comment_boost(
    df: pd.DataFrame,
    island_feedback: dict[int, dict[str, float]] | None = None,
    apply_learning: bool = True,
    active_feedback_clusters: list[int] | None = None,
) -> pd.Series:
    """
    有効な学習済み島（クリック報酬あり）のテキスト特徴（TF-IDF重心）に基づき、
    各コメントへの特徴類似ブースト（0.0〜1.0）を算出する。
    """
    if len(df) == 0:
        return pd.Series(dtype=float)
    zeros = pd.Series(0.0, index=df.index, dtype=float)
    if not apply_learning or not island_feedback or "cluster" not in df.columns:
        return zeros

    allowed = set(active_feedback_clusters) if active_feedback_clusters is not None else set(island_feedback.keys())
    active_cids = [
        int(cid)
        for cid, v in island_feedback.items()
        if int(cid) in allowed and int(v.get("clicks", 0)) > 0
    ]
    if not active_cids:
        return zeros

    texts = df["text"].astype(str).tolist()
    try:
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), max_features=500)
        mat = vec.fit_transform(texts)
    except ValueError:
        return zeros

    boost_arr = np.zeros(len(df), dtype=float)
    clusters_arr = df["cluster"].to_numpy()
    for cid in active_cids:
        mask = clusters_arr == cid
        if not np.any(mask):
            continue
        centroid = np.asarray(mat[mask].mean(axis=0))
        sims = cosine_similarity(mat, centroid).ravel()
        clicks = int(island_feedback[cid].get("clicks", 1))
        weight = min(1.0, 0.45 + 0.15 * clicks)
        boost_arr = np.maximum(boost_arr, sims * weight)

    return pd.Series(np.round(boost_arr, 3), index=df.index, dtype=float)


def _prepare_candidates(
    df: pd.DataFrame,
    max_candidates: int = 80,
    learning_boost: pd.Series | None = None,
) -> pd.DataFrame:
    if len(df) == 0:
        return df.copy()
    work = df.copy().reset_index(drop=True)
    work["token_cost"] = work["text"].astype(str).str.len().clip(lower=15, upper=250).astype(int)
    likes = work["like_count"].fillna(0).astype(float)
    replies = work["reply_count"].fillna(0).astype(float)
    sent = work["sentiment"].fillna(0.5).astype(float) if "sentiment" in work.columns else 0.5
    base_heat = np.log1p(likes) * 2.0 + np.log1p(replies) * 1.5 + sent * 1.0
    if learning_boost is not None and len(learning_boost) == len(work):
        base_heat = base_heat + learning_boost.reset_index(drop=True).astype(float) * 2.5
    work["heat_score"] = base_heat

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
    learning_boost: pd.Series | None = None,
) -> dict[str, Any]:
    """
    PuLP (整数線形計画法) による代表コメント最適ポートフォリオ抽出。
    min_one_per_cluster=True の場合、各クラスターから最低1件以上の選出制約を適用する。
    """
    t0 = time.perf_counter()
    cand = _prepare_candidates(df, learning_boost=learning_boost)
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
    learning_boost: pd.Series | None = None,
) -> dict[str, Any]:
    """遺伝的アルゴリズム (GA) によるメタヒューリスティクス近似解"""
    t0 = time.perf_counter()
    cand = _prepare_candidates(df, learning_boost=learning_boost)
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
    apply_learning: bool = True,
    active_feedback_clusters: list[int] | None = None,
) -> pd.DataFrame:
    """
    ベイズ最適化（UCB 獲得関数）＋ユーザー深掘りクリック報酬＋特徴類似度波及による注目「島」レコメンド。
    apply_learning=False で学習ゼロの基準状態へ切替可能。
    active_feedback_clusters で特定の島の学習影響だけを反映・除外可能。
    """
    if len(df) == 0:
        return pd.DataFrame()

    raw_fb = island_feedback or {}
    if not apply_learning:
        effective_fb: dict[int, dict[str, float]] = {}
    elif active_feedback_clusters is not None:
        allowed = {int(c) for c in active_feedback_clusters}
        effective_fb = {int(k): v for k, v in raw_fb.items() if int(k) in allowed}
    else:
        effective_fb = {int(k): v for k, v in raw_fb.items()}

    total_clicks = sum(int(v.get("clicks", 0)) for v in effective_fb.values())

    # 各島の結合テキストから特徴類似度行列を計算し、学習済み島と似た島へもブーストを波及
    cluster_ids = sorted(int(c) for c in df["cluster"].unique())
    cluster_docs = [
        " ".join(df[df["cluster"] == cid]["text"].astype(str).tolist())
        for cid in cluster_ids
    ]
    sim_boost_map: dict[int, float] = {cid: 0.0 for cid in cluster_ids}
    active_learned_indices = [
        idx for idx, cid in enumerate(cluster_ids)
        if int(effective_fb.get(cid, {}).get("clicks", 0)) > 0
    ]
    if active_learned_indices and len(cluster_docs) >= 2:
        try:
            vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), max_features=500)
            mat = vec.fit_transform(cluster_docs)
            sim_mat = cosine_similarity(mat)
            for idx, cid in enumerate(cluster_ids):
                best_sim = 0.0
                for l_idx in active_learned_indices:
                    l_cid = cluster_ids[l_idx]
                    l_clicks = int(effective_fb[l_cid].get("clicks", 1))
                    sim_val = float(sim_mat[idx, l_idx])
                    # 自身の島も含め、特徴類似度×学習回数でブーストを算出
                    score = sim_val * min(1.2, 0.55 + 0.15 * l_clicks)
                    if score > best_sim:
                        best_sim = score
                sim_boost_map[cid] = round(best_sim, 3)
        except ValueError:
            pass

    rows = []
    for cid, grp in df.groupby("cluster"):
        cid_int = int(cid)
        label = str(grp["cluster_label"].iloc[0]) if "cluster_label" in grp.columns else f"島{cid_int}"
        n = len(grp)
        mean_like = float(grp["like_count"].mean())
        sent_std = float(grp["sentiment"].std(ddof=0)) if "sentiment" in grp.columns else 0.05

        fb = effective_fb.get(cid_int, {"clicks": 0, "reward_sum": 0.0})
        clicks = int(fb.get("clicks", 0))
        reward_sum = float(fb.get("reward_sum", 0.0))
        sim_boost = float(sim_boost_map.get(cid_int, 0.0))

        base_mean = np.log1p(mean_like) * 0.65 + sent_std * 3.0
        post_mean = (base_mean + reward_sum) / (1.0 + clicks)
        exploration = float(kappa) * np.sqrt(np.log(total_clicks + 2.0) / (clicks + 1.0)) + (0.6 / np.sqrt(n))
        ucb = post_mean + exploration + sim_boost

        island_type = "🔥 意見対立・議論の島" if sent_std >= 0.08 else "✨ 深い共感・熱量の島"
        rows.append(
            {
                "cluster": cid_int,
                "島ラベル": label,
                "タイプ判定": island_type,
                "コメント数": n,
                "感情標準偏差(対立度)": round(sent_std, 3),
                "深掘り学習回数": clicks,
                "類似ブースト": round(sim_boost, 3),
                "ベイズ獲得スコア(UCB)": round(float(ucb), 3),
            }
        )

    return pd.DataFrame(rows).sort_values("ベイズ獲得スコア(UCB)", ascending=False).reset_index(drop=True)