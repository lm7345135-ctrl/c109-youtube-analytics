import json
import os
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POS_LEXICON = {
    "最高": 1.0, "神": 1.0, "鳥肌": 1.0, "泣いた": 0.9, "泣く": 0.8, "感動": 0.9,
    "好き": 0.8, "大好き": 1.0, "可愛い": 0.8, "かわいい": 0.8, "美しい": 0.9, "尊い": 1.0,
    "素晴らしい": 0.9, "すごい": 0.8, "凄い": 0.8, "熱い": 0.7, "楽しい": 0.8, "天才": 0.9,
    "つよい": 0.7, "強い": 0.6, "ありがとう": 0.8, "感謝": 0.8, "優勝": 0.8, "神回": 1.0,
    "雅": 0.8, "エモい": 0.8, "良き": 0.7, "良い": 0.7, "いい": 0.5, "ナイス": 0.7,
    "chills": 1.0, "amazing": 0.9, "love": 0.9, "best": 0.9, "great": 0.8, "next level": 1.0,
    "미쳤": 0.9, "소름": 1.0, "레전드": 1.0, "太神": 1.0,
}

NEG_LEXICON = {
    "最悪": 1.0, "ひどい": 0.9, "酷い": 0.9, "ゴミ": 1.0, "クソ": 1.0, "改悪": 1.0,
    "不満": 0.8, "残念": 0.7, "微妙": 0.6, "つまらない": 0.9, "飽きた": 0.7, "炎上": 0.9,
    "バグ": 0.7, "きつい": 0.7, "辛い": 0.6, "無理": 0.7, "嫌い": 0.9, "やめて": 0.7,
    "寒い": 0.6, "劣化": 0.9, "課金圧": 0.8, "天井": 0.5, "爆死": 0.8, "重い": 0.5,
    "悪い": 0.8, "ダメ": 0.7, "駄目": 0.7, "詐欺": 1.0, "終わってる": 0.9, "オワコン": 0.9,
    "bad": 0.8, "worst": 1.0, "hate": 1.0, "terrible": 0.9, "boring": 0.8, "disappointed": 0.8,
}

NEGATION_PATTERNS = ("ない", "なく", "じゃな", "ではな", "ません", "ず", "not ", "never ", "no ")
INTENSIFIERS = ("マジで", "本当に", "超", "すごく", "めっちゃ", "過去最高", "ガチで", "honestly", "really", "so ")
ADVERSATIVES = ("けど", "けれど", "だが", "しかし", "のに", "が、", "but ", "however")

POLARITY_JA_MAP = {
    "positive": "ポジティブのみ",
    "negative": "ネガティブのみ",
    "both": "両方（混在）",
    "neutral": "いずれでもない（中立）",
}

DATETIME_CANDIDATE_COLS = (
    "published_at",
    "created_at",
    "comment_date",
    "posted_at",
    "timestamp",
    "date",
)


def score_context_sentiment(text: str, likes: int = 0) -> dict[str, Any]:
    """文脈精査型ポジネガ診断（否定反転・逆接・強意語・SNSスラング対応）"""
    s = str(text).strip()
    if not s:
        return {
            "pos_score": 0.0,
            "neg_score": 0.0,
            "sentiment": 0.5,
            "polarity": "neutral",
            "pos_neg_ratio": "ポジ 0.00 : ネガ 0.00",
        }

    clauses = [s]
    weights = [1.0]
    for adv in ADVERSATIVES:
        if adv in s.lower():
            idx = s.lower().rfind(adv)
            if 0 < idx < len(s) - 2:
                clauses = [s[:idx], s[idx + len(adv):]]
                weights = [0.75, 1.25]
                break

    pos_total = 0.0
    neg_total = 0.0

    for clause, w in zip(clauses, weights):
        low = clause.lower()
        boost = 1.25 if any(it in low for it in INTENSIFIERS) else 1.0

        for word, val in POS_LEXICON.items():
            pos_idx = low.find(word)
            if pos_idx != -1:
                window = low[pos_idx : pos_idx + len(word) + 8]
                if any(ng in window for ng in NEGATION_PATTERNS):
                    neg_total += val * 0.85 * w * boost
                else:
                    pos_total += val * w * boost

        for word, val in NEG_LEXICON.items():
            neg_idx = low.find(word)
            if neg_idx != -1:
                window = low[neg_idx : neg_idx + len(word) + 8]
                if any(ng in window for ng in NEGATION_PATTERNS):
                    pos_total += val * 0.65 * w * boost
                else:
                    neg_total += val * w * boost

    if pos_total > neg_total and ("!" in s or "！" in s or "👏" in s or "❤" in s or "✨" in s):
        pos_total += 0.25
    if pos_total == 0.0 and neg_total == 0.0 and likes >= 50:
        pos_total += 0.30

    pos_prob = float(1.0 - np.exp(-pos_total))
    neg_prob = float(1.0 - np.exp(-neg_total))
    sentiment = float(np.clip(0.5 + 0.48 * (pos_prob - neg_prob), 0.02, 0.98))

    if pos_prob >= 0.28 and neg_prob >= 0.25:
        polarity = "both"
    elif pos_prob >= 0.30 and pos_prob >= neg_prob + 0.10:
        polarity = "positive"
    elif neg_prob >= 0.25 and neg_prob >= pos_prob + 0.08:
        polarity = "negative"
    else:
        polarity = "neutral"

    return {
        "pos_score": round(pos_prob, 3),
        "neg_score": round(neg_prob, 3),
        "sentiment": round(sentiment, 3),
        "polarity": polarity,
        "pos_neg_ratio": f"ポジ {pos_prob:.2f} : ネガ {neg_prob:.2f}",
    }


def enrich_sentiment_columns(df: pd.DataFrame) -> pd.DataFrame:
    """DataFrame に pos_score / neg_score / polarity / polarity_ja / pos_neg_ratio / sentiment を付与"""
    out = df.copy()
    if len(out) == 0:
        for col in ("pos_score", "neg_score", "polarity", "polarity_ja", "pos_neg_ratio"):
            out[col] = []
        return out

    if {"pos_score", "neg_score", "polarity", "pos_neg_ratio", "polarity_ja"}.issubset(out.columns):
        return out

    scores = [
        score_context_sentiment(t, int(lk))
        for t, lk in zip(out["text"].astype(str), out["like_count"].fillna(0))
    ]
    out["pos_score"] = [s["pos_score"] for s in scores]
    out["neg_score"] = [s["neg_score"] for s in scores]
    out["polarity"] = [s["polarity"] for s in scores]
    out["polarity_ja"] = [POLARITY_JA_MAP.get(s["polarity"], "いずれでもない（中立）") for s in scores]
    out["pos_neg_ratio"] = [s["pos_neg_ratio"] for s in scores]
    out["sentiment"] = [s["sentiment"] for s in scores]
    return out


def extract_stage_keywords(texts: list[str], top_n: int = 4) -> list[str]:
    """コメント群から頻出キーワード（会話傾向ワード）を抽出"""
    tokens = []
    for t in texts:
        tokens.extend(re.findall(r"[ァ-ヶー]{2,}|[一-龥]{2,}|[A-Za-z]{4,}", str(t)))
    stop = {"こと", "もの", "これ", "それ", "よう", "感じ", "動画", "コメント", "https", "http", "さん", "本当"}
    filtered = [w for w in tokens if w.lower() not in stop]
    if not filtered:
        return []
    return [w for w, _ in Counter(filtered).most_common(top_n)]


def _top_keyword_label(texts: list[str]) -> str:
    kws = extract_stage_keywords(texts, top_n=3)
    return "・".join(kws) if kws else "一般トピック"


def apply_keyword_island_labels(
    df: pd.DataFrame,
    global_keywords: list[str] | None = None,
    per_cluster_keywords: dict[int, list[str]] | None = None,
) -> pd.DataFrame:
    """入力キーワードがある場合は「島X: KW1・KW2・KW3」形式で優先表示し、未入力時は頻出語を表示"""
    out = df.copy()
    if len(out) == 0 or "cluster" not in out.columns:
        return out

    g_kws = [k.strip() for k in (global_keywords or []) if k and k.strip()]
    pc_kws = per_cluster_keywords or {}

    label_map: dict[int, str] = {}
    for cid, grp in out.groupby("cluster"):
        cid_int = int(cid)
        c_kws = [k.strip() for k in pc_kws.get(cid_int, []) if k and k.strip()]
        active_kws = c_kws if c_kws else g_kws

        if cid_int == -1:
            if active_kws:
                label_map[cid_int] = f"島-1: {'・'.join(active_kws[:3])}（独立・その他）"
            else:
                label_map[cid_int] = "島-1: 独立・その他（類似度閾値未満）"
        else:
            if active_kws:
                label_map[cid_int] = f"島{cid_int}: {'・'.join(active_kws[:3])}"
            else:
                kw = _top_keyword_label(grp["text"].tolist())
                label_map[cid_int] = f"島{cid_int}: {kw}"

    out["cluster_label"] = out["cluster"].map(label_map)
    return out


def _summarize_axis_pole_sentence(sub_df: pd.DataFrame, fallback_topic: str) -> str:
    """散布図の端にあるコメント群から、10〜18字程度の自然な日本語フレーズを生成"""
    if len(sub_df) == 0:
        return f"{fallback_topic}に関する声"

    kws = extract_stage_keywords(sub_df["text"].astype(str).tolist(), top_n=2)
    kw_phrase = "や".join(kws) if len(kws) >= 2 else (kws[0] if kws else fallback_topic)

    pos_rate = float((sub_df["polarity"] == "positive").mean()) if "polarity" in sub_df.columns else 0.5
    neg_rate = float((sub_df["polarity"] == "negative").mean()) if "polarity" in sub_df.columns else 0.0
    both_rate = float((sub_df["polarity"] == "both").mean()) if "polarity" in sub_df.columns else 0.0

    if neg_rate >= 0.30 or both_rate >= 0.25:
        return f"{kw_phrase}への不満や改善議論"
    if pos_rate >= 0.45:
        return f"{kw_phrase}を称賛・感動する声"
    return f"{kw_phrase}について語る声"


def _try_gemini_axis_phrase(left_samples: list[str], right_samples: list[str]) -> tuple[str, str] | None:
    """GEMINI_API_KEY が設定されている場合のみ、両端の代表コメントから短い文章調ラベルを生成"""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        prompt = (
            "以下のSNSコメント群Aと群Bの違いが一目で分かるように、それぞれ12〜18文字の自然な日本語フレーズ（体言止め）で要約してください。\n"
            "出力は必ずJSON形式 {\"a\": \"...\", \"b\": \"...\"} のみにしてください。\n"
            f"群A: {left_samples[:3]}\n"
            f"群B: {right_samples[:3]}"
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        raw = str(getattr(resp, "text", "")).strip()
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            a_txt = str(obj.get("a", "")).strip()[:22]
            b_txt = str(obj.get("b", "")).strip()[:22]
            if a_txt and b_txt:
                return a_txt, b_txt
    except Exception:
        return None
    return None


def describe_umap_axes(df: pd.DataFrame) -> tuple[str, str]:
    """
    UMAP 散布図の横軸・縦軸について、両端のコメント群の特徴から
    初心者でもイメージしやすい文章調の軸ラベル（各方向15〜20字前後）を生成する。
    """
    if len(df) < 4 or not {"umap_x", "umap_y", "text"}.issubset(df.columns):
        return (
            "横軸（左：主な感想や反応 ⇔ 右：別の視点からの議論）",
            "縦軸（下：ライトな短文反応 ⇔ 上：具体的な考察や感想）",
        )

    q25_x, q75_x = df["umap_x"].quantile(0.25), df["umap_x"].quantile(0.75)
    left_df = df[df["umap_x"] <= q25_x]
    right_df = df[df["umap_x"] >= q75_x]

    q25_y, q75_y = df["umap_y"].quantile(0.25), df["umap_y"].quantile(0.75)
    bot_df = df[df["umap_y"] <= q25_y]
    top_df = df[df["umap_y"] >= q75_y]

    ai_x = _try_gemini_axis_phrase(left_df["text"].astype(str).tolist(), right_df["text"].astype(str).tolist())
    if ai_x:
        x_left, x_right = ai_x
    else:
        x_left = _summarize_axis_pole_sentence(left_df, "演出や感想")
        x_right = _summarize_axis_pole_sentence(right_df, "別の話題")

    ai_y = _try_gemini_axis_phrase(bot_df["text"].astype(str).tolist(), top_df["text"].astype(str).tolist())
    if ai_y:
        y_bot, y_top = ai_y
    else:
        y_bot = _summarize_axis_pole_sentence(bot_df, "日常的な反応")
        y_top = _summarize_axis_pole_sentence(top_df, "具体的な考察")

    return (
        f"横軸（左：{x_left} ⇔ 右：{x_right}）",
        f"縦軸（下：{y_bot} ⇔ 上：{y_top}）",
    )


def extract_datetime_series(df: pd.DataFrame) -> tuple[pd.Series | None, str | None]:
    """DataFrame から有効な日時列（BigQuery / YouTube / X の投稿日時）を自動検出して datetime Series を返す"""
    if len(df) == 0:
        return None, None
    for col in DATETIME_CANDIDATE_COLS:
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
            if parsed.notna().sum() >= 1:
                try:
                    parsed = parsed.dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
                except Exception:
                    parsed = parsed.dt.tz_localize(None)
                return parsed, col
    return None, None


def build_timeseries_summary(df: pd.DataFrame, forecast_days: int = 3) -> pd.DataFrame:
    """
    日別の投稿数・いいね合計・平均好意度（%）と、簡易トレンド予測（実績＋先3日）を算出する。
    """
    dt_series, _ = extract_datetime_series(df)
    if dt_series is None:
        return pd.DataFrame()

    work = df.copy()
    work["_dt"] = dt_series
    work = work[work["_dt"].notna()].copy()
    if len(work) == 0:
        return pd.DataFrame()

    work["日付"] = work["_dt"].dt.floor("D")
    daily = (
        work.groupby("日付")
        .agg(
            投稿数=("text", "count"),
            いいね合計=("like_count", "sum"),
            平均好意度=("sentiment", "mean"),
        )
        .reset_index()
        .sort_values("日付")
    )
    daily["平均好意度(%)"] = (daily["平均好意度"].fillna(0.5) * 100.0).round(1)
    daily["区分"] = "実績"

    # 3日以上のデータがあれば線形トレンド予測を付与（Prophet代替の軽量・無料予測）
    if len(daily) >= 3 and forecast_days > 0:
        x = np.arange(len(daily), dtype=float)
        y = daily["投稿数"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        last_date = daily["日付"].max()
        pred_rows = []
        for step in range(1, forecast_days + 1):
            pred_val = max(0.0, float(intercept + slope * (len(daily) - 1 + step)))
            pred_rows.append(
                {
                    "日付": last_date + pd.Timedelta(days=step),
                    "投稿数": round(pred_val, 1),
                    "いいね合計": np.nan,
                    "平均好意度": np.nan,
                    "平均好意度(%)": np.nan,
                    "区分": "トレンド予測",
                }
            )
        daily = pd.concat([daily, pd.DataFrame(pred_rows)], ignore_index=True)

    return daily


def recluster_with_constraints(
    df: pd.DataFrame,
    n_clusters: int = 5,
    min_similarity: float = 0.05,
) -> pd.DataFrame:
    """事前条件で絞り込まれたデータに対し、クラスター数とコサイン類似度閾値を一律適用して動的再クラスタリング"""
    out = df.copy().reset_index(drop=True)
    n = len(out)
    if n == 0:
        return out

    if n < 3:
        out["umap_x"] = np.arange(n, dtype=float)
        out["umap_y"] = np.zeros(n, dtype=float)
        out["cluster"] = 0
        out["context_similarity"] = 1.0
        out["cluster_label"] = "島0: 少量トピック"
        return out

    texts = out["text"].astype(str).tolist()
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), max_features=600)
    tfidf = vectorizer.fit_transform(texts)

    n_comp = min(2, tfidf.shape[1] - 1, n - 1)
    if n_comp >= 2:
        svd = TruncatedSVD(n_components=2, random_state=42)
        coords = svd.fit_transform(tfidf)
        out["umap_x"] = np.round(coords[:, 0] * 3.5, 4)
        out["umap_y"] = np.round(coords[:, 1] * 3.5, 4)
    else:
        out["umap_x"] = np.arange(n, dtype=float)
        out["umap_y"] = np.zeros(n, dtype=float)

    k = max(2, min(int(n_clusters), n))
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    raw_labels = km.fit_predict(tfidf)

    dense_centroids = km.cluster_centers_
    sims = np.zeros(n, dtype=float)
    final_labels = raw_labels.copy()
    for i in range(n):
        c = raw_labels[i]
        sim_val = float(cosine_similarity(tfidf[i], dense_centroids[c].reshape(1, -1))[0, 0])
        sims[i] = round(sim_val, 3)
        if sim_val < float(min_similarity):
            final_labels[i] = -1

    out["context_similarity"] = sims
    out["cluster"] = final_labels
    return apply_keyword_island_labels(out)


def select_top_comments_balanced(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """上位エンゲージメントコメント抽出において、各クラスター（島）から最低1件以上を必ず含めて返す"""
    if len(df) == 0:
        return df.copy()
    if "cluster" not in df.columns:
        return df.sort_values("like_count", ascending=False).head(top_n).copy()

    guaranteed_indices: list[Any] = []
    for _, grp in df.groupby("cluster"):
        top_idx = grp.sort_values("like_count", ascending=False).index[0]
        guaranteed_indices.append(top_idx)

    guaranteed_set = set(guaranteed_indices)
    remain_slots = max(0, int(top_n) - len(guaranteed_indices))
    rest = df.drop(index=list(guaranteed_set)).sort_values("like_count", ascending=False)
    extra_indices = rest.head(remain_slots).index.tolist()

    combined = df.loc[guaranteed_indices + extra_indices].sort_values("like_count", ascending=False)
    return combined.copy()


def parse_top_replies(raw_replies: Any, max_n: int = 3) -> list[dict[str, Any]]:
    """top_replies 列（JSON文字列またはリスト）からいいね数上位3件の返信を抽出"""
    if raw_replies is None or (isinstance(raw_replies, float) and np.isnan(raw_replies)):
        return []
    items: list[dict[str, Any]] = []
    if isinstance(raw_replies, list):
        items = [r for r in raw_replies if isinstance(r, dict)]
    elif isinstance(raw_replies, str) and raw_replies.strip():
        try:
            parsed = json.loads(raw_replies)
            if isinstance(parsed, list):
                items = [r for r in parsed if isinstance(r, dict)]
        except json.JSONDecodeError:
            items = [{"text": raw_replies.strip(), "like_count": 0}]

    sorted_items = sorted(items, key=lambda x: int(x.get("like_count", 0) or 0), reverse=True)
    return sorted_items[:max_n]


def classify_posting_styles(df: pd.DataFrame) -> pd.DataFrame:
    """文字数・感嘆符/絵文字・タイムスタンプ・返信数・文脈極性に基づき投稿スタイルを客観分類"""
    out = df.copy()
    if len(out) == 0:
        out["posting_style"] = []
        return out

    styles = []
    for _, row in out.iterrows():
        text = str(row.get("text", "")).strip()
        length = len(text)
        replies = int(row.get("reply_count", 0) or 0)
        polarity = str(row.get("polarity", "neutral"))
        has_timestamp = bool(re.search(r"\b\d{1,2}:\d{2}\b", text))
        has_excitement = bool(re.search(r"[!！✨❤👏😭🔥ww草]+", text))

        if has_timestamp:
            styles.append("⏱️ タイムスタンプ共有型（見どころ案内）")
        elif replies >= 2 or "?" in text or "？" in text:
            styles.append("💬 議論・質問型（会話・意見交換）")
        elif length >= 60:
            styles.append("📝 長文考察・感想型（詳細な文脈記述）")
        elif polarity == "both":
            styles.append("⚖️ 両面評価・葛藤型（ポジネガ混在）")
        elif polarity == "negative":
            styles.append("⚠️ 批判・改善要望型（ネガティブ文脈）")
        elif has_excitement or polarity == "positive":
            styles.append("🔥 熱狂・共感リアクション型（短文称賛）")
        else:
            styles.append("💬 一般短文・その他型")

    out["posting_style"] = styles
    return out