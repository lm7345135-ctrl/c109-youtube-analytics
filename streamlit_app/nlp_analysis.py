import json
import os
import re
from collections import Counter
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

POS_LEXICON = {
    "最高": 1.0, "神": 1.0, "神回": 1.0, "神曲": 1.0, "鳥肌": 1.0, "泣いた": 0.9, "泣く": 0.8, "泣ける": 0.8,
    "感動": 0.9, "好き": 0.8, "大好き": 1.0, "すこ": 0.8, "可愛い": 0.8, "かわいい": 0.8, "美しい": 0.9, "綺麗": 0.8,
    "尊い": 1.0, "素晴らしい": 0.9, "すごい": 0.8, "凄い": 0.8, "熱い": 0.7, "楽しい": 0.8, "楽しみ": 0.8,
    "面白い": 0.8, "面白": 0.7, "天才": 0.9, "つよい": 0.7, "強い": 0.6, "ありがとう": 0.8, "感謝": 0.8,
    "優勝": 0.8, "雅": 0.8, "エモい": 0.8, "良き": 0.7, "良い": 0.7, "良かった": 0.8, "よかった": 0.8,
    "嬉しい": 0.8, "うれしい": 0.8, "期待": 0.4, "応援": 0.8, "おめでとう": 0.9, "心地よい": 0.8, "名曲": 0.9,
    "いい": 0.5, "ナイス": 0.7, "草": 0.5, "ww": 0.5, "笑": 0.5, "素敵": 0.8, "かっこいい": 0.8, "カッコいい": 0.8,
    "chills": 1.0, "amazing": 0.9, "love": 0.9, "best": 0.9, "great": 0.8, "next level": 1.0,
    "미쳤": 0.9, "소름": 1.0, "레전드": 1.0, "太神": 1.0,
}

NEG_LEXICON = {
    "最悪": 1.0, "ひどい": 0.9, "酷い": 0.9, "ゴミ": 1.0, "クソ": 1.0, "改悪": 1.0,
    "不満": 0.8, "残念": 0.7, "微妙": 0.6, "つまらない": 0.9, "飽きた": 0.7, "炎上": 0.9,
    "バグ": 0.7, "きつい": 0.7, "キツい": 0.7, "辛い": 0.6, "つらい": 0.6, "しんどい": 0.7, "無理": 0.7,
    "嫌い": 0.9, "やめて": 0.7, "寒い": 0.6, "劣化": 0.9, "課金圧": 0.8, "天井": 0.5, "爆死": 0.8, "重い": 0.5,
    "悪い": 0.8, "ダメ": 0.7, "駄目": 0.7, "詐欺": 1.0, "終わってる": 0.9, "オワコン": 0.9,
    "渋い": 0.7, "萎え": 0.8, "不安": 0.6, "心配": 0.5, "改善して": 0.7, "めんどい": 0.6, "怖い": 0.5,
    "bad": 0.8, "worst": 1.0, "hate": 1.0, "terrible": 0.9, "boring": 0.8, "disappointed": 0.8,
}

FAN_PRAISE_SOFTEN_NEG = {"しんどい", "無理", "つらい", "辛い", "やばい"}
FAN_PRAISE_TRIGGERS = ("尊", "泣いた", "泣ける", "可愛", "かわい", "美し", "好き", "最高", "神")

NEGATION_PATTERNS = ("ない", "なく", "じゃな", "ではな", "ません", "ず", "not ", "never ", "no ")
INTENSIFIERS = ("マジで", "本当に", "超", "すごく", "めっちゃ", "過去最高", "ガチで", "honestly", "really", "so ")
ADVERSATIVES = ("けど", "けれど", "だが", "しかし", "のに", "が、", "but ", "however")

POLARITY_JA_MAP = {
    "positive": "ポジティブのみ",
    "negative": "ネガティブのみ",
    "both": "両方（混在）",
    "neutral": "いずれでもない（中立）",
}

VALID_POSTING_STYLES = (
    "称賛・熱狂",
    "批判・改善要望",
    "長文考察・解説",
    "質問・議論",
    "見どころ共有（タイムスタンプ）",
    "雑談・その他",
)

DATETIME_CANDIDATE_COLS = (
    "published_at",
    "created_at",
    "comment_date",
    "posted_at",
    "timestamp",
    "date",
)

COMMON_STOP_WORDS = {
    "こと", "もの", "これ", "それ", "あれ", "よう", "感じ", "動画", "コメント",
    "https", "http", "さん", "本当", "ほんと", "マジ", "めっちゃ", "すぎ", "すぎる",
    "www", "ｗｗ", "今回", "自分", "みんな", "とこ", "ところ", "やつ",
    "する", "して", "した", "なる", "ある", "いる", "ない", "いい", "良い",
    "思い", "思った", "見たい", "見た", "言った", "行った", "なった", "だった",
    "the", "and", "for", "that", "this", "with", "from", "just", "very",
}

JAPANESE_TOKEN_PATTERN = re.compile(
    r"[ァ-ヶー]{2,}[一-龥]{1,4}"
    r"|[一-龥]{1,4}[ァ-ヶー]{2,}"
    r"|[一-龥]{1,3}(?:らしい|しい|ない|たい|った|いた|い)"
    r"|[ァ-ヶー]{2,}"
    r"|[一-龥]{2,}"
    r"|[A-Za-z]{3,}"
)


def _clean_text_for_nlp(text: str) -> str:
    """YouTube・X 共通のノイズ（URL・メンション・RT・ハッシュ記号）を特徴量計算前に除去する"""
    s = str(text)
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"@[A-Za-z0-9_]+", " ", s)
    s = re.sub(r"\bRT\b", " ", s, flags=re.IGNORECASE)
    s = s.replace("#", " ").replace("＃", " ")
    return s.strip()


def _normalize_exclude_terms(exclude_terms: list[str] | None) -> set[str]:
    terms: set[str] = set()
    for raw in (exclude_terms or []):
        cleaned = str(raw).replace("#", " ").replace("＃", " ").replace(" ", " ").strip()
        for part in cleaned.split():
            p = part.strip().lower()
            if len(p) >= 2:
                terms.add(p)
    return terms


def _is_excluded_token(token: str, exclude_set: set[str]) -> bool:
    low = token.lower()
    if low in COMMON_STOP_WORDS:
        return True
    for ex in exclude_set:
        if low == ex or (len(ex) >= 3 and (low in ex or ex in low)):
            return True
    return False


def _tokenize_japanese_words(text: str, exclude_set: set[str] | None = None) -> list[str]:
    """複合語・送り仮名付き表現を優先保持する軽量トークナイザ"""
    cleaned = _clean_text_for_nlp(text)
    raw_tokens = JAPANESE_TOKEN_PATTERN.findall(cleaned)
    ex = exclude_set or set()
    return [w for w in raw_tokens if not _is_excluded_token(w, ex)]


def _try_gemini_embeddings(texts: list[str], api_key: str | None) -> np.ndarray | None:
    """GEMINI_API_KEY が利用可能な場合のみ裏方で Gemini Embedding を取得する（失敗時は None）"""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key or len(texts) == 0 or len(texts) > 600:
        return None
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=key)
        all_vecs: list[list[float]] = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch = [t[:400] if t.strip() else " " for t in texts[i : i + batch_size]]
            resp = client.models.embed_content(model="text-embedding-004", contents=batch)
            embs = getattr(resp, "embeddings", None)
            if not embs or len(embs) != len(batch):
                return None
            for emb in embs:
                vals = getattr(emb, "values", None)
                if not vals:
                    return None
                all_vecs.append(list(vals))
        arr = np.asarray(all_vecs, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            return None
        return normalize(arr, norm="l2")
    except Exception:
        return None


def _build_dense_semantic_vectors(
    cleaned_texts: list[str],
    exclude_set: set[str],
    n_clusters: int,
    gemini_api_key: str | None = None,
) -> tuple[np.ndarray, str]:
    """Gemini Embedding を優先し、未設定・失敗時は ハイブリッドTF-IDF + SVD + L2正規化 へフォールバック"""
    gemini_vecs = _try_gemini_embeddings(cleaned_texts, gemini_api_key)
    if gemini_vecs is not None:
        return gemini_vecs, "Gemini Embedding API (text-embedding-004)"

    n = len(cleaned_texts)
    mats = []

    try:
        word_docs = [" ".join(_tokenize_japanese_words(t, exclude_set=exclude_set)) for t in cleaned_texts]
        non_empty_ratio = sum(1 for d in word_docs if d.strip()) / max(1, n)
        if non_empty_ratio >= 0.35:
            max_df_val = 0.55 if n >= 20 else 0.90
            min_df_val = 2 if n >= 30 else 1
            w_vec = TfidfVectorizer(
                token_pattern=r"(?u)\b\S+\b",
                max_df=max_df_val,
                min_df=min_df_val,
                sublinear_tf=True,
                max_features=1200,
            )
            w_mat = w_vec.fit_transform(word_docs)
            if w_mat.shape[1] >= 2:
                mats.append(w_mat)
    except ValueError:
        pass

    try:
        c_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 3),
            max_df=0.80 if n >= 20 else 1.0,
            min_df=2 if n >= 30 else 1,
            sublinear_tf=True,
            max_features=800,
        )
        c_mat = c_vec.fit_transform(cleaned_texts)
        if c_mat.shape[1] >= 2:
            weight = 0.45 if mats else 1.0
            mats.append(c_mat * weight)
    except ValueError:
        pass

    if not mats:
        fallback_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), max_features=600)
        combined = fallback_vec.fit_transform(cleaned_texts)
    elif len(mats) == 1:
        combined = mats[0]
    else:
        combined = hstack(mats).tocsr()

    max_rank = min(24, combined.shape[1] - 1, n - 1)
    if max_rank >= 2:
        svd = TruncatedSVD(n_components=max_rank, random_state=42)
        dense = svd.fit_transform(combined)
        dense = normalize(dense, norm="l2")
    else:
        dense = normalize(combined.toarray(), norm="l2")

    return np.asarray(dense, dtype=np.float32), "ローカル意味圧縮 (ハイブリッドTF-IDF + SVD)"


def compute_axis_semantic_scores(
    df: pd.DataFrame,
    x_query: str = "",
    y_query: str = "",
    gemini_api_key: str | None = None,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """縦軸上部・横軸右部の入力語との意味類似度（Gemini Embedding 優先）で2次元座標を計算する"""
    xq = str(x_query or "").strip()
    yq = str(y_query or "").strip()
    if len(df) == 0 or (not xq and not yq):
        return None

    texts = [_clean_text_for_nlp(t) for t in df["text"].astype(str).tolist()]
    n = len(texts)
    extra_queries: list[str] = []
    x_idx = -1
    y_idx = -1
    if xq:
        x_idx = n + len(extra_queries)
        extra_queries.append(_clean_text_for_nlp(xq) or xq)
    if yq:
        y_idx = n + len(extra_queries)
        extra_queries.append(_clean_text_for_nlp(yq) or yq)

    all_vecs, backend = _build_dense_semantic_vectors(
        texts + extra_queries,
        exclude_set=set(),
        n_clusters=2,
        gemini_api_key=gemini_api_key,
    )
    doc_vecs = all_vecs[:n]
    raw_low = df["text"].astype(str).str.lower().tolist()

    def _sim_for_query(q_str: str, q_pos: int) -> np.ndarray:
        q_vec = all_vecs[q_pos : q_pos + 1]
        sims = cosine_similarity(doc_vecs, q_vec).ravel()
        sims = np.clip(sims, 0.0, 1.0)
        q_terms = [t for t in q_str.replace(" ", " ").lower().split() if len(t) >= 1]
        if q_terms:
            bonus = np.array(
                [0.18 if any(term in txt for term in q_terms) else 0.0 for txt in raw_low],
                dtype=float,
            )
            sims = np.clip(sims + bonus, 0.0, 1.0)
        return np.round(sims, 4)

    x_vals = _sim_for_query(xq, x_idx) if x_idx >= 0 else df["umap_x"].to_numpy(dtype=float)
    y_vals = _sim_for_query(yq, y_idx) if y_idx >= 0 else df["umap_y"].to_numpy(dtype=float)
    return x_vals, y_vals, backend


def score_semantic_query_match(
    df: pd.DataFrame,
    query: str,
    strictness: str = "標準",
    gemini_api_key: str | None = None,
) -> tuple[pd.Series, pd.Series, str]:
    """入力された文意・要求に近いコメントをコサイン類似度で判定する（緩め/標準/厳しめ対応）"""
    q = str(query or "").strip()
    if len(df) == 0 or not q:
        return (
            pd.Series(False, index=df.index),
            pd.Series(0.0, index=df.index),
            "",
        )

    texts = [_clean_text_for_nlp(t) for t in df["text"].astype(str).tolist()]
    n = len(texts)
    q_clean = _clean_text_for_nlp(q) or q
    all_vecs, backend = _build_dense_semantic_vectors(
        texts + [q_clean],
        exclude_set=set(),
        n_clusters=2,
        gemini_api_key=gemini_api_key,
    )
    doc_vecs = all_vecs[:n]
    q_vec = all_vecs[n : n + 1]
    sims = np.clip(cosine_similarity(doc_vecs, q_vec).ravel(), 0.0, 1.0)

    q_terms = [t for t in q.replace(" ", " ").lower().split() if len(t) >= 1]
    raw_low = df["text"].astype(str).str.lower().tolist()
    if q_terms:
        lex_hits = np.array(
            [sum(1 for term in q_terms if term in txt) / len(q_terms) for txt in raw_low],
            dtype=float,
        )
        sims = np.clip(sims + lex_hits * 0.28, 0.0, 1.0)

    is_gemini = "Gemini" in backend
    if is_gemini:
        thresh_map = {"緩め": 0.48, "標準": 0.58, "厳しめ": 0.68}
    else:
        thresh_map = {"緩め": 0.14, "標準": 0.24, "厳しめ": 0.36}
    threshold = float(thresh_map.get(strictness, thresh_map["標準"]))

    scores_s = pd.Series(np.round(sims, 4), index=df.index)
    matched_s = scores_s >= threshold
    return matched_s, scores_s, backend


def _evaluate_cluster_diversity(
    dense_vecs: np.ndarray,
    labels: np.ndarray,
    centroids_norm: np.ndarray,
) -> dict[str, Any]:
    """クラスターの分離度（シルエット係数）と重心間の最大類似度を定量評価する"""
    normal_mask = labels != -1
    normal_labels = labels[normal_mask]
    unique_normal = sorted(int(c) for c in set(normal_labels.tolist()))

    sil: float | None = None
    if len(unique_normal) >= 2 and len(normal_labels) > len(unique_normal):
        try:
            sil = round(float(silhouette_score(dense_vecs[normal_mask], normal_labels, metric="cosine")), 3)
        except Exception:
            sil = None

    max_c_sim: float | None = None
    if len(unique_normal) >= 2 and centroids_norm.shape[0] > max(unique_normal):
        try:
            sub_centroids = centroids_norm[unique_normal]
            sim_mat = cosine_similarity(sub_centroids)
            np.fill_diagonal(sim_mat, -1.0)
            max_c_sim = round(float(np.max(sim_mat)), 3)
        except Exception:
            max_c_sim = None

    warning = ""
    if max_c_sim is not None and max_c_sim >= 0.78:
        warning = "似た話題のクラスター同士が存在します。クラスター形成数を 1〜2 減らすと違いがより明確になります。"
    elif sil is not None and sil < 0.05:
        warning = "話題の境界がやや重なっています。クラスター形成数を減らすか、単語フィルタでテーマを絞ると分離しやすくなります。"

    return {
        "silhouette": sil,
        "max_centroid_sim": max_c_sim,
        "n_normal_clusters": len(unique_normal),
        "warning": warning,
    }


def score_context_sentiment(text: str, likes: int = 0) -> dict[str, Any]:
    s = str(text).strip()
    if not s:
        return {
            "pos_score": 0.0, "neg_score": 0.0, "sentiment": 0.5,
            "polarity": "neutral", "pos_neg_ratio": "ポジ 0.00 : ネガ 0.00",
        }

    clauses = [s]
    weights = [1.0]
    has_adversative = False
    for adv in ADVERSATIVES:
        if adv in s.lower():
            idx = s.lower().rfind(adv)
            if 0 < idx < len(s) - 2:
                clauses = [s[:idx], s[idx + len(adv):]]
                weights = [0.75, 1.25]
                has_adversative = True
                break

    pos_total = 0.0
    neg_total = 0.0

    for clause, w in zip(clauses, weights):
        low = clause.lower()
        boost = 1.25 if any(it in low for it in INTENSIFIERS) else 1.0
        has_praise_in_clause = any(tr in clause for tr in FAN_PRAISE_TRIGGERS)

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
                if (not has_adversative) and has_praise_in_clause and (word in FAN_PRAISE_SOFTEN_NEG):
                    pos_total += val * 0.35 * w * boost
                    continue
                window = low[neg_idx : neg_idx + len(word) + 8]
                if any(ng in window for ng in NEGATION_PATTERNS):
                    pos_total += val * 0.65 * w * boost
                else:
                    neg_total += val * w * boost

    if pos_total > neg_total and ("!" in s or "！" in s):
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


def refine_context_with_gemini(
    df: pd.DataFrame,
    gemini_api_key: str | None = None,
    max_items: int = 120,
) -> pd.DataFrame:
    """GEMINI_API_KEY がある場合のみ、上位コメントの文脈ポジネガ・投稿スタイルをバッチ補完する（失敗時はそのまま返却）"""
    if os.getenv("PYTEST_CURRENT_TEST") or len(df) == 0:
        return df
    key = (gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        return df

    out = df.copy()
    target_indices = out.sort_values("like_count", ascending=False).head(max(1, int(max_items))).index.tolist()
    if not target_indices:
        return out

    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=key)
        batch_size = 40
        for start in range(0, len(target_indices), batch_size):
            batch_idx = target_indices[start : start + batch_size]
            payload = [
                {"id": i, "text": str(out.at[row_idx, "text"])[:220]}
                for i, row_idx in enumerate(batch_idx)
            ]
            prompt = (
                "以下のSNSコメントを文脈（皮肉・推し語りの肯定表現・逆接）を踏まえて分類し、JSON配列のみで返してください。\n"
                "style は複数の要素が混ざる場合でも、書き手が最も強く伝えたい主目的（一番強い個性）を1つだけ選んでください。\n"
                "各要素のキー: id(int), pos(0.0〜1.0), neg(0.0〜1.0), "
                "polarity('positive'|'negative'|'both'|'neutral'), "
                f"style({list(VALID_POSTING_STYLES)}のいずれか)\n"
                f"対象: {json.dumps(payload, ensure_ascii=False)}"
            )
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            raw = str(getattr(resp, "text", "")).strip()
            m = re.search(r"\[.*\]", raw, re.DOTALL)
            if not m:
                continue
            parsed = json.loads(m.group(0))
            if not isinstance(parsed, list):
                continue
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                local_id = item.get("id")
                if not isinstance(local_id, int) or not (0 <= local_id < len(batch_idx)):
                    continue
                row_idx = batch_idx[local_id]
                pos_v = float(np.clip(float(item.get("pos", out.at[row_idx, "pos_score"])), 0.0, 1.0))
                neg_v = float(np.clip(float(item.get("neg", out.at[row_idx, "neg_score"])), 0.0, 1.0))
                pol_v = str(item.get("polarity", out.at[row_idx, "polarity"]))
                if pol_v not in POLARITY_JA_MAP:
                    pol_v = str(out.at[row_idx, "polarity"])
                style_v = str(item.get("style", ""))

                out.at[row_idx, "pos_score"] = round(pos_v, 3)
                out.at[row_idx, "neg_score"] = round(neg_v, 3)
                out.at[row_idx, "sentiment"] = round(float(np.clip(0.5 + 0.48 * (pos_v - neg_v), 0.02, 0.98)), 3)
                out.at[row_idx, "polarity"] = pol_v
                out.at[row_idx, "polarity_ja"] = POLARITY_JA_MAP[pol_v]
                out.at[row_idx, "pos_neg_ratio"] = f"ポジ {pos_v:.2f} : ネガ {neg_v:.2f}"
                if style_v in VALID_POSTING_STYLES and "posting_style" in out.columns:
                    out.at[row_idx, "posting_style"] = style_v
    except Exception:
        return df

    return out


def extract_stage_keywords(texts: list[str], top_n: int = 4, exclude_terms: list[str] | None = None) -> list[str]:
    ex_set = _normalize_exclude_terms(exclude_terms)
    tokens: list[str] = []
    for t in texts:
        tokens.extend(_tokenize_japanese_words(str(t), exclude_set=ex_set))
    if not tokens:
        return []
    return [w for w, _ in Counter(tokens).most_common(top_n)]


def extract_cooccurrence_pairs(
    texts: list[str],
    top_n: int = 3,
    exclude_terms: list[str] | None = None,
) -> list[str]:
    """同一コメント内で共起する単語ペアの上位 top_n 件を '語A × 語B' 形式で返す"""
    ex_set = _normalize_exclude_terms(exclude_terms)
    pair_counts: Counter = Counter()
    for t in texts:
        uniq_tokens = sorted(set(_tokenize_japanese_words(str(t), exclude_set=ex_set)))
        if len(uniq_tokens) >= 2:
            for a, b in combinations(uniq_tokens[:15], 2):
                pair_counts[(a, b)] += 1
    if not pair_counts:
        return []
    return [f"{a} × {b}" for (a, b), _ in pair_counts.most_common(top_n)]


def _top_keyword_label(texts: list[str], exclude_terms: list[str] | None = None) -> str:
    kws = extract_stage_keywords(texts, top_n=3, exclude_terms=exclude_terms)
    return "・".join(kws) if kws else "一般トピック"


def _compute_ctfidf_cluster_keywords(
    df: pd.DataFrame,
    top_n: int = 3,
    exclude_terms: list[str] | None = None,
) -> dict[int, list[str]]:
    ex_set = _normalize_exclude_terms(exclude_terms)
    normal_cids = [c for c in sort_cluster_ids_special_last(df["cluster"].unique().tolist()) if c != -1]
    if not normal_cids:
        return {}

    cluster_counters: dict[int, Counter] = {}
    global_counts: Counter = Counter()
    total_tokens_per_cluster: list[int] = []

    for cid in normal_cids:
        grp_texts = df[df["cluster"] == cid]["text"].astype(str).tolist()
        toks: list[str] = []
        for t in grp_texts:
            toks.extend(_tokenize_japanese_words(t, exclude_set=ex_set))
        cnt = Counter(toks)
        cluster_counters[cid] = cnt
        global_counts.update(cnt)
        total_tokens_per_cluster.append(max(1, sum(cnt.values())))

    avg_tokens = float(np.mean(total_tokens_per_cluster)) if total_tokens_per_cluster else 1.0

    scored_by_cluster: dict[int, list[tuple[str, float]]] = {}
    for cid in normal_cids:
        cnt = cluster_counters[cid]
        scores: list[tuple[str, float]] = []
        for word, tf_c in cnt.items():
            tf_all = max(1, global_counts[word])
            idf = float(np.log1p(avg_tokens / tf_all))
            concentration = tf_c / tf_all
            score = tf_c * idf * (0.5 + concentration)
            scores.append((word, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        scored_by_cluster[cid] = scores

    used_words: set[str] = set()
    result: dict[int, list[str]] = {}
    for cid in normal_cids:
        chosen: list[str] = []
        for w, _ in scored_by_cluster[cid]:
            if w not in used_words:
                chosen.append(w)
                used_words.add(w)
            if len(chosen) >= top_n:
                break
        if len(chosen) < top_n:
            for w, _ in scored_by_cluster[cid]:
                if w not in chosen:
                    chosen.append(w)
                if len(chosen) >= top_n:
                    break
        result[cid] = chosen

    return result


def sort_cluster_ids_special_last(cluster_ids: list[int]) -> list[int]:
    normal = sorted(int(c) for c in cluster_ids if int(c) != -1)
    special = [int(c) for c in cluster_ids if int(c) == -1]
    return normal + special


def apply_keyword_island_labels(
    df: pd.DataFrame,
    global_keywords: list[str] | None = None,
    per_cluster_keywords: dict[int, list[str]] | None = None,
    exclude_terms: list[str] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    if len(out) == 0 or "cluster" not in out.columns:
        return out

    g_kws = [k.strip() for k in (global_keywords or []) if k and k.strip()]
    pc_kws = per_cluster_keywords or {}
    ctfidf_map = _compute_ctfidf_cluster_keywords(out, top_n=3, exclude_terms=exclude_terms)

    label_map: dict[int, str] = {}
    for cid in sort_cluster_ids_special_last(out["cluster"].unique().tolist()):
        grp = out[out["cluster"] == cid]
        c_kws = [k.strip() for k in pc_kws.get(cid, []) if k and k.strip()]
        active_kws = c_kws if c_kws else g_kws

        if cid == -1:
            if active_kws:
                label_map[cid] = f"特殊クラスター（類似度閾値未満）: {'・'.join(active_kws[:3])}"
            else:
                label_map[cid] = "特殊クラスター（類似度閾値未満）"
        else:
            disp_num = cid + 1
            if active_kws:
                label_map[cid] = f"クラスター{disp_num}: {'・'.join(active_kws[:3])}"
            else:
                distinct_kws = ctfidf_map.get(cid, [])
                kw = "・".join(distinct_kws) if distinct_kws else _top_keyword_label(grp["text"].tolist(), exclude_terms=exclude_terms)
                label_map[cid] = f"クラスター{disp_num}: {kw}"

    out["cluster_label"] = out["cluster"].map(label_map)
    return out


def _extract_contrasting_keywords(df_a: pd.DataFrame, df_b: pd.DataFrame) -> tuple[list[str], list[str]]:
    kws_a = extract_stage_keywords(df_a["text"].astype(str).tolist(), top_n=12)
    kws_b = extract_stage_keywords(df_b["text"].astype(str).tolist(), top_n=12)
    shared = set(kws_a) & set(kws_b)
    uniq_a = [w for w in kws_a if w not in shared][:2]
    uniq_b = [w for w in kws_b if w not in shared][:2]
    return uniq_a, uniq_b


def _describe_pole_specifically(sub_df: pd.DataFrame, uniq_kws: list[str], role_hint: str) -> str:
    if len(sub_df) == 0:
        return f"{role_hint}の声"

    avg_len = float(sub_df["text"].astype(str).str.len().mean())
    pos_rate = float((sub_df["polarity"] == "positive").mean()) if "polarity" in sub_df.columns else 0.0
    neg_rate = float((sub_df["polarity"] == "negative").mean()) if "polarity" in sub_df.columns else 0.0
    both_rate = float((sub_df["polarity"] == "both").mean()) if "polarity" in sub_df.columns else 0.0

    kw_str = "・".join(uniq_kws[:2]) if uniq_kws else ""

    if neg_rate >= 0.25 or both_rate >= 0.20:
        return f"{kw_str}への要望や課題を議論する声" if kw_str else "課題や改善点を議論する声"
    if avg_len >= 42:
        return f"{kw_str}を詳しく考察・解説する長文の声" if kw_str else "演出や背景を詳しく考察する長文の声"
    if pos_rate >= 0.40:
        return f"{kw_str}の良さに感動・称賛する声" if kw_str else "見どころに感動・称賛する声"
    if kw_str:
        return f"{kw_str}に反応するライトな感想の声"
    return f"{role_hint}の感想の声"


def _try_gemini_axis_phrase(left_samples: list[str], right_samples: list[str]) -> tuple[str, str] | None:
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        prompt = (
            "以下のSNSコメント群Aと群Bの対比が一目で分かるように、同じ単語や語尾を繰り返さず、それぞれ12〜18文字の具体的な日本語フレーズにしてください。\n"
            "出力は必ずJSON形式 {\"a\": \"...\", \"b\": \"...\"} のみにしてください。\n"
            f"群A: {left_samples[:3]}\n"
            f"群B: {right_samples[:3]}"
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        raw = str(getattr(resp, "text", "")).strip()
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            a_txt = str(obj.get("a", "")).strip()[:20]
            b_txt = str(obj.get("b", "")).strip()[:20]
            if a_txt and b_txt and a_txt != b_txt:
                return a_txt, b_txt
    except Exception:
        return None
    return None


def describe_umap_axes(df: pd.DataFrame) -> tuple[str, str]:
    if len(df) < 4 or not {"umap_x", "umap_y", "text"}.issubset(df.columns):
        return (
            "横軸（左：演出や場面への感動の声 ⇔ 右：システムや仕様を議論する声）",
            "縦軸（下：短いリアクションの声<br>⇔ 上：具体的な考察・長文の声）",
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
        uniq_l, uniq_r = _extract_contrasting_keywords(left_df, right_df)
        x_left = _describe_pole_specifically(left_df, uniq_l, "場面への共感")
        x_right = _describe_pole_specifically(right_df, uniq_r, "別テーマへの議論")
        if x_left == x_right:
            x_right = "別の視点から話題を広げる声"

    ai_y = _try_gemini_axis_phrase(bot_df["text"].astype(str).tolist(), top_df["text"].astype(str).tolist())
    if ai_y:
        y_bot, y_top = ai_y
    else:
        uniq_b, uniq_t = _extract_contrasting_keywords(bot_df, top_df)
        y_bot = _describe_pole_specifically(bot_df, uniq_b, "テンポの良い短文反応")
        y_top = _describe_pole_specifically(top_df, uniq_t, "具体的な感想・考察")
        if y_bot == y_top:
            y_top = "より詳しく背景を語る長文の声"

    return (
        f"横軸（左：{x_left} ⇔ 右：{x_right}）",
        f"縦軸（下：{y_bot}<br>⇔ 上：{y_top}）",
    )


def extract_datetime_series(df: pd.DataFrame) -> tuple[pd.Series | None, str | None]:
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
    exclude_terms: list[str] | None = None,
    gemini_api_key: str | None = None,
    seed_comment_ids: list[str] | None = None,
) -> pd.DataFrame:
    """
    コメントをクラスタリングする。
    seed_comment_ids が指定された場合は、選択されたコメント群を各クラスターの中心として
    全コメントを重複なく最も類似度が高い1つのクラスターへ排他割り当てする。
    """
    out = df.copy().reset_index(drop=True)
    n = len(out)
    if n == 0:
        return out

    if n < 3:
        out["umap_x"] = np.arange(n, dtype=float)
        out["umap_y"] = np.zeros(n, dtype=float)
        out["cluster"] = 0
        out["context_similarity"] = 1.0
        out["cluster_label"] = "クラスター1: 少量トピック"
        out.attrs["embedding_backend"] = "少量データ直接配置"
        out.attrs["diversity_metrics"] = {"silhouette": None, "max_centroid_sim": None, "n_normal_clusters": 1, "warning": ""}
        return out

    ex_set = _normalize_exclude_terms(exclude_terms)
    cleaned_texts = [_clean_text_for_nlp(t) for t in out["text"].astype(str).tolist()]

    dense_vecs, backend_name = _build_dense_semantic_vectors(
        cleaned_texts,
        exclude_set=ex_set,
        n_clusters=int(n_clusters),
        gemini_api_key=gemini_api_key,
    )

    if dense_vecs.shape[1] >= 2 and n >= 3:
        svd_2d = TruncatedSVD(n_components=2, random_state=42)
        coords = svd_2d.fit_transform(dense_vecs)
        out["umap_x"] = np.round(coords[:, 0] * 3.5, 4)
        out["umap_y"] = np.round(coords[:, 1] * 3.5, 4)
    else:
        out["umap_x"] = np.arange(n, dtype=float)
        out["umap_y"] = np.zeros(n, dtype=float)

    # 重複を除いた有効なシードインデックスを取得
    seed_indices: list[int] = []
    if seed_comment_ids and "comment_id" in out.columns:
        cid_to_idx = {str(cid): idx for idx, cid in enumerate(out["comment_id"].astype(str).tolist())}
        seen_idx: set[int] = set()
        for scid in seed_comment_ids:
            idx = cid_to_idx.get(str(scid))
            if idx is not None and idx not in seen_idx:
                seed_indices.append(idx)
                seen_idx.add(idx)

    k = max(2, min(int(n_clusters), n))

    if len(seed_indices) >= 2:
        # 複数シード指定：各シードをクラスター1, 2, ... の中心とし、全コメントを排他割り当て
        centroids_norm = normalize(dense_vecs[seed_indices], norm="l2")
        sim_matrix = cosine_similarity(dense_vecs, centroids_norm)
        best_c = np.argmax(sim_matrix, axis=1)
        best_sim = np.max(sim_matrix, axis=1)

        final_labels = best_c.copy()
        sims = np.round(np.maximum(0.0, best_sim), 3)
        for i in range(n):
            if sims[i] < float(min_similarity):
                final_labels[i] = -1
        # 各シード自身は必ず担当クラスターに固定（重複なし）
        for c_idx, doc_idx in enumerate(seed_indices):
            final_labels[doc_idx] = c_idx
            sims[doc_idx] = 1.0

    elif len(seed_indices) == 1:
        # 1件シード指定：類似コメントをクラスター1（0）に排他割り当てし、残りを自動クラスタリング
        s_idx = seed_indices[0]
        seed_vec = normalize(dense_vecs[s_idx : s_idx + 1], norm="l2")
        sim_to_seed = cosine_similarity(dense_vecs, seed_vec).ravel()

        thresh_c0 = max(float(min_similarity), float(np.quantile(sim_to_seed, max(0.5, 1.0 - 1.0 / k))))
        in_c0 = sim_to_seed >= thresh_c0
        in_c0[s_idx] = True

        final_labels = np.full(n, -1, dtype=int)
        sims = np.zeros(n, dtype=float)
        final_labels[in_c0] = 0
        sims[in_c0] = np.round(np.maximum(0.0, sim_to_seed[in_c0]), 3)
        sims[s_idx] = 1.0

        rem_indices = np.where(~in_c0)[0]
        centroids_list = [seed_vec[0]]
        if len(rem_indices) >= 2 and k >= 2:
            rem_k = min(k - 1, len(rem_indices))
            km_rem = KMeans(n_clusters=rem_k, random_state=42, n_init=10)
            rem_raw = km_rem.fit_predict(dense_vecs[rem_indices])
            rem_centroids = normalize(km_rem.cluster_centers_, norm="l2")
            for c_vec in rem_centroids:
                centroids_list.append(c_vec)
            for local_i, doc_i in enumerate(rem_indices):
                c_sub = int(rem_raw[local_i])
                sim_val = float(cosine_similarity(dense_vecs[doc_i : doc_i + 1], rem_centroids[c_sub : c_sub + 1])[0, 0])
                sims[doc_i] = round(max(0.0, sim_val), 3)
                final_labels[doc_i] = (c_sub + 1) if sim_val >= float(min_similarity) else -1
        elif len(rem_indices) == 1:
            final_labels[rem_indices[0]] = 1
            sims[rem_indices[0]] = 1.0
            centroids_list.append(dense_vecs[rem_indices[0]])
        centroids_norm = normalize(np.vstack(centroids_list), norm="l2")

    else:
        # 従来の自動クラスタリング（KMeans）
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        raw_labels = km.fit_predict(dense_vecs)

        centroids_norm = normalize(km.cluster_centers_, norm="l2")
        sims = np.zeros(n, dtype=float)
        final_labels = raw_labels.copy()
        for i in range(n):
            c = raw_labels[i]
            sim_val = float(cosine_similarity(dense_vecs[i].reshape(1, -1), centroids_norm[c].reshape(1, -1))[0, 0])
            sims[i] = round(max(0.0, sim_val), 3)
            if sim_val < float(min_similarity):
                final_labels[i] = -1

    out["context_similarity"] = sims
    out["cluster"] = final_labels
    out = apply_keyword_island_labels(out, exclude_terms=exclude_terms)
    out.attrs["embedding_backend"] = backend_name
    out.attrs["diversity_metrics"] = _evaluate_cluster_diversity(dense_vecs, final_labels, centroids_norm)
    return out


def select_top_comments_balanced(
    df: pd.DataFrame,
    top_n: int = 15,
    min_per_cluster: int = 1,
) -> pd.DataFrame:
    if len(df) == 0:
        return df.copy()
    if "cluster" not in df.columns:
        return df.sort_values("like_count", ascending=False).head(top_n).copy()

    guaranteed_indices: list[Any] = []
    for cid in sort_cluster_ids_special_last(df["cluster"].unique().tolist()):
        grp = df[df["cluster"] == cid].sort_values("like_count", ascending=False)
        guaranteed_indices.extend(grp.head(max(1, int(min_per_cluster))).index.tolist())

    guaranteed_set = set(guaranteed_indices)
    remain_slots = max(0, int(top_n) - len(guaranteed_indices))
    rest = df.drop(index=list(guaranteed_set)).sort_values("like_count", ascending=False)
    extra_indices = rest.head(remain_slots).index.tolist()

    combined = df.loc[guaranteed_indices + extra_indices].sort_values("like_count", ascending=False)
    return combined.copy()


def parse_top_replies(raw_replies: Any, max_n: int = 3) -> list[dict[str, Any]]:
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
    """各コメントの特徴スコアを全カテゴリで算出し、最も強い個性（主目的）を1つ採用する"""
    out = df.copy()
    if len(out) == 0:
        out["posting_style"] = []
        return out
    if "posting_style" in out.columns and out["posting_style"].isin(VALID_POSTING_STYLES).all():
        return out

    styles = []
    for _, row in out.iterrows():
        text = str(row.get("text", "")).strip()
        length = len(text)
        replies = int(row.get("reply_count", 0) or 0)
        pos_score = float(row.get("pos_score", 0.0) or 0.0)
        neg_score = float(row.get("neg_score", 0.0) or 0.0)
        polarity = str(row.get("polarity", "neutral"))

        has_ts = bool(re.search(r"\b(?:\d{1,2}:)?\d{1,2}:\d{2}\b", text))
        scene_cues = sum(1 for w in ("ここ", "シーン", "秒", "分", "場面", "リピート") if w in text)
        score_highlight = (4.0 if has_ts else 0.0) + (0.6 if (has_ts and scene_cues > 0) else 0.0)

        req_cues = sum(
            1 for w in ("改善", "修正", "やめて", "してほしい", "直して", "ひどい", "最悪", "課金圧", "渋い", "きつい", "不満", "劣化", "改悪", "残念", "つらい")
            if w in text
        )
        score_crit = (
            neg_score * 2.8
            + req_cues * 0.9
            + (0.7 if polarity == "negative" else 0.0)
            + (0.3 if (polarity == "both" and neg_score >= pos_score) else 0.0)
        )

        analysis_cues = sum(
            1 for w in ("考察", "理由", "つまり", "構造", "比較", "演出", "カメラワーク", "背景", "伏線", "解説", "史実", "元ネタ", "モチーフ", "構成", "表現", "対比", "緻密", "完成度")
            if w in text
        )
        score_analysis = min(analysis_cues, 3) * 0.95 + (1.5 if length >= 55 else (0.7 if length >= 40 else 0.0))

        q_cues = sum(1 for w in ("どう思", "なぜ", "なんで", "誰か", "教えて", "ですか", "かな？", "思う？", "議論", "意見") if w in text)
        has_real_q = ("?" in text or "？" in text) and length >= 14
        score_discuss = (1.6 if has_real_q else 0.0) + q_cues * 0.9 + (1.1 if replies >= 3 else (0.6 if replies >= 2 else 0.0))

        praise_cues = sum(
            1 for w in ("最高", "神", "鳥肌", "泣いた", "感動", "好き", "尊い", "可愛い", "美しい", "ありがとう", "優勝", "素晴らしい", "凄い", "すごい")
            if w in text
        )
        has_ex = bool(re.search(r"[!！]", text))
        score_praise = (
            pos_score * 2.5
            + min(praise_cues, 3) * 0.65
            + (0.4 if (has_ex and pos_score >= 0.25) else 0.0)
            + (0.5 if polarity == "positive" else 0.0)
        )

        candidate_scores = {
            "見どころ共有（タイムスタンプ）": score_highlight,
            "批判・改善要望": score_crit,
            "長文考察・解説": score_analysis,
            "質問・議論": score_discuss,
            "称賛・熱狂": score_praise,
        }
        best_style, best_val = max(candidate_scores.items(), key=lambda kv: kv[1])
        styles.append(best_style if best_val >= 0.9 else "雑談・その他")

    out["posting_style"] = styles
    return out