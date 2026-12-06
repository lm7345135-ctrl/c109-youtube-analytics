import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
RAG_META = ROOT_DIR / "data" / "outputs" / "rag" / "child_metadata.json"
OUT_CSV = ROOT_DIR / "streamlit_app" / "data" / "clustered_comments.csv"


def _load_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    if isinstance(raw, dict):
        for key in ("items", "records", "documents", "chunks", "metadata", "data"):
            if key in raw and isinstance(raw[key], list):
                return [r for r in raw[key] if isinstance(r, dict)]
        return [
            {"_key_id": k, **(v if isinstance(v, dict) else {"text": str(v)})}
            for k, v in raw.items()
        ]
    return []


def _pick(rec: dict, keys: list[str], default=None):
    for k in keys:
        if k in rec and rec[k] is not None and rec[k] != "":
            return rec[k]
    meta = rec.get("metadata")
    if isinstance(meta, dict):
        for k in keys:
            if k in meta and meta[k] is not None and meta[k] != "":
                return meta[k]
    return default


def _compute_2d_coords(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """追加ライブラリ不要：文字2-gram TF-IDF + SVD で決定論的な2次元座標を算出"""
    n = len(texts)
    if n < 3:
        return np.arange(n, dtype=float), np.zeros(n, dtype=float)

    vocab_counter: Counter[str] = Counter()
    doc_grams: list[list[str]] = []
    for t in texts:
        clean = re.sub(r"\s+", "", t.lower())
        grams = [clean[i : i + 2] for i in range(max(0, len(clean) - 1))] or [clean]
        doc_grams.append(grams)
        vocab_counter.update(set(grams))

    vocab = [g for g, _ in vocab_counter.most_common(400)]
    g2i = {g: idx for idx, g in enumerate(vocab)}
    mat = np.zeros((n, max(1, len(vocab))), dtype=float)
    for r, grams in enumerate(doc_grams):
        for g in grams:
            if g in g2i:
                mat[r, g2i[g]] += 1.0

    # L2正規化 + 中心化
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.where(norms == 0, 1.0, norms)
    mat = mat - mat.mean(axis=0, keepdims=True)

    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    coords = u[:, :2] * s[:2]
    if coords.shape[1] < 2:
        coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])))
    return coords[:, 0] * 3.0, coords[:, 1] * 3.0


def _kmeans_2d(x: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42) -> np.ndarray:
    pts = np.column_stack([x, y])
    n = len(pts)
    k = min(k, max(1, n))
    rng = np.random.default_rng(seed)
    centers = pts[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(30):
        dists = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if mask.any():
                centers[c] = pts[mask].mean(axis=0)
    return labels


def _estimate_sentiment(text: str, likes: int) -> float:
    pos_words = ["最高", "神", "泣", "良", "好", "すご", "可愛", "美", "鳥肌", "great", "amazing", "love", "best", "chills"]
    neg_words = ["微妙", "残念", "ひど", "最悪", "きつ", "不満", "バグ", "悪", "bad", "worst", "hate"]
    low = text.lower()
    pos = sum(1 for w in pos_words if w in low)
    neg = sum(1 for w in neg_words if w in low)
    score = 0.68 + 0.08 * pos - 0.14 * neg + min(0.12, np.log1p(max(0, likes)) * 0.025)
    return round(float(np.clip(score, 0.15, 0.98)), 3)


def _detect_language(text: str) -> str:
    if re.search(r"[ぁ-んァ-ヶ一-龥]", text):
        return "ja"
    if re.search(r"[A-Za-z]{3,}", text):
        return "en"
    return "other"


def _top_keyword(texts: list[str]) -> str:
    tokens = []
    for t in texts:
        tokens.extend(re.findall(r"[ァ-ヶー]{2,}|[一-龥]{2,}|[A-Za-z]{4,}", t))
    stop = {"こと", "もの", "これ", "それ", "よう", "感じ", "動画", "コメント", "https", "http"}
    filtered = [w for w in tokens if w.lower() not in stop]
    if not filtered:
        return "トピック"
    return "・".join([w for w, _ in Counter(filtered).most_common(2)])


def main() -> None:
    if not RAG_META.exists():
        raise FileNotFoundError(f"実データファイルが見つかりません: {RAG_META}")

    records = _load_records(RAG_META)
    if not records:
        raise ValueError(f"有効なレコードが 0 件でした: {RAG_META}")

    rows = []
    for idx, rec in enumerate(records):
        text = str(_pick(rec, ["text", "comment_text", "text_display", "content", "chunk_text", "body"], "")).strip()
        if not text:
            continue
        cid = str(_pick(rec, ["comment_id", "id", "chunk_id", "_key_id"], f"R_{idx:04d}"))
        likes = int(float(_pick(rec, ["like_count", "likes", "likeCount"], 0) or 0))
        replies = int(float(_pick(rec, ["reply_count", "replies", "replyCount"], 0) or 0))
        cluster = _pick(rec, ["cluster", "cluster_id", "topic_id"], None)
        umap_x = _pick(rec, ["umap_x", "x"], None)
        umap_y = _pick(rec, ["umap_y", "y"], None)
        sentiment = _pick(rec, ["sentiment", "sentiment_score"], None)
        lang = _pick(rec, ["language", "lang"], None)

        rows.append(
            {
                "comment_id": cid,
                "text": text,
                "like_count": likes,
                "reply_count": replies,
                "cluster": int(cluster) if cluster is not None and str(cluster).lstrip("-").isdigit() else None,
                "umap_x": float(umap_x) if umap_x is not None else None,
                "umap_y": float(umap_y) if umap_y is not None else None,
                "sentiment": float(sentiment) if sentiment is not None else _estimate_sentiment(text, likes),
                "language": str(lang) if lang else _detect_language(text),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("テキストを含むレコードを抽出できませんでした。")

    # 座標が欠損している場合は SVD で2次元投影
    if df["umap_x"].isna().any() or df["umap_y"].isna().any():
        ux, uy = _compute_2d_coords(df["text"].tolist())
        df["umap_x"] = np.round(ux, 4)
        df["umap_y"] = np.round(uy, 4)

    # クラスタが欠損している場合は k-means で分割
    if df["cluster"].isna().any():
        k = min(5, max(2, len(df) // 8))
        df["cluster"] = _kmeans_2d(df["umap_x"].to_numpy(), df["umap_y"].to_numpy(), k=k)
    df["cluster"] = df["cluster"].astype(int)

    # クラスターごとの代表キーワードからラベル付与
    label_map = {}
    for c, grp in df.groupby("cluster"):
        kw = _top_keyword(grp["text"].tolist())
        label_map[c] = f"島{c}: {kw}"
    df["cluster_label"] = df["cluster"].map(label_map)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"[OK] Generated real dataset CSV: {OUT_CSV}")
    print(f"Rows: {len(df)} | Clusters: {df['cluster'].nunique()} | Languages: {df['language'].value_counts().to_dict()}")
    print(df[["comment_id", "cluster_label", "like_count", "sentiment", "text"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()