import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[2]
INPUT_PARQUET = ROOT_DIR / "data" / "outputs" / "clustered_comments.parquet"
RAG_DIR = ROOT_DIR / "data" / "outputs" / "rag"
EMBED_MODEL = "intfloat/multilingual-e5-small"


def build_parent_child_chunks(df: pd.DataFrame) -> tuple[dict, list[dict]]:
    parent_store: dict[str, dict] = {}
    child_records: list[dict] = []

    df = df.copy()
    df["masked_comment_text"] = df["masked_comment_text"].fillna("").astype(str).str.strip()
    df = df[df["masked_comment_text"] != ""].reset_index(drop=True)

    # Parent: post_id x cluster_id 単位で文脈を集約
    for (post_id, cluster_id), group in df.groupby(["post_id", "cluster_id"], sort=False):
        parent_id = f"{post_id}__c{cluster_id}"
        sorted_g = group.sort_values(by="likes", ascending=False)
        top_comments = []
        for _, row in sorted_g.head(15).iterrows():
            top_comments.append(
                f"[{row['comment_id']}] (likes={int(row['likes'])}) {row['masked_comment_text']}"
            )

        keywords = str(sorted_g["cluster_keywords"].iloc[0]) if "cluster_keywords" in sorted_g else ""
        channel_name = str(sorted_g["channel_name"].iloc[0]) if "channel_name" in sorted_g else ""
        posted_min = str(sorted_g["posted_at"].min()) if "posted_at" in sorted_g else ""
        posted_max = str(sorted_g["posted_at"].max()) if "posted_at" in sorted_g else ""

        parent_store[parent_id] = {
            "parent_id": parent_id,
            "post_id": str(post_id),
            "channel_name": channel_name,
            "cluster_id": int(cluster_id),
            "cluster_keywords": keywords,
            "comment_count": int(len(group)),
            "total_likes": int(group["likes"].sum()),
            "posted_range": f"{posted_min} ~ {posted_max}",
            "parent_context": "\n".join(top_comments),
        }

        # Child: 各コメントを親IDに紐づけて保持
        for _, row in group.iterrows():
            child_records.append(
                {
                    "comment_id": str(row["comment_id"]),
                    "parent_id": parent_id,
                    "post_id": str(post_id),
                    "channel_name": channel_name,
                    "cluster_id": int(cluster_id),
                    "cluster_keywords": keywords,
                    "likes": int(row["likes"]),
                    "hierarchy_level": str(row.get("hierarchy_level", "")),
                    "posted_at": str(row.get("posted_at", "")),
                    "text": str(row["masked_comment_text"]),
                }
            )

    return parent_store, child_records


def main() -> None:
    if not INPUT_PARQUET.exists():
        raise FileNotFoundError(f"{INPUT_PARQUET} が見つかりません。")

    RAG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(INPUT_PARQUET)
    parent_store, child_records = build_parent_child_chunks(df)

    print(f"[INFO] Parents: {len(parent_store)}, Children: {len(child_records)}")
    print(f"[INFO] Encoding child chunks with {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL)
    passages = [f"passage: {r['text']}" for r in child_records]
    embeddings = model.encode(
        passages,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # Windows 日本語パスでも安全に保存するためバイト列経由で書き出し
    index_bytes = faiss.serialize_index(index).tobytes()
    (RAG_DIR / "child_comments.index").write_bytes(index_bytes)
    (RAG_DIR / "child_metadata.json").write_text(
        json.dumps(child_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RAG_DIR / "parent_store.json").write_text(
        json.dumps(parent_store, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "embedding_model": EMBED_MODEL,
        "vector_dim": int(dim),
        "n_parents": len(parent_store),
        "n_children": len(child_records),
    }
    (RAG_DIR / "rag_index_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] Saved FAISS index and Parent-Child store to {RAG_DIR}")


if __name__ == "__main__":
    main()