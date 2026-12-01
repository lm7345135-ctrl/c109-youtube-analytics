import json
import random
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
INPUT_PARQUET = ROOT_DIR / "data" / "outputs" / "clustered_comments.parquet"
LLM_DIR = ROOT_DIR / "data" / "outputs" / "llm"
SEED = 42


def load_custom_terms(root_dir: Path) -> list[str]:
    """リポジトリ内の custom_dict.csv があれば専門用語語彙を抽出"""
    candidates = list(root_dir.rglob("custom_dict.csv"))
    if not candidates:
        return []
    terms: list[str] = []
    for line in candidates[0].read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        surface = line.split(",")[0].strip()
        if surface and len(surface) >= 2:
            terms.append(surface)
    return sorted(set(terms))


def build_datasets(df: pd.DataFrame, custom_terms: list[str]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    df = df.copy()
    df["masked_comment_text"] = df["masked_comment_text"].fillna("").astype(str).str.strip()
    df = df[df["masked_comment_text"].str.len() >= 8].reset_index(drop=True)

    train_records: list[dict] = []
    golden_records: list[dict] = []

    # 1. クラスタ×動画単位の要約・論点抽出 Instruction タスク生成
    grouped = list(df.groupby(["post_id", "cluster_id"], sort=False))
    rng.shuffle(grouped)

    for idx, ((post_id, cluster_id), group) in enumerate(grouped):
        top_g = group.sort_values(by="likes", ascending=False).head(5)
        keywords = str(top_g["cluster_keywords"].iloc[0]) if "cluster_keywords" in top_g else ""
        comments_block = "\n".join(
            f"- [{r['comment_id']}] (likes={int(r['likes'])}) {r['masked_comment_text']}"
            for _, r in top_g.iterrows()
        )
        top_comment = str(top_g["masked_comment_text"].iloc[0])
        top_cid = str(top_g["comment_id"].iloc[0])

        instruction = (
            "あなたはYouTubeコメント分析の専門家です。"
            "与えられたコメント群と特徴語のみを根拠に、ファンの反応・盛り上がりポイントを1〜2文の日本語で簡潔に要約し、"
            "必ず根拠となる実コメントIDを1件以上明記してください。"
        )
        input_text = f"【特徴語】{keywords}\n【コメント群】\n{comments_block}"
        output_text = (
            f"特徴語（{keywords}）を中心に、特に「{top_comment[:80]}」といった反応が支持を集めています。"
            f"（根拠コメントID: {top_cid}）"
        )

        record = {
            "id": f"cluster_{post_id}_c{cluster_id}",
            "instruction": instruction,
            "input": input_text,
            "output": output_text,
            "expected_comment_ids": [str(r["comment_id"]) for _, r in top_g.iterrows()],
            "keywords": keywords,
        }

        # 先頭10件を固定ゴールデンデータセット（評価用）、残りを学習用に分離
        if len(golden_records) < 10 and int(cluster_id) != -1:
            golden_records.append(record)
        else:
            train_records.append(record)

    # 2. カスタム辞書語彙を使った専門用語ドメイン適応タスクを学習データに追加
    for term in custom_terms[:60]:
        matched = df[df["masked_comment_text"].str.contains(term, regex=False, na=False)]
        if matched.empty:
            continue
        sample_row = matched.sort_values(by="likes", ascending=False).iloc[0]
        train_records.append(
            {
                "id": f"term_{term}",
                "instruction": "以下の専門用語・固有名詞を含むファンコメントの文脈を正確に読み取り、反応の要点を簡潔に説明してください。",
                "input": f"【対象用語】{term}\n【コメント】[{sample_row['comment_id']}] {sample_row['masked_comment_text']}",
                "output": f"「{term}」に言及したコメントであり、ファンは「{sample_row['masked_comment_text'][:80]}」と反応しています。（根拠コメントID: {sample_row['comment_id']}）",
                "expected_comment_ids": [str(sample_row["comment_id"])],
                "keywords": term,
            }
        )

    # ゴールデンデータが不足した場合の補完
    if len(golden_records) < 5 and len(train_records) > 5:
        golden_records.extend(train_records[: 5 - len(golden_records)])
        train_records = train_records[5 - len(golden_records) :]

    return train_records, golden_records


def main() -> None:
    if not INPUT_PARQUET.exists():
        raise FileNotFoundError(f"{INPUT_PARQUET} が見つかりません。")

    LLM_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(INPUT_PARQUET)
    custom_terms = load_custom_terms(ROOT_DIR)

    train_records, golden_records = build_datasets(df, custom_terms)

    train_path = LLM_DIR / "instruction_train.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    golden_path = LLM_DIR / "golden_benchmark.json"
    golden_path.write_text(
        json.dumps(golden_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    meta = {
        "seed": SEED,
        "n_custom_terms_loaded": len(custom_terms),
        "n_train_records": len(train_records),
        "n_golden_records": len(golden_records),
    }
    (LLM_DIR / "dataset_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] Custom terms: {len(custom_terms)} | Train: {len(train_records)} | Golden: {len(golden_records)}")
    print(f"[OK] Saved datasets to {LLM_DIR}")


if __name__ == "__main__":
    main()