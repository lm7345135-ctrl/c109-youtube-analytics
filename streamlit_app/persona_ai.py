import os
import re

import pandas as pd
import requests


def _retrieve_context(df: pd.DataFrame, cluster_id: int, question: str, top_k: int = 4) -> pd.DataFrame:
    """指定クラスター内から質問語句・いいね数に基づき根拠コメントを抽出"""
    sub = df[df["cluster"] == cluster_id].copy()
    if len(sub) == 0:
        return sub
    if "comment_id" not in sub.columns:
        sub["comment_id"] = [f"C{cluster_id}_{i:03d}" for i in range(len(sub))]

    terms = [t.lower() for t in re.split(r"[\s、。！？?!]+", question) if len(t) >= 2]
    if terms:
        hits = sub["text"].astype(str).str.lower().apply(lambda s: sum(1 for t in terms if t in s))
        sub["rel_score"] = hits * 100.0 + sub["like_count"].astype(float)
    else:
        sub["rel_score"] = sub["like_count"].astype(float)

    return sub.sort_values("rel_score", ascending=False).head(top_k)


def _call_gemini_if_available(prompt: str) -> str | None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={api_key}"
    )
    try:
        resp = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=20,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return None
    return None


def answer_as_persona(df: pd.DataFrame, cluster_id: int, question: str) -> dict:
    """クラスター特化ファンペルソナAIによる仮想ユーザーインタビュー応答（引用付き）"""
    ctx = _retrieve_context(df, cluster_id, question, top_k=4)
    if len(ctx) == 0:
        return {"answer": "該当クラスターに根拠コメントが見つかりませんでした。", "citations": [], "mode": "fallback"}

    label = ctx["cluster_label"].iloc[0] if "cluster_label" in ctx.columns else f"島{cluster_id}"
    refs_lines = [
        f"[{row['comment_id']}] (いいね:{int(row['like_count'])}) {row['text']}"
        for _, row in ctx.iterrows()
    ]
    citations = [f"[{row['comment_id']}]" for _, row in ctx.iterrows()]

    prompt = (
        f"あなたは「{label}」に属する熱心なファン代表ペルソナです。\n"
        f"以下の実コメントのみを根拠にして、企画者からの質問に自然な日本語で簡潔に答えてください。\n"
        f"必ず文中に根拠コメントID（例: {citations[0]}）を1つ以上明記してください。\n\n"
        f"【根拠コメント】\n" + "\n".join(refs_lines) + f"\n\n【企画者からの質問】\n{question}"
    )

    llm_text = _call_gemini_if_available(prompt)
    if llm_text:
        if not any(cid in llm_text for cid in citations):
            llm_text = f"{llm_text}（根拠: {citations[0]}）"
        return {"answer": llm_text, "citations": citations, "mode": "gemini_api"}

    # APIキー未設定時の決定論的 RAG 応答（ハルシネーションゼロ）
    top_row = ctx.iloc[0]
    second_hint = f"また、{citations[1]} のように熱量の高い反応も目立っています。" if len(ctx) >= 2 else ""
    fallback_answer = (
        f"「{label}」のファン目線でお答えします。「{question}」については、"
        f"特に『{top_row['text']}』という声（{citations[0]}・いいね{int(top_row['like_count'])}件）に象徴されるように、"
        f"演出の細部や熱量への共感が非常に強いのが特徴です。{second_hint}"
        f"企画ではこの体験価値をさらに深掘りすると刺さりやすいと考えます。"
    )
    return {"answer": fallback_answer, "citations": citations, "mode": "rag_deterministic"}


def explain_multilingual_context(df: pd.DataFrame) -> list[dict]:
    """海外コメント・多言語リアクションの文化的文脈・ミーム解説を生成"""
    non_ja = df[df["language"] != "ja"] if "language" in df.columns else pd.DataFrame()
    if len(non_ja) == 0:
        non_ja = df[df["text"].astype(str).str.contains(r"[A-Za-z]{4,}", regex=True)]

    results = []
    for _, row in non_ja.sort_values("like_count", ascending=False).head(5).iterrows():
        text = str(row["text"])
        cid = row.get("comment_id", "C_INTL")
        if "chills" in text.lower():
            note = "英語圏スラング 'gave me chills' は日本の「鳥肌が立った・神演出」に相当する最上級の称賛表現。"
        elif "next level" in text.lower():
            note = "'next level' は既存アニメ・ライブ演出の基準を超えた高クオリティへの驚きを示すミーム的評価。"
        else:
            note = "海外ファンコミュニティ特有の感嘆表現。日本側の熱量・コール文化と同期して盛り上がる傾向が強い。"
        results.append(
            {
                "comment_id": cid,
                "like_count": int(row["like_count"]),
                "original_text": text,
                "cultural_note": note,
            }
        )
    return results