import os
import re

import pandas as pd
import requests
from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 42

MULTILINGUAL_PRESETS = {
    "英語（演出称賛スラング）": "The choreography and lighting sync honestly gave me chills, next level stage production!",
    "韓国語（ライブ・推し熱狂）": "이번 라이브 연출 진짜 미쳤다... 소름 돋아서 눈물 나옴 ㅠㅠ 레전드 무대!",
    "繁体字（イベント・ビジュアル評価）": "這次的舞台演出跟服裝設計真的太神了！看完直接起雞皮疙瘩，超級感動！",
}

LANG_LABELS = {
    "ja": "日本語 (ja)",
    "en": "英語 (en)",
    "ko": "韓国語 (ko)",
    "zh-tw": "繁体字中国語 (zh-tw)",
    "zh-cn": "簡体字中国語 (zh-cn)",
}


def detect_language_code(text: str) -> str:
    """langdetect + 文字種ヒューリスティックで言語コードを安定判定"""
    s = str(text).strip()
    if not s:
        return "unknown"
    if re.search(r"[가-힣]", s):
        return "ko"
    if re.search(r"[ぁ-んァ-ヶ]", s):
        return "ja"
    try:
        code = detect(s).lower()
    except LangDetectException:
        code = "en" if re.search(r"[A-Za-z]{3,}", s) else "unknown"
    if code.startswith("zh"):
        # 繁体字特有の文字が含まれる場合は zh-tw を優先
        if re.search(r"[這跟設計真看起雞超級動體圖為]", s):
            return "zh-tw"
        return code
    return code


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

    top_row = ctx.iloc[0]
    second_hint = f"また、{citations[1]} のように熱量の高い反応も目立っています。" if len(ctx) >= 2 else ""
    fallback_answer = (
        f"「{label}」のファン目線でお答えします。「{question}」については、"
        f"特に『{top_row['text']}』という声（{citations[0]}・いいね{int(top_row['like_count'])}件）に象徴されるように、"
        f"演出の細部や熱量への共感が非常に強いのが特徴です。{second_hint}"
        f"企画ではこの体験価値をさらに深掘りすると刺さりやすいと考えます。"
    )
    return {"answer": fallback_answer, "citations": citations, "mode": "rag_deterministic"}


def analyze_multilingual_comment(text: str) -> dict:
    """単一コメントの言語自動判定（langdetect）＋文化的文脈・ミーム解説"""
    lang_code = detect_language_code(text)
    lang_label = LANG_LABELS.get(lang_code, f"その他 ({lang_code})")
    low = text.lower()

    prompt = (
        f"以下の{lang_label}コメントに含まれるスラング・ミーム・文化的背景を、"
        f"日本のコンテンツ企画者向けに2文以内で簡潔に解説してください。\n\nコメント: {text}"
    )
    llm_note = _call_gemini_if_available(prompt)
    if llm_note:
        return {
            "lang_code": lang_code,
            "lang_label": lang_label,
            "cultural_note": llm_note,
            "mode": "gemini_api",
        }

    # 多言語ミーム・スラング辞書による決定論的解説
    hints = []
    if "chills" in low or "goosebumps" in low:
        hints.append("'gave me chills' は日本の「鳥肌が立った・神演出」に相当する最上級の称賛スラング。")
    if "next level" in low or "peak" in low or "goat" in low:
        hints.append("'next level / peak' は既存のライブ・アニメ基準を超えた完成度への驚きを示す英語圏ミーム。")
    if "미쳤" in text or "소름" in text or "레전드" in text:
        hints.append("韓国語ネットスラング「미쳤다（ヤバい・最高）」「소름（鳥肌）」「레전드（神回）」は熱狂的な称賛表現。")
    if "ㅠㅠ" in text or "ㅜㅜ" in text:
        hints.append("「ㅠㅠ」は涙を表す韓国語顔文字で、感動・尊さで泣きそうな感情を強調する用法。")
    if "太神" in text or "起雞皮疙瘩" in text or "神作" in text:
        hints.append("繁体字圏（台湾・香港）の「太神了（神すぎる）」「起雞皮疙瘩（鳥肌）」は演出・衣装への最高評価表現。")

    if not hints:
        if lang_code == "ja":
            hints.append("日本語コメント。国内コミュニティの文脈に沿ったリアクションとして分類されます。")
        else:
            hints.append(f"{lang_label}圏のファンリアクション。日本の演出・熱量と同期して盛り上がる越境エンゲージメント指標。")

    return {
        "lang_code": lang_code,
        "lang_label": lang_label,
        "cultural_note": " ".join(hints),
        "mode": "langdetect_lexicon",
    }


def explain_multilingual_context(df: pd.DataFrame) -> list[dict]:
    """データセット内の海外コメントを抽出し、langdetect ベースで文化文脈解説を生成"""
    if len(df) == 0:
        return []
    if "language" in df.columns:
        non_ja = df[df["language"].astype(str).str.lower() != "ja"]
    else:
        non_ja = df[df["text"].astype(str).apply(lambda s: detect_language_code(s) != "ja")]

    results = []
    for _, row in non_ja.sort_values("like_count", ascending=False).head(5).iterrows():
        text = str(row["text"])
        cid = row.get("comment_id", "C_INTL")
        analyzed = analyze_multilingual_comment(text)
        results.append(
            {
                "comment_id": cid,
                "like_count": int(row["like_count"]),
                "lang_label": analyzed["lang_label"],
                "original_text": text,
                "cultural_note": analyzed["cultural_note"],
            }
        )
    return results