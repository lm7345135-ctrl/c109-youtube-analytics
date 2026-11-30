import json
import os
import time
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[2]
RAG_DIR = ROOT_DIR / "data" / "outputs" / "rag"
EMBED_MODEL = "intfloat/multilingual-e5-small"
GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
]


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# ③ JSON Schema (Structured Outputs) 定義
class CitedEvidence(BaseModel):
    comment_id: str = Field(..., description="参照した実コメントのcomment_id")
    reason: str = Field(..., description="そのコメントが回答の根拠になる理由")


class RagStructuredAnswer(BaseModel):
    answer: str = Field(..., description="根拠コメントのみに基づいた簡潔な日本語回答")
    cited_comments: list[CitedEvidence] = Field(
        ..., min_length=1, description="必ず1件以上の実コメントIDを引用"
    )
    confidence: Literal["high", "medium", "low"] = Field(..., description="根拠の確度")


class GroundedRagEngine:
    def __init__(
        self,
        similarity_threshold: float = 0.83,
        nli_threshold: float = 0.72,
        top_k: int = 5,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.nli_threshold = nli_threshold
        self.top_k = top_k

        index_path = RAG_DIR / "child_comments.index"
        if not index_path.exists():
            raise FileNotFoundError("FAISS インデックスがありません。先に build_faiss_index.py を実行してください。")

        buf = np.frombuffer(index_path.read_bytes(), dtype=np.uint8)
        self.index = faiss.deserialize_index(buf)
        self.children: list[dict] = json.loads((RAG_DIR / "child_metadata.json").read_text(encoding="utf-8"))
        self.parents: dict[str, dict] = json.loads((RAG_DIR / "parent_store.json").read_text(encoding="utf-8"))
        self.embedder = SentenceTransformer(EMBED_MODEL)

    def retrieve(self, query: str) -> list[dict]:
        q_vec = self.embedder.encode([f"query: {query}"], normalize_embeddings=True)
        q_vec = np.asarray(q_vec, dtype=np.float32)
        scores, indices = self.index.search(q_vec, self.top_k)

        hits = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.children):
                continue
            item = dict(self.children[idx])
            item["similarity"] = float(score)
            hits.append(item)
        return hits

    def compute_nli_consistency(self, answer: str, cited_texts: list[str]) -> float:
        """④ 回答文と引用根拠コメント群の事実整合性スコア（軽量NLI/含意近似）を算出"""
        if not answer.strip() or not cited_texts:
            return 0.0
        vecs = self.embedder.encode(
            [f"query: {answer}"] + [f"passage: {t}" for t in cited_texts],
            normalize_embeddings=True,
        )
        ans_vec = vecs[0]
        ev_vecs = vecs[1:]
        sims = np.dot(ev_vecs, ans_vec)
        return float(np.max(sims))

    def _call_gemini_with_fallback(self, client: genai.Client, prompt: str, retries_per_model: int = 1) -> tuple[str, str]:
        """混雑(503/429)や非対応(404)時に次のモデルへ自動フォールバック"""
        last_exc: Exception | None = None
        for model_name in GEMINI_MODELS:
            for attempt in range(retries_per_model + 1):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=RagStructuredAnswer,
                            temperature=0.1,
                        ),
                    )
                    return response.text, model_name
                except Exception as exc:
                    last_exc = exc
                    err_str = str(exc)
                    is_transient = any(k in err_str for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))
                    if is_transient and attempt < retries_per_model:
                        print(f"  [WARN] {model_name} 混雑のため 2 秒後に再試行...")
                        time.sleep(2)
                        continue
                    print(f"  [WARN] {model_name} 失敗 -> 次モデルへフォールバック")
                    break
        raise RuntimeError(f"全モデル呼び出し失敗: {last_exc}")

    def query(self, question: str) -> dict:
        hits = self.retrieve(question)
        max_sim = max((h["similarity"] for h in hits), default=0.0)

        # ① コサイン類似度閾値フィルタ（根拠不足時は定型フォールバックで棄却）
        if not hits or max_sim < self.similarity_threshold:
            return {
                "question": question,
                "status": "rejected_low_similarity",
                "used_model": None,
                "max_similarity": round(max_sim, 4),
                "answer": "該当する十分な根拠コメントが見つからなかったため、回答を控えます。",
                "cited_comment_ids": [],
                "schema_violation": False,
                "citation_valid": True,
                "nli_score": 0.0,
            }

        parent_blocks = []
        seen_parents = set()
        for h in hits:
            pid = h["parent_id"]
            if pid not in seen_parents and pid in self.parents:
                seen_parents.add(pid)
                p = self.parents[pid]
                parent_blocks.append(
                    f"=== Parent {pid} (keywords: {p['cluster_keywords']}) ===\n{p['parent_context']}"
                )

        allowed_comments: dict[str, str] = {
            c["comment_id"]: c["text"]
            for c in self.children
            if c["parent_id"] in seen_parents
        }

        context_text = "\n\n".join(parent_blocks)
        prompt = (
            "あなたはYouTubeコメント分析アシスタントです。\n"
            "以下の【検索根拠コメント】に書かれている事実のみを使い、質問に回答してください。\n"
            "根拠にない推測や外部知識は一切書かないでください。\n"
            "必ず実在する [comment_id] を cited_comments に引用してください。\n\n"
            f"【検索根拠コメント】\n{context_text}\n\n"
            f"【質問】\n{question}"
        )

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            return {
                "question": question,
                "status": "skipped_no_gemini_key",
                "used_model": None,
                "max_similarity": round(max_sim, 4),
                "answer": "GEMINI_API_KEY 未設定のため検索ステップのみ検証しました。",
                "cited_comment_ids": list(allowed_comments.keys())[:3],
                "schema_violation": False,
                "citation_valid": True,
                "nli_score": 1.0,
            }

        client = genai.Client(api_key=api_key)
        try:
            raw_text, used_model = self._call_gemini_with_fallback(client, prompt)
            parsed = RagStructuredAnswer.model_validate_json(raw_text)
        except ValidationError as exc:
            return {
                "question": question,
                "status": "schema_violation",
                "used_model": None,
                "max_similarity": round(max_sim, 4),
                "answer": f"JSON Schema 検証エラーにより棄却しました: {exc}",
                "cited_comment_ids": [],
                "schema_violation": True,
                "citation_valid": False,
                "nli_score": 0.0,
            }
        except Exception as exc:
            return {
                "question": question,
                "status": "api_unavailable",
                "used_model": None,
                "max_similarity": round(max_sim, 4),
                "answer": f"API の一時的な混雑/障害により取得できませんでした: {exc}",
                "cited_comment_ids": [],
                "schema_violation": False,
                "citation_valid": False,
                "nli_score": 0.0,
            }

        # ② 実コメントIDの引用強制（Citation Grounding）検証
        cited_ids = [c.comment_id for c in parsed.cited_comments]
        valid_cited_ids = [cid for cid in cited_ids if cid in allowed_comments]
        citation_valid = len(valid_cited_ids) > 0 and len(valid_cited_ids) == len(cited_ids)

        # ④ NLI 事実整合性チェック
        cited_texts = [allowed_comments[cid] for cid in valid_cited_ids]
        nli_score = self.compute_nli_consistency(parsed.answer, cited_texts)

        status = "ok"
        if not citation_valid:
            status = "rejected_invalid_citation"
        elif nli_score < self.nli_threshold:
            status = "rejected_low_nli"

        return {
            "question": question,
            "status": status,
            "used_model": used_model,
            "max_similarity": round(max_sim, 4),
            "answer": parsed.answer,
            "cited_comment_ids": valid_cited_ids,
            "confidence": parsed.confidence,
            "schema_violation": False,
            "citation_valid": citation_valid,
            "nli_score": round(nli_score, 4),
        }


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    engine = GroundedRagEngine()

    test_queries = [
        "タクトやラヴズなどのキャラクターや軌跡について、ファンはどのような感想や盛り上がりを示していますか？",
        "火星の不動産価格と量子コンピュータの税金計算方法を教えてください",  # 根拠不足による棄却テスト
    ]
    results = []
    for q in test_queries:
        res = engine.query(q)
        results.append(res)
        print(f"\n[Q] {q}")
        print(
            f"  status={res['status']} | model={res['used_model']} | "
            f"max_sim={res['max_similarity']} | nli={res['nli_score']} | cites={res['cited_comment_ids']}"
        )
        print(f"  answer={res['answer']}")

    out_path = RAG_DIR / "rag_smoke_test.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved RAG smoke test report to {out_path}")


if __name__ == "__main__":
    main()