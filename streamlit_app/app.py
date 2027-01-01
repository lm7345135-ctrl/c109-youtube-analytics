import datetime
import html
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from ab_testing_report import (
    get_active_summary_model_and_map,
    render_ab_inline_section,
    render_hover_tip,
    render_sidebar_export_and_guide,
)
from data_sources import (
    SOURCE_MODES,
    call_cloud_run_fast_path,
    fetch_youtube_comments_with_replies,
    parse_x_dom_upload,
)
from nlp_analysis import (
    apply_keyword_island_labels,
    classify_posting_styles,
    compute_axis_semantic_scores,
    describe_umap_axes,
    enrich_sentiment_columns,
    extract_cooccurrence_pairs,
    extract_datetime_series,
    extract_stage_keywords,
    parse_top_replies,
    recluster_with_constraints,
    refine_context_with_gemini,
    score_semantic_query_match,
    select_top_comments_balanced,
    sort_cluster_ids_special_last,
)
from optimizers import (
    compute_learning_comment_boost,
    recommend_islands_bayesian,
    solve_portfolio_ga,
    solve_portfolio_pulp,
)
from persona_ai import (
    MODEL_CHOICES,
    MULTILINGUAL_PRESETS,
    analyze_multilingual_comment,
    answer_as_persona,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT_DIR / "data" / "outputs"
USER_PREFS_PATH = APP_DIR / "data" / "user_prefs.json"

ISLAND_PALETTE = [
    "#E63946", "#1D4ED8", "#16A34A", "#F97316",
    "#9333EA", "#06B6D4", "#EC4899", "#84CC16",
]

SOURCE_GUIDE_TEXT = {
    SOURCE_MODES[0]: "指定した YouTube チャンネルの最新複数動画から、親コメント・返信上位3件・投稿日時をまとめて取得します。",
    SOURCE_MODES[1]: "入力した検索キーワードでヒットした上位 YouTube 動画群のコメント・返信・投稿日時を横断集計します。",
    SOURCE_MODES[2]: "ブラウザ拡張機能で検索結果画面から抽出したローカル DOM ファイル（JSON/CSV）を取り込みます。",
    SOURCE_MODES[3]: "ブラウザ拡張機能で特定アカウント画面から抽出したローカル DOM ファイル（JSON/CSV）を取り込みます。",
}

st.set_page_config(
    page_title="C109 YouTube / X Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _strip_parens(text: str) -> str:
    s = re.sub(r"[（(][^）)]*[）)]", "", str(text))
    return re.sub(r"\s+", " ", s).strip()


def _format_ai_model_with_beginner_note(choice: str) -> str:
    base = _strip_parens(choice)
    low = base.lower()
    if "gemini" in low:
        return f"{base}（Google製の高精度AI・日本語の自然な要約に強い）"
    if "groq" in low:
        return f"{base}（超高速に応答するクラウドAI・待ち時間が短い）"
    if "hf" in low or "hugging" in low:
        return f"{base}（オープンソースAI・無料で幅広く試せる）"
    if "qlora" in low or "lora" in low:
        return f"{base}（軽量チューニングAI・特定ジャンル表現に特化）"
    return f"{base}（AIモデルによる自動回答）"


def _parse_exclude_terms(raw_query: str) -> list[str]:
    if not raw_query or "http" in raw_query.lower():
        return []
    cleaned = raw_query.replace(" ", " ").replace("#", " ").replace("＃", " ")
    return [t.strip() for t in cleaned.split() if len(t.strip()) >= 2]


def _get_gemini_api_key_silent() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        except Exception:
            key = ""
    return key


def _get_youtube_api_key_silent() -> str:
    yt_key = str(st.session_state.get("dev_yt_key", "") or os.getenv("YOUTUBE_API_KEY", "")).strip()
    if not yt_key:
        try:
            yt_key = str(st.secrets.get("YOUTUBE_API_KEY", "")).strip()
        except Exception:
            yt_key = ""
    return yt_key


def _extract_yt_video_id(url: str) -> str:
    s = str(url or "").strip()
    if not s:
        return ""
    m = re.search(r"(?:v=|youtu\.be/|shorts/|live/)([A-Za-z0-9_-]{11})", s)
    return m.group(1) if m else ""


def _reset_filters_on_new_data() -> None:
    cur_n = int(st.session_state.get("cluster_params", {}).get("n_clusters", 5))
    cur_sim = float(st.session_state.get("cluster_params", {}).get("min_sim", 0.05))
    st.session_state["cluster_params"] = {
        "min_likes": 0,
        "min_replies": 0,
        "n_clusters": cur_n,
        "min_sim": cur_sim,
        "date_range": None,
        "global_kws": ["", "", ""],
        "global_mode": "AND",
    }
    st.session_state["seed_comment_ids"] = []
    st.session_state["seed_by_slot"] = {}
    for k in list(st.session_state.keys()):
        if k.startswith("ikw_") or k.startswith("seed_slot_editor_") or k.startswith("raw_all_kw_"):
            st.session_state.pop(k, None)


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_video_recent_comments_cached(
    video_id: str,
    api_key: str,
    source_title: str = "",
    channel_title: str = "",
    video_url: str = "",
    max_results: int = 100,
) -> pd.DataFrame:
    if os.getenv("PYTEST_CURRENT_TEST") or not video_id or not api_key or len(video_id) != 11:
        return pd.DataFrame()
    try:
        resp = requests.get(
            "https://www.googleapis.com/youtube/v3/commentThreads",
            params={
                "part": "snippet",
                "videoId": video_id,
                "order": "time",
                "maxResults": min(100, max(20, int(max_results))),
                "textFormat": "plainText",
                "key": api_key,
            },
            timeout=10,
        )
        if resp.status_code != 200:
            return pd.DataFrame()
        rows = []
        for item in resp.json().get("items", []):
            top = item.get("snippet", {}).get("topLevelComment", {})
            sn = top.get("snippet", {})
            txt = str(sn.get("textDisplay", "") or "").strip()
            if not txt:
                continue
            rows.append(
                {
                    "comment_id": str(top.get("id", "") or item.get("id", "")),
                    "text": txt,
                    "like_count": int(sn.get("likeCount", 0) or 0),
                    "published_at": str(sn.get("publishedAt", "") or ""),
                    "platform": "youtube",
                    "source_title": source_title,
                    "channel_title": channel_title,
                    "video_url": video_url or f"https://www.youtube.com/watch?v={video_id}",
                }
            )
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=600, show_spinner=False)
def _cached_recluster(
    df: pd.DataFrame,
    n_clusters: int,
    min_similarity: float,
    exclude_terms: tuple[str, ...],
    gemini_api_key: str,
    seed_comment_ids: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, str, dict]:
    res = recluster_with_constraints(
        df,
        n_clusters=int(n_clusters),
        min_similarity=float(min_similarity),
        exclude_terms=list(exclude_terms),
        gemini_api_key=gemini_api_key or None,
        seed_comment_ids=list(seed_comment_ids) if seed_comment_ids else None,
    )
    res = classify_posting_styles(res)
    if gemini_api_key:
        res = refine_context_with_gemini(res, gemini_api_key=gemini_api_key, max_items=120)
    backend = str(res.attrs.get("embedding_backend", "ローカル意味圧縮 (ハイブリッドTF-IDF + SVD)"))
    div_metrics = dict(res.attrs.get("diversity_metrics", {}))
    return res, backend, div_metrics


@st.cache_data(ttl=600, show_spinner=False)
def _cached_axis_scores(
    df: pd.DataFrame,
    x_query: str,
    y_query: str,
    gemini_api_key: str,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    return compute_axis_semantic_scores(df, x_query=x_query, y_query=y_query, gemini_api_key=gemini_api_key or None)


@st.cache_data(ttl=600, show_spinner=False)
def _cached_semantic_match(
    df: pd.DataFrame,
    query: str,
    strictness: str,
    gemini_api_key: str,
) -> tuple[pd.Series, pd.Series, str]:
    return score_semantic_query_match(df, query=query, strictness=strictness, gemini_api_key=gemini_api_key or None)


def _has_youtube_source(df: pd.DataFrame) -> bool:
    if len(df) == 0:
        return False
    if "platform" in df.columns:
        plats = set(df["platform"].dropna().astype(str).str.lower().tolist())
        if "youtube" not in plats:
            return False
    else:
        if "video_url" not in df.columns:
            return False
        urls = df["video_url"].dropna().astype(str).str.lower()
        if not urls.str.contains("youtube.com|youtu.be", regex=True).any():
            return False

    has_title = "source_title" in df.columns and df["source_title"].dropna().astype(str).str.strip().ne("").any()
    has_url = "video_url" in df.columns and df["video_url"].dropna().astype(str).str.strip().ne("").any()
    return bool(has_title or has_url)


def _build_source_videos_table(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0 or not _has_youtube_source(df):
        return pd.DataFrame()
    work = df.copy()
    for col in ("source_title", "channel_title", "video_url"):
        if col not in work.columns:
            work[col] = ""
        work[col] = work[col].fillna("").astype(str)
    grouped = (
        work.groupby(["source_title", "channel_title", "video_url"], dropna=False)
        .agg(取得親コメント数=("text", "count"), いいね合計=("like_count", "sum"))
        .reset_index()
        .sort_values(["取得親コメント数", "いいね合計"], ascending=[False, False])
    )
    return grouped.rename(
        columns={
            "source_title": "動画タイトル",
            "channel_title": "チャンネル名",
            "video_url": "動画URL",
        }
    )


def _attach_video_meta(target_df: pd.DataFrame, source_df: pd.DataFrame) -> pd.DataFrame:
    out = target_df.copy()
    meta_cols = [c for c in ("platform", "source_title", "channel_title", "video_url") if c in source_df.columns]
    missing = [c for c in meta_cols if c not in out.columns]
    if missing and "comment_id" in out.columns and "comment_id" in source_df.columns:
        ref = source_df[["comment_id"] + missing].drop_duplicates(subset=["comment_id"])
        out = out.merge(ref, on="comment_id", how="left")
    return out


def _format_video_citation_md(row: pd.Series | dict) -> str:
    title = str(row.get("source_title", "") or "").strip()
    channel = str(row.get("channel_title", "") or "").strip()
    url = str(row.get("video_url", "") or "").strip()
    if not title and not url:
        return ""
    label = title if title else url
    if len(label) > 36:
        label = label[:36] + "…"
    linked = f"[{label}]({url})" if url.startswith("http") else label
    return f"{linked}（{channel}）" if channel else linked


def _find_prev_next_comments(
    target_row: pd.Series,
    full_df: pd.DataFrame,
    yt_api_key: str,
    show_yt_meta: bool,
) -> tuple[dict | None, dict | None]:
    target_cid = str(target_row.get("comment_id", ""))
    target_url = str(target_row.get("video_url", "") or "").strip()
    target_title = str(target_row.get("source_title", "") or "").strip()
    target_ch = str(target_row.get("channel_title", "") or "").strip()

    if target_url and "video_url" in full_df.columns:
        pool = full_df[full_df["video_url"].fillna("").astype(str) == target_url].copy()
    elif target_title and "source_title" in full_df.columns:
        pool = full_df[full_df["source_title"].fillna("").astype(str) == target_title].copy()
    else:
        pool = full_df.copy()

    if show_yt_meta and yt_api_key and target_url:
        vid = _extract_yt_video_id(target_url)
        if vid:
            recent_df = _fetch_video_recent_comments_cached(
                vid, yt_api_key, source_title=target_title, channel_title=target_ch, video_url=target_url
            )
            if not recent_df.empty:
                keep_cols = [
                    c for c in ("comment_id", "text", "like_count", "published_at", "source_title", "channel_title", "video_url", "top_replies")
                    if c in pool.columns
                ]
                pool = pd.concat([pool[keep_cols].copy(), recent_df], ignore_index=True)
                pool = pool.drop_duplicates(subset=["comment_id"], keep="first").reset_index(drop=True)

    dt_series, _ = extract_datetime_series(pool)
    if dt_series is not None and dt_series.notna().sum() >= 2:
        pool["_dt_sort"] = dt_series
        pool = pool.sort_values("_dt_sort", ascending=True, na_position="last").reset_index(drop=True)
    else:
        pool = pool.reset_index(drop=True)

    matches = pool.index[pool["comment_id"].astype(str) == target_cid].tolist()
    if not matches:
        return None, None

    pos = matches[0]
    prev_item = pool.iloc[pos - 1].to_dict() if pos > 0 else None
    next_item = pool.iloc[pos + 1].to_dict() if pos < len(pool) - 1 else None

    if next_item is None:
        reps = parse_top_replies(target_row.get("top_replies"), max_n=1)
        if reps:
            next_item = {
                "text": str(reps[0].get("text", "")),
                "like_count": int(reps[0].get("like_count", 0) or 0),
                "source_title": target_title,
                "channel_title": target_ch,
                "video_url": target_url,
                "_is_reply": True,
            }

    return prev_item, next_item


def _solve_per_cluster_portfolio(
    work_df: pd.DataFrame,
    per_cluster_n: int,
    max_chars_per_comment: int,
    div_level: int,
    use_pulp: bool,
    learning_boost: pd.Series | None = None,
) -> dict:
    if len(work_df) == 0:
        return {"selected": work_df.copy(), "total_tokens": 0, "clusters_covered": 0, "objective": 0.0, "elapsed_ms": 0.0}

    ordered_cids = sort_cluster_ids_special_last(work_df["cluster"].unique().tolist())
    div_bonus = float(div_level) * 2.0

    chosen_parts = []
    total_obj = 0.0
    total_ms = 0.0
    total_tokens = 0
    covered = 0

    for cid in ordered_cids:
        mask = work_df["cluster"] == cid
        sub = work_df[mask].copy()
        sub_boost = learning_boost[mask] if (learning_boost is not None and len(learning_boost) == len(work_df)) else None

        len_mask = sub["text"].astype(str).str.len() <= int(max_chars_per_comment)
        if len_mask.any():
            cand = sub[len_mask].copy()
            cand_boost = sub_boost[len_mask] if sub_boost is not None else None
        else:
            short_idx = sub["text"].astype(str).str.len().nsmallest(max(1, int(per_cluster_n))).index
            cand = sub.loc[short_idx].copy()
            cand_boost = sub_boost.loc[short_idx] if sub_boost is not None else None

        k_req = min(int(per_cluster_n), len(cand))
        per_budget = max(int(max_chars_per_comment) * k_req + 50, 120)

        if use_pulp:
            res = solve_portfolio_pulp(
                cand, max_items=k_req, max_tokens=per_budget,
                diversity_bonus=div_bonus, min_one_per_cluster=True, learning_boost=cand_boost,
            )
        else:
            res = solve_portfolio_ga(
                cand, max_items=k_req, max_tokens=per_budget,
                diversity_bonus=div_bonus, learning_boost=cand_boost,
            )
        sel = res["selected"]
        if len(sel) > 0:
            chosen_parts.append(sel)
            covered += 1
        total_obj += float(res.get("objective", 0.0))
        total_ms += float(res.get("elapsed_ms", 0.0))
        total_tokens += int(res.get("total_tokens", 0))

    combined = pd.concat(chosen_parts, ignore_index=True) if chosen_parts else work_df.head(0).copy()
    return {
        "selected": combined,
        "total_tokens": total_tokens,
        "clusters_covered": covered,
        "objective": round(total_obj, 2),
        "elapsed_ms": round(total_ms, 2),
    }


def _get_ai_only_model_choices() -> list[str]:
    ai_only = [
        c for c in MODEL_CHOICES
        if not any(kw in str(c) for kw in ("自動", "フォールバック", "ローカル", "決定論", "RAG"))
    ]
    return ai_only if ai_only else list(MODEL_CHOICES)


def _get_rule_based_model_key() -> str:
    for c in MODEL_CHOICES:
        if any(kw in str(c) for kw in ("ローカル", "決定論", "RAG")):
            return str(c)
    return MODEL_CHOICES[-1] if MODEL_CHOICES else "local_rag"


def _did_model_match_strict(requested_choice: str, actual_mode: str) -> bool:
    req = str(requested_choice).lower()
    act = str(actual_mode).lower()
    if any(k in act for k in ("local", "deterministic", "rule", "fallback")):
        return False
    if "gemini" in req:
        return "gemini" in act
    if "groq" in req:
        return "groq" in act
    if "hf" in req or "hugging" in req:
        return ("hf" in act) or ("hugging" in act)
    if "qlora" in req or "lora" in req:
        return ("qlora" in act) or ("lora" in act)
    return True


def _format_lang_preset_choice(choice: str) -> str:
    s = str(choice)
    if "英" in s or "EN" in s.upper():
        return "英語"
    if "韓" in s or "KR" in s.upper():
        return "韓国語"
    if "繁" in s or "中" in s or "TW" in s.upper() or "ZH" in s.upper():
        return "繁体語"
    return _strip_parens(s)


def _sort_df_cluster_order(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0 or "cluster" not in df.columns:
        return df.copy()
    out = df.copy()
    out["_c_order"] = out["cluster"].apply(lambda c: 9999 if int(c) == -1 else int(c))
    out = out.sort_values(["_c_order", "like_count"], ascending=[True, False]).drop(columns=["_c_order"])
    return out.reset_index(drop=True)


def _wrap_full_text_html(text: str, width: int = 34) -> str:
    s = html.escape(str(text).replace("\n", " ").strip())
    if not s:
        return ""
    return "<br>".join(s[i : i + width] for i in range(0, len(s), width))


def _format_top3_hover_html(sub_df: pd.DataFrame) -> str:
    if len(sub_df) == 0:
        return "（該当コメントなし）"
    top3 = sub_df.sort_values("like_count", ascending=False).head(3)
    blocks = []
    for idx, (_, r) in enumerate(top3.iterrows(), start=1):
        wrapped = _wrap_full_text_html(str(r.get("text", "")), width=34)
        blocks.append(f"<b>{idx}位 (いいね{int(r.get('like_count', 0))})</b><br>{wrapped}")
    return "<br>".join(blocks)


def _inject_tooltip_css() -> None:
    st.markdown(
        "<style>"
        ".c109-tip-row{margin:4px 0 2px 0;line-height:1.2;}"
        ".c109-tip-badge{position:relative;display:inline-block;font-size:11.5px;color:#0369a1;background:#e0f2fe;padding:2px 8px;border-radius:10px;cursor:help;font-weight:600;}"
        ".c109-tip-pop{display:none;position:absolute;left:0;top:115%;z-index:9999;width:300px;max-width:85vw;padding:8px 10px;background:#0f172a;color:#f8fafc;border-radius:8px;font-size:12px;font-weight:400;line-height:1.45;box-shadow:0 8px 20px rgba(15,23,42,.35);white-space:normal;}"
        "section[data-testid='stSidebar'] .c109-tip-pop{width:220px;}"
        ".c109-tip-badge:hover .c109-tip-pop{display:block;}"
        "</style>",
        unsafe_allow_html=True,
    )


def load_user_portfolio_pref(default_items: int = 2, path: Path = USER_PREFS_PATH) -> dict:
    defaults = {
        "max_items": max(1, min(5, int(default_items))),
        "max_tokens": 120,
        "div_bonus": 3,
        "min_one": True,
        "solver": "PuLP",
        "saved_count": 0,
    }
    try:
        if path.exists():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                defaults.update(loaded)
    except Exception:
        pass
    return defaults


def save_user_portfolio_pref(pref: dict, path: Path = USER_PREFS_PATH) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(pref, ensure_ascii=False, indent=2), encoding="utf-8")
        return True
    except Exception:
        return False


def _has_google_oauth_config() -> bool:
    try:
        auth_cfg = st.secrets.get("auth", {})
        if isinstance(auth_cfg, dict) or hasattr(auth_cfg, "get"):
            google_cfg = auth_cfg.get("google", {})
            return bool(google_cfg.get("client_id")) and bool(google_cfg.get("client_secret"))
    except Exception:
        return False
    return False


def check_access_gate() -> bool:
    if _has_google_oauth_config() and hasattr(st, "login") and hasattr(st, "user"):
        is_logged_in = getattr(st.user, "is_logged_in", False)
        if not is_logged_in:
            st.title("C109 YouTube / X Analytics - Google 認証")
            st.info("権限管理されたダッシュボードです。Google アカウントでログインしてください。")
            if st.button("Google アカウントでログイン", type="primary"):
                st.login("google")
            return False
        user_email = getattr(st.user, "email", "authenticated-user")
        st.sidebar.caption(f"ログイン中: `{user_email}`")
        if st.sidebar.button("ログアウト"):
            st.logout()
        return True

    expected = None
    try:
        expected = st.secrets.get("APP_PASSWORD")
    except Exception:
        expected = os.getenv("APP_PASSWORD")

    if not expected or st.session_state.get("authenticated"):
        return True

    st.title("C109 YouTube / X Analytics - アクセス認証")
    pw = st.text_input("アクセスパスワードを入力してください", type="password")
    if st.button("ログイン", type="primary"):
        if pw == expected:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("パスワードが一致しません。")
    return False


def _normalize_cluster_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "comment_id" not in out.columns:
        out["comment_id"] = [f"C_{i:04d}" for i in range(len(out))]
    if "cluster" not in out.columns:
        out["cluster"] = 0
    if "like_count" not in out.columns:
        out["like_count"] = 0
    if "reply_count" not in out.columns:
        out["reply_count"] = 0
    if "top_replies" not in out.columns:
        out["top_replies"] = "[]"
    if "text" not in out.columns:
        for col in ["comment_text", "text_display", "body"]:
            if col in out.columns:
                out["text"] = out[col].astype(str)
                break
        else:
            out["text"] = out.iloc[:, 0].astype(str)
    if "cluster_label" not in out.columns:
        out["cluster_label"] = out["cluster"].apply(
            lambda c: "特殊クラスター（類似度閾値未満）" if int(c) == -1 else f"クラスター{int(c) + 1}"
        )
    return enrich_sentiment_columns(out)


def build_sample_dataset_with_replies() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    base_day = datetime.date(2026, 11, 25)
    sample_videos = [
        ("公式PV：三冠ストーリー特別映像", "ぱかチューブっ！", "https://www.youtube.com/watch?v=DEMO_VID_01"),
        ("新育成シナリオ＆ガチャ最新情報まとめ", "ぱかチューブっ！", "https://www.youtube.com/watch?v=DEMO_VID_02"),
        ("7thイベント ライブダイジェスト映像", "ぱかチューブっ！", "https://www.youtube.com/watch?v=DEMO_VID_03"),
    ]
    records = [
        {
            "comment_id": "DEMO_001",
            "platform": "youtube",
            "source_title": sample_videos[0][0],
            "channel_title": sample_videos[0][1],
            "video_url": sample_videos[0][2],
            "published_at": f"{base_day + datetime.timedelta(days=0)}T12:15:00+09:00",
            "text": "デアリングタクトの三冠演出、終盤のBGM切り替わりで完全に鳥肌が立った！",
            "like_count": 1240,
            "reply_count": 4,
            "top_replies": json.dumps(
                [
                    {"text": "わかる！あそこの静寂から一気に光が広がるカメラワーク神すぎる", "like_count": 185},
                    {"text": "初見でマジで泣いた、リピートが止まらない", "like_count": 92},
                    {"text": "2:14 あたりの表情変化に気づいた人いる？細かすぎる", "like_count": 47},
                ],
                ensure_ascii=False,
            ),
        },
        {
            "comment_id": "DEMO_002",
            "platform": "youtube",
            "source_title": sample_videos[1][0],
            "channel_title": sample_videos[1][1],
            "video_url": sample_videos[1][2],
            "published_at": f"{base_day + datetime.timedelta(days=2)}T19:40:00+09:00",
            "text": "ストーリーと演出は過去最高に感動したけど、ガチャの課金圧がきつくて天井前提なのは正直つらい",
            "like_count": 860,
            "reply_count": 3,
            "top_replies": json.dumps(
                [
                    {"text": "シナリオの完成度が神なだけに、育成コストと石配布の渋さが惜しいよね", "like_count": 210},
                    {"text": "無微課金でも遊べる導線がもう少しあれば完璧なのに", "like_count": 78},
                    {"text": "推しのときだけ貯めて回すしかない…", "like_count": 31},
                ],
                ensure_ascii=False,
            ),
        },
        {
            "comment_id": "DEMO_003",
            "platform": "youtube",
            "source_title": sample_videos[0][0],
            "channel_title": sample_videos[0][1],
            "video_url": sample_videos[0][2],
            "published_at": f"{base_day + datetime.timedelta(days=4)}T21:10:00+09:00",
            "text": "ヴィルシーナの勝負服デザイン、和洋折衷の色使いが雅で美しすぎる。細部の小物までこだわりを感じる",
            "like_count": 720,
            "reply_count": 3,
            "top_replies": json.dumps(
                [
                    {"text": "光沢感とレースの質感が3Dモデルでも完璧に再現されてるの凄い", "like_count": 134},
                    {"text": "ホーム画面でずっと眺めていられる気品がある", "like_count": 66},
                    {"text": "グッズ化したら絶対買うレベル", "like_count": 29},
                ],
                ensure_ascii=False,
            ),
        },
        {
            "comment_id": "DEMO_004",
            "platform": "youtube",
            "source_title": sample_videos[2][0],
            "channel_title": sample_videos[2][1],
            "video_url": sample_videos[2][2],
            "published_at": f"{base_day + datetime.timedelta(days=6)}T18:05:00+09:00",
            "text": "7thイベントのライブ照明とカメラワーク、会場の一体感が映像越しでも伝わってきて最高だった！",
            "like_count": 640,
            "reply_count": 2,
            "top_replies": json.dumps(
                [
                    {"text": "現地いたけどペンライトの波が本当に圧巻だったよ", "like_count": 95},
                    {"text": "円盤出たら絶対買う、音響も良すぎた", "like_count": 41},
                ],
                ensure_ascii=False,
            ),
        },
        {
            "comment_id": "DEMO_005",
            "platform": "youtube",
            "source_title": sample_videos[2][0],
            "channel_title": sample_videos[2][1],
            "video_url": sample_videos[2][2],
            "published_at": f"{base_day + datetime.timedelta(days=8)}T23:20:00+09:00",
            "text": "The choreography and lighting sync honestly gave me chills, next level stage production!",
            "like_count": 510,
            "reply_count": 2,
            "top_replies": json.dumps(
                [
                    {"text": "海外勢にもこの演出の凄さが伝わってるの嬉しい！", "like_count": 88},
                    {"text": "Agreed! Easily the best live performance this year.", "like_count": 54},
                ],
                ensure_ascii=False,
            ),
        },
    ]
    extra_texts = [
        "1:45 ここのカメラワーク神",
        "今回のライブ照明めっちゃ良かった",
        "デアリングタクトの三冠ストーリー何回見ても泣く",
        "勝負服の和風モチーフが雅すぎる",
        "ガチャ爆死したけどシナリオだけは本当に良い",
        "課金圧がちょっときつい、改善してほしい",
        "声優さんの演技力が凄すぎて鳥肌",
        "ライブのアンコール構成が予想外で熱かった",
        "ヴィルシーナ実装ありがとう！",
        "今回のイベントは神回、次回も期待してる",
    ]
    for idx, txt in enumerate(extra_texts, start=6):
        day_offset = int((idx - 5) % 10)
        vid_meta = sample_videos[idx % len(sample_videos)]
        records.append(
            {
                "comment_id": f"DEMO_{idx:03d}",
                "platform": "youtube",
                "source_title": vid_meta[0],
                "channel_title": vid_meta[1],
                "video_url": vid_meta[2],
                "published_at": f"{base_day + datetime.timedelta(days=day_offset)}T20:00:00+09:00",
                "text": txt,
                "like_count": int(rng.integers(20, 420)),
                "reply_count": int(rng.integers(0, 2)),
                "top_replies": "[]",
            }
        )
    return _normalize_cluster_df(pd.DataFrame(records))


@st.cache_data(ttl=300)
def load_cluster_dataset() -> tuple[pd.DataFrame, str, bool]:
    candidates = [
        APP_DIR / "data" / "clustered_comments.csv",
        OUTPUTS_DIR / "nlp" / "clustered_comments.csv",
        OUTPUTS_DIR / "clustered_comments.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            if {"umap_x", "umap_y"}.issubset(df.columns):
                return _normalize_cluster_df(df), f"実データ読込 (Slow Path 蓄積): {path.relative_to(ROOT_DIR)}", True

    return build_sample_dataset_with_replies(), "デモデータ (CSV未配置時の自動フォールバック)", False


def filter_comments_three_slots(
    df: pd.DataFrame,
    min_likes: int,
    min_replies: int,
    keywords: list[str],
    mode: str,
) -> pd.DataFrame:
    filtered = df[(df["like_count"] >= min_likes) & (df["reply_count"] >= min_replies)].copy()
    terms = [k.strip() for k in keywords if k and k.strip()]
    if terms and len(filtered) > 0:
        text_series = filtered["text"].astype(str).str.lower()
        if mode == "AND":
            mask = np.ones(len(filtered), dtype=bool)
            for term in terms:
                mask &= text_series.str.contains(term.lower(), regex=False)
        else:
            mask = np.zeros(len(filtered), dtype=bool)
            for term in terms:
                mask |= text_series.str.contains(term.lower(), regex=False)
        filtered = filtered[mask]
    return filtered


def _wrap_hover_text(text: str, width: int = 32, max_len: int = 120) -> str:
    s = str(text).replace("\n", " ").strip()
    if len(s) > max_len:
        s = s[:max_len] + "…"
    return "<br>".join(s[i : i + width] for i in range(0, len(s), width)) if s else ""


def _build_island_color_map_with_counts(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    out = df.copy()
    color_map: dict[str, str] = {}
    legend_order: list[str] = []
    if len(out) == 0:
        out["island_legend"] = []
        return out, color_map, legend_order

    legend_map: dict[int, str] = {}
    color_idx = 0
    for cid in sort_cluster_ids_special_last(out["cluster"].unique().tolist()):
        grp = out[out["cluster"] == cid]
        base_lbl = str(grp["cluster_label"].iloc[0])
        leg = f"{base_lbl} ({len(grp)}件)"
        legend_map[cid] = leg
        legend_order.append(leg)
        if cid == -1:
            color_map[leg] = "#B0B7C3"
        else:
            color_map[leg] = ISLAND_PALETTE[color_idx % len(ISLAND_PALETTE)]
            color_idx += 1

    out["island_legend"] = out["cluster"].map(legend_map)
    return out, color_map, legend_order


def select_stage_representative_top3(sub_df: pd.DataFrame, keywords: list[str], top_n: int = 3) -> pd.DataFrame:
    if len(sub_df) == 0:
        return sub_df.copy()
    work = sub_df.copy()
    if keywords:
        low_texts = work["text"].astype(str).str.lower()
        work["_kw_hits"] = [sum(1 for kw in keywords if kw.lower() in t) for t in low_texts]
        matched = work[work["_kw_hits"] > 0]
        if len(matched) > 0:
            return matched.sort_values(["_kw_hits", "like_count"], ascending=[False, False]).head(top_n)
    return work.sort_values("like_count", ascending=False).head(top_n)


def build_hover_popup_ranking_html(ranked: pd.DataFrame, summary_map: dict[str, str]) -> str:
    rows_html = []
    for _, row in ranked.iterrows():
        cluster_lbl = html.escape(str(row.get("cluster_label", "")))
        text_esc = html.escape(str(row.get("text", "")))
        top_reps = parse_top_replies(row.get("top_replies"), max_n=3)
        rep_items = "".join(
            f"<div>{i}位 (いいね{int(r.get('like_count', 0))}) {html.escape(str(r.get('text', '')))}</div>"
            for i, r in enumerate(top_reps, start=1)
        )
        popup = f"<div class='c109-popup'>返信上位 {len(top_reps)} 件{rep_items}</div>"
        rows_html.append(f"<tr><td>{cluster_lbl}</td><td>{text_esc}{popup}</td><td>{html.escape(str(summary_map.get(str(row.get('cluster_label', '')), '-')))}</td></tr>")
    return f"<table>{''.join(rows_html)}</table>"


def _build_cluster_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ordered_cids = sort_cluster_ids_special_last(df["cluster"].unique().tolist())
    for cid in ordered_cids:
        grp = df[df["cluster"] == cid]
        n = len(grp)
        denom = max(1, n)
        p_n = int((grp["polarity"] == "positive").sum())
        ng_n = int((grp["polarity"] == "negative").sum())
        b_n = int((grp["polarity"] == "both").sum())
        nu_n = int((grp["polarity"] == "neutral").sum())
        rows.append(
            {
                "クラスターラベル": str(grp["cluster_label"].iloc[0]),
                "表示コメント数": f"{n:,} 件",
                "ポジティブコメントのみ": f"{p_n / denom * 100:.1f}% ({p_n}件)",
                "ネガティブコメントのみ": f"{ng_n / denom * 100:.1f}% ({ng_n}件)",
                "両方（混在）": f"{b_n / denom * 100:.1f}% ({b_n}件)",
                "いずれでもない": f"{nu_n / denom * 100:.1f}% ({nu_n}件)",
            }
        )
    tot = max(1, len(df))
    tp = int((df["polarity"] == "positive").sum())
    tn = int((df["polarity"] == "negative").sum())
    tb = int((df["polarity"] == "both").sum())
    tu = int((df["polarity"] == "neutral").sum())
    rows.append(
        {
            "クラスターラベル": "全体合計",
            "表示コメント数": f"{len(df):,} 件",
            "ポジティブコメントのみ": f"{tp / tot * 100:.1f}% ({tp}件)",
            "ネガティブコメントのみ": f"{tn / tot * 100:.1f}% ({tn}件)",
            "両方（混在）": f"{tb / tot * 100:.1f}% ({tb}件)",
            "いずれでもない": f"{tu / tot * 100:.1f}% ({tu}件)",
        }
    )
    return pd.DataFrame(rows)


def _get_learning_controls() -> tuple[dict[int, dict[str, float]], bool, list[int]]:
    if "island_feedback" not in st.session_state:
        st.session_state["island_feedback"] = {}
    if "apply_learning_effect" not in st.session_state:
        st.session_state["apply_learning_effect"] = True
    fb: dict[int, dict[str, float]] = st.session_state["island_feedback"]
    if "active_learning_cids" not in st.session_state:
        st.session_state["active_learning_cids"] = list(fb.keys())
    valid_active = [int(c) for c in st.session_state["active_learning_cids"] if int(c) in fb]
    return fb, bool(st.session_state["apply_learning_effect"]), valid_active


def _set_main_panel(name: str | None) -> None:
    st.session_state["active_main_panel"] = name


def _set_sidebar_panel(name: str | None) -> None:
    st.session_state["active_sidebar_panel"] = name


def _clear_island_keywords_and_seeds() -> None:
    for k in list(st.session_state.keys()):
        if k.startswith("ikw_") or k.startswith("seed_slot_editor_"):
            st.session_state.pop(k, None)
    st.session_state["seed_by_slot"] = {}
    st.session_state["seed_comment_ids"] = []


def _clear_raw_all_keywords() -> None:
    for k in ("raw_all_kw_1", "raw_all_kw_2", "raw_all_kw_3"):
        st.session_state[k] = ""


def _sync_intl_preset() -> None:
    preset = st.session_state.get("sb_intl_preset")
    if preset in MULTILINGUAL_PRESETS:
        st.session_state["sb_intl_text"] = MULTILINGUAL_PRESETS[preset]
    st.session_state["active_sidebar_panel"] = "intl"


def _clear_persona_chat() -> None:
    st.session_state["persona_chat"] = []
    st.session_state["active_sidebar_panel"] = "persona"


def _reset_learning_history() -> None:
    st.session_state["island_feedback"] = {}
    st.session_state["active_learning_cids"] = []
    st.session_state["active_main_panel"] = "pulp"


def _enable_learning_panel() -> None:
    st.session_state["apply_learning_effect"] = True
    st.session_state["active_main_panel"] = "pulp"


def _render_sidebar_auth_and_dev_settings() -> tuple[str, str, str]:
    """APIキー・トークン入力と開発者設定をサイドバー上部（データ取得内）に配置する"""
    default_url = os.getenv("CLOUD_RUN_URL", "https://youtube-fast-path-service-643940969500.us-central1.run.app")
    default_yt_key = os.getenv("YOUTUBE_API_KEY", "")
    if not default_yt_key:
        try:
            default_yt_key = str(st.secrets.get("YOUTUBE_API_KEY", ""))
        except Exception:
            pass

    with st.sidebar.expander("APIキー・認証トークン入力 (任意)", expanded=False):
        id_token = st.text_input("Bearer トークン (任意)", type="password", key="dev_bearer_token")
        st.caption("X利用時はコチラ（Cloud Run 連携時の認証トークン）")
        yt_api_key = st.text_input("YouTube Data API v3 キー (任意)", value=default_yt_key, type="password", key="dev_yt_key")
        st.caption("YouTube利用時はコチラ")

    render_hover_tip(
        "開発者設定",
        "通常の閲覧では変更不要です。裏側サーバー(Cloud Run)の接続先変更や稼働ステータス確認に使います。",
        target=st.sidebar,
    )
    with st.sidebar.expander("開発者・高度な接続設定 (API鍵・URL)", expanded=False):
        service_url = st.text_input("Cloud Run URL", value=default_url, key="dev_cloud_run_url")
        st.caption("裏側で高速データ取得・AI学習保存を行う Google Cloud サーバーの接続先です（通常は変更不要）。")

        st.markdown("**ステータス ＆ MLOps 確認**")
        backend_lbl = st.session_state.get("last_embedding_backend", "ローカル意味圧縮 (ハイブリッドTF-IDF + SVD)")
        st.caption(
            f"・**Cloud Run**: `{'設定済み' if service_url.strip() else '未設定'}`（裏側サーバー接続先）\n"
            f"・**YouTube鍵**: `{'設定済み' if yt_api_key.strip() else '未設定'}`（API直接取得用の鍵）\n"
            f"・**文脈ベクトル**: `{backend_lbl}`（コメントの意味の近さを計算する方式）"
        )

        if st.button("MLOps ルーター状態を取得", width="stretch", key="btn_mlops_status"):
            headers = {"Authorization": f"Bearer {id_token}"} if id_token.strip() else {}
            try:
                resp = requests.get(f"{service_url.rstrip('/')}/mlops/status", headers=headers, timeout=15)
                if resp.status_code == 200:
                    data = resp.json().get("router", {})
                    st.success(f"Backend: {data.get('backend')} / Pulls: {data.get('total_pulls')}")
                    st.json(data.get("ucb_scores", {}))
                else:
                    st.warning(f"HTTP {resp.status_code}: IAM認証トークン入力で本番連動します。")
            except Exception as e:
                st.error(f"接続エラー: {e}")
        st.caption("※ MLOps ルーター状態：Firestoreに蓄積された各AIモデルの評価回数と優先度スコアを確認します。")

    st.session_state["cloud_run_url"] = service_url
    st.session_state["cloud_run_token"] = id_token
    return service_url, id_token, yt_api_key


def render_fast_path_sidebar() -> None:
    st.sidebar.markdown("**1. データ取得**")
    selected_mode = st.sidebar.selectbox(
        "分析対象ソース（4種切替）",
        SOURCE_MODES,
        format_func=_strip_parens,
        key="source_mode_select",
        help="YouTubeのチャンネル・検索結果、またはX抽出ファイルから分析対象を選べます。",
    )
    st.sidebar.caption(SOURCE_GUIDE_TEXT[selected_mode])

    if selected_mode.startswith("YouTube"):
        is_channel = "チャンネル" in selected_mode
        input_label = "対象URLをここに入力" if is_channel else "検索キーワードをここに入力"
        placeholder = "https://www.youtube.com/@..." if is_channel else "例: ウマ娘 ライブ 演出"
        target_input = st.sidebar.text_input(input_label, placeholder=placeholder, key="yt_target_input")
        has_target = bool(target_input.strip())

        with st.sidebar.expander("取得規模の調整", expanded=False):
            yt_max_videos = st.radio(
                "対象動画本数",
                [5, 30],
                index=0,
                horizontal=True,
                key="yt_max_videos_choice",
            )
            yt_max_comments = st.radio(
                "1動画あたり親コメント総数",
                [10, 50],
                index=1,
                horizontal=True,
                key="yt_max_comments_choice",
            )
            est_max = int(yt_max_videos) * int(yt_max_comments)
            est_units = 100 + int(yt_max_videos)
            st.caption(
                f"最大 {est_max:,} 件（評価順） / 約 {est_units} ユニット（1日上限の約 {est_units / 100:.1f}%）"
            )

        service_url, id_token, yt_api_key = _render_sidebar_auth_and_dev_settings()
        has_yt_key = bool(yt_api_key.strip())

        col_a, col_b = st.sidebar.columns(2)
        with col_a:
            run_cloud = st.button("Cloud Run 実行", type="primary", width="stretch", disabled=not has_target)
        with col_b:
            run_direct = st.button("API 直接取得", width="stretch", disabled=not (has_target and has_yt_key))
        if not has_target:
            st.sidebar.caption("入力すると実行ボタンが有効になります。")
        elif not has_yt_key:
            st.sidebar.caption("※ API直接取得を使うには上の「APIキー・認証トークン入力」でYouTube APIキーを入力してください。")

        if run_cloud:
            with st.spinner("Cloud Run Fast Path を実行中..."):
                res_json, msg = call_cloud_run_fast_path(service_url, id_token, selected_mode, target_input)
            if res_json is not None:
                st.session_state["fast_path_result"] = res_json
                st.sidebar.success(msg)
            else:
                st.sidebar.warning(msg)

        if run_direct:
            with st.spinner(f"YouTube Data API v3 から親コメント＆返信を取得中（最大 {yt_max_videos} 動画 × {yt_max_comments} 件）..."):
                df_new, msg = fetch_youtube_comments_with_replies(
                    selected_mode,
                    target_input,
                    yt_api_key,
                    max_videos=int(yt_max_videos),
                    max_comments_per_video=int(yt_max_comments),
                )
            if not df_new.empty:
                st.session_state["active_override_df"] = _normalize_cluster_df(df_new)
                st.session_state["active_override_note"] = f"{_strip_parens(selected_mode)}｜{msg}"
                st.session_state["active_exclude_terms"] = _parse_exclude_terms(target_input)
                _reset_filters_on_new_data()
                st.sidebar.success(msg)
                st.rerun()
            else:
                st.sidebar.warning(msg)
    else:
        is_x_account = "アカウント" in selected_mode
        x_label = "アカウント名をここに入力" if is_x_account else "対象キーワードをここに入力"
        x_placeholder = "例: @uma_musu" if is_x_account else "例: #ウマ娘"
        x_query = st.sidebar.text_input(x_label, placeholder=x_placeholder, key="x_target_label")
        uploaded = st.sidebar.file_uploader("X 拡張機能抽出ファイル (.json / .jsonl / .csv)", type=["json", "jsonl", "csv"], key="x_dom_uploader")
        _render_sidebar_auth_and_dev_settings()

        if uploaded is not None:
            upload_sig = f"{uploaded.name}:{uploaded.size}:{x_query}"
            if st.session_state.get("_last_x_upload_sig") != upload_sig:
                df_x, msg = parse_x_dom_upload(uploaded.getvalue(), uploaded.name, f"{_strip_parens(selected_mode)} {x_query}".strip())
                if not df_x.empty:
                    st.session_state["active_override_df"] = _normalize_cluster_df(df_x)
                    st.session_state["active_override_note"] = f"{_strip_parens(selected_mode)}｜{msg}"
                    st.session_state["active_exclude_terms"] = _parse_exclude_terms(x_query)
                    st.session_state["_last_x_upload_sig"] = upload_sig
                    _reset_filters_on_new_data()
                    st.sidebar.success(msg)
                    st.rerun()
                else:
                    st.sidebar.error(msg)

    if st.sidebar.button("サンプル体験", width="stretch", key="btn_load_reply_sample"):
        st.session_state["active_override_df"] = build_sample_dataset_with_replies()
        st.session_state["active_override_note"] = "体験用サンプル（YouTube引用・返信上位3件・投稿日時付き・15件）"
        st.session_state["active_exclude_terms"] = []
        st.session_state.pop("_last_x_upload_sig", None)
        _reset_filters_on_new_data()
        st.rerun()

    if "active_override_df" in st.session_state:
        if st.sidebar.button("初期の蓄積実データへ戻す", width="stretch"):
            del st.session_state["active_override_df"]
            del st.session_state["active_override_note"]
            st.session_state["active_exclude_terms"] = []
            st.session_state.pop("_last_x_upload_sig", None)
            _reset_filters_on_new_data()
            st.rerun()


def render_sidebar_ai_assistants(df: pd.DataFrame) -> None:
    if "persona_chat" not in st.session_state:
        st.session_state["persona_chat"] = []

    st.sidebar.divider()
    st.sidebar.markdown("**2. 補助機能・設定**")
    render_hover_tip(
        "クラスター別インタビュー",
        "選んだクラスターのコメントだけを根拠に、その層のコメント投稿者代表AIへ無料で質問できます。",
        target=st.sidebar,
    )
    with st.sidebar.expander(
        "クラスター別インタビュー",
        expanded=(st.session_state.get("active_sidebar_panel") == "persona"),
    ):
        st.caption("各クラスターに属するコメント投稿者に質問できます（順番：①対象クラスター → ②使用モデル → ③インタビュー）")
        if len(df) == 0:
            st.caption("対象データがありません。")
        else:
            ordered_cids = sort_cluster_ids_special_last(df["cluster"].unique().tolist())
            cluster_opts = {
                (df[df["cluster"] == c]["cluster_label"].iloc[0] if "cluster_label" in df.columns else f"クラスター{int(c) + 1}"): int(c)
                for c in ordered_cids
            }

            # ① 対象クラスター
            st.markdown("**① 対象クラスター**")
            chosen_label = st.selectbox(
                "対象クラスター(コメント頻出語TOP3を表示)",
                list(cluster_opts.keys()),
                key="persona_island_select",
                on_change=_set_sidebar_panel,
                args=("persona",),
            )
            chosen_cid = cluster_opts[chosen_label]

            # ② 使用モデル
            st.markdown("**② 使用モデル**")
            ai_choices = _get_ai_only_model_choices()
            use_rule_based = st.checkbox(
                "実コメント準拠のルールベース回答（AIを使わず実コメントから抽出）",
                value=False,
                key="persona_use_rule_based",
                on_change=_set_sidebar_panel,
                args=("persona",),
            )
            selected_ai_model = st.selectbox(
                "使用AIモデル",
                ai_choices,
                format_func=_format_ai_model_with_beginner_note,
                key="persona_model_select",
                disabled=use_rule_based,
                on_change=_set_sidebar_panel,
                args=("persona",),
            )
            st.caption(
                "・**Gemini**：自然な日本語要約が得意な Google 製 AI\n"
                "・**Groq**：返答が速いクラウド AI\n"
                "・**HF**：無料で試せるオープンソース AI"
            )
            enable_fallback = st.checkbox(
                "自動フォールバックを有効にする",
                value=True,
                key="persona_enable_fallback",
                disabled=use_rule_based,
                on_change=_set_sidebar_panel,
                args=("persona",),
                help="上限到達時は Gemini → Groq → HF → ルールベース の順に自動切替します。",
            )

            # ③ インタビュー
            st.markdown("**③ インタビュー**")
            with st.form("persona_chat_form", clear_on_submit=False):
                q = st.text_input("質問を入力", value="一番心が動いたポイントと次回への期待は？")
                submitted = st.form_submit_button(
                    "質問する", type="primary", width="stretch",
                    on_click=_set_sidebar_panel, args=("persona",),
                )
            if submitted and q.strip():
                with st.spinner("回答を作成中..."):
                    if use_rule_based:
                        res = answer_as_persona(df, chosen_cid, q, model_choice=_get_rule_based_model_key())
                        st.session_state["persona_chat"].append({"role": "user", "content": f"【{chosen_label}】{q}"})
                        st.session_state["persona_chat"].append(
                            {"role": "assistant", "content": f"{res['answer']}\n\n*方式: `実コメント準拠のルールベース回答` / 根拠: {', '.join(res['citations'])}*"}
                        )
                        st.rerun()
                    else:
                        res = answer_as_persona(df, chosen_cid, q, model_choice=selected_ai_model)
                        if (not enable_fallback) and (not _did_model_match_strict(selected_ai_model, res.get("mode", ""))):
                            st.error(
                                f"解析エラー：選択したモデル（{_strip_parens(selected_ai_model)}）に接続できませんでした（APIキー未設定または上限到達）。"
                                "「自動フォールバック」または「ルールベース回答」をオンにして再実行してください。"
                            )
                        else:
                            st.session_state["persona_chat"].append({"role": "user", "content": f"【{chosen_label}】{q}"})
                            st.session_state["persona_chat"].append(
                                {"role": "assistant", "content": f"{res['answer']}\n\n*model: `{res['mode']}` / 根拠: {', '.join(res['citations'])}*"}
                            )
                            st.rerun()

            if st.session_state["persona_chat"]:
                st.button("会話履歴をクリア", key="btn_clear_persona", width="stretch", on_click=_clear_persona_chat)
                for msg in st.session_state["persona_chat"][-2:]:
                    if msg["role"] == "user":
                        st.markdown(f"**あなた:** {msg['content']}")
                    else:
                        st.info(msg["content"])

    preset_keys = list(MULTILINGUAL_PRESETS.keys())
    if "sb_intl_text" not in st.session_state:
        st.session_state["sb_intl_text"] = MULTILINGUAL_PRESETS[preset_keys[0]]

    render_hover_tip(
        "多言語スラング解説",
        "英語・韓国語・中国語など海外コメントのスラングや文化的な褒め言葉のニュアンスを日本語で解説します。",
        target=st.sidebar,
    )
    with st.sidebar.expander(
        "多言語スラング解説",
        expanded=(st.session_state.get("active_sidebar_panel") == "intl"),
    ):
        st.selectbox(
            "言語選択",
            preset_keys,
            format_func=_format_lang_preset_choice,
            key="sb_intl_preset",
            on_change=_sync_intl_preset,
        )
        custom_intl = st.text_area(
            "解析対象（英/韓/中など自由入力）", height=70, key="sb_intl_text",
            on_change=_set_sidebar_panel, args=("intl",),
        )
        if custom_intl.strip():
            analyzed = analyze_multilingual_comment(custom_intl)
            st.info(f"**判定言語:** {analyzed['lang_label']}\n\n{analyzed['cultural_note']}")


def render_pulp_and_recommend_section(df: pd.DataFrame, learning_boost: pd.Series | None = None) -> None:
    tab_sel, tab_rec = st.tabs(
        [
            "1. 代表コメント選定調整",
            "2. クラスター形成調整",
        ]
    )

    with tab_sel:
        work_df = df[df["cluster"] != -1].copy() if (len(df) > 0 and "cluster" in df.columns and (df["cluster"] != -1).any()) else df
        work_boost = learning_boost[df["cluster"] != -1] if (learning_boost is not None and len(learning_boost) == len(df) and len(work_df) != len(df)) else learning_boost

        if "portfolio_pref" not in st.session_state:
            st.session_state["portfolio_pref"] = load_user_portfolio_pref(default_items=2)
        pref = st.session_state["portfolio_pref"]

        pulp_label = "PuLP＝設定基準に基づく最適な代表コメントを選出"
        ga_label = "GA＝クラスター間で多様性を重視する探索"
        default_solver_label = pulp_label if pref.get("solver", "PuLP") == "PuLP" else ga_label

        cur_solver = st.session_state.get("opt_solver_choice", default_solver_label)
        if cur_solver not in (pulp_label, ga_label):
            cur_solver = default_solver_label
        use_pulp = (cur_solver == pulp_label)
        cur_per_cluster = min(5, max(1, int(st.session_state.get("opt_per_cluster_n", min(5, max(1, int(pref.get("max_items", 2))))))))
        raw_char_default = int(pref.get("max_tokens", 120))
        if raw_char_default > 200:
            raw_char_default = 120
        cur_max_chars = min(200, max(40, int(st.session_state.get("opt_max_chars", raw_char_default))))
        raw_div_default = int(round(float(pref.get("div_bonus", 3))))
        if raw_div_default > 5:
            raw_div_default = max(1, min(5, int(round(raw_div_default / 2.0))))
        cur_div_level = min(5, max(1, int(st.session_state.get("opt_div_level", raw_div_default))))

        pulp_res = _solve_per_cluster_portfolio(
            work_df, per_cluster_n=cur_per_cluster, max_chars_per_comment=cur_max_chars,
            div_level=cur_div_level, use_pulp=True, learning_boost=work_boost,
        )
        ga_res = _solve_per_cluster_portfolio(
            work_df, per_cluster_n=cur_per_cluster, max_chars_per_comment=cur_max_chars,
            div_level=cur_div_level, use_pulp=False, learning_boost=work_boost,
        )
        active_res = pulp_res if use_pulp else ga_res

        selected_sorted = _sort_df_cluster_order(_attach_video_meta(active_res["selected"], work_df))
        st.session_state["latest_pulp_selected"] = selected_sorted

        show_yt_meta = _has_youtube_source(selected_sorted)
        cols = ["cluster_label", "text", "like_count", "token_cost", "pos_neg_ratio"]
        if show_yt_meta:
            for mcol in ("source_title", "channel_title", "video_url"):
                if mcol in selected_sorted.columns:
                    cols.append(mcol)
        cols = [c for c in cols if c in selected_sorted.columns]

        sel_rename = {
            "cluster_label": "クラスターラベル",
            "text": "代表コメント本文",
            "like_count": "いいね数",
            "token_cost": "文字コスト",
            "pos_neg_ratio": "ポジネガ比率 (各0〜1)",
            "source_title": "元動画タイトル",
            "channel_title": "チャンネル名",
            "video_url": "動画URL",
        }
        sel_col_cfg = {
            "クラスターラベル": st.column_config.TextColumn(width="medium"),
            "代表コメント本文": st.column_config.TextColumn(width="large"),
            "いいね数": st.column_config.NumberColumn(width="small"),
            "文字コスト": st.column_config.NumberColumn(width="small"),
            "ポジネガ比率 (各0〜1)": st.column_config.TextColumn(width="small"),
            "元動画タイトル": st.column_config.TextColumn(width="medium"),
            "チャンネル名": st.column_config.TextColumn(width="small"),
            "動画URL": st.column_config.LinkColumn("動画URL", display_text="動画を開く", width="small"),
        }
        st.dataframe(
            selected_sorted[cols].rename(columns=sel_rename),
            width="stretch", hide_index=True,
            column_config=sel_col_cfg,
        )

        with st.container(border=True):
            top_l, top_r = st.columns([3.2, 1.3])
            with top_l:
                solver_choice = st.radio(
                    "代表コメントの選出に使うアルゴリズムを選択",
                    [pulp_label, ga_label],
                    index=0 if use_pulp else 1,
                    key="opt_solver_choice",
                    on_change=_set_main_panel,
                    args=("pulp",),
                )
            with top_r:
                st.write("")
                save_clicked = st.button(
                    "この選出バランスを好みに記憶",
                    key="btn_save_portfolio_pref",
                    type="primary",
                    width="stretch",
                    on_click=_set_main_panel,
                    args=("pulp",),
                )

            c1, c2, c3 = st.columns(3)
            with c1:
                per_cluster_n = st.slider(
                    "選出件数 / クラスター", 1, 5,
                    cur_per_cluster, key="opt_per_cluster_n", on_change=_set_main_panel, args=("pulp",),
                )
                st.caption("上記表に載せる件数です（各クラスターから指定件数ずつ抽出）。")
            with c2:
                max_chars = st.slider(
                    "1件あたり文字数上限", 40, 200, cur_max_chars,
                    step=20, key="opt_max_chars", on_change=_set_main_panel, args=("pulp",),
                )
                st.caption("各代表コメント1件あたりの文字数上限です。")
            with c3:
                div_level = st.slider(
                    "話題の多様性重視度", 1, 5, cur_div_level,
                    step=1, key="opt_div_level", on_change=_set_main_panel, args=("pulp",),
                )
                st.caption("高いほど複数クラスターへ分散して選出します（5段階）。")

            if save_clicked:
                new_pref = {
                    "max_items": per_cluster_n, "max_tokens": max_chars, "div_bonus": div_level,
                    "min_one": True, "solver": "PuLP" if solver_choice == pulp_label else "GA",
                    "saved_count": int(pref["saved_count"]) + 1,
                }
                st.session_state["portfolio_pref"] = new_pref
                save_user_portfolio_pref(new_pref)
                st.success("選出バランスを次回以降のデフォルト設定として記憶・保存しました。")
                st.rerun()

            if pref["saved_count"] > 0:
                st.caption(
                    f"記憶済み（{pref['saved_count']}回）: `{pref.get('solver', 'PuLP')}` / 各`{cur_per_cluster}件` / 上限`{cur_max_chars}字` / 多様性`{cur_div_level}/5`"
                )

        with st.expander("PuLP vs GA 性能比較", expanded=False):
            comp = pd.DataFrame(
                [
                    {"状態": "表示中" if use_pulp else "-", "手法": "PuLP (厳密解)", "価値スコア": pulp_res["objective"], "合計文字数": pulp_res["total_tokens"], "カバー数": pulp_res["clusters_covered"], "時間(ms)": pulp_res["elapsed_ms"]},
                    {"状態": "表示中" if not use_pulp else "-", "手法": "GA (近似解)", "価値スコア": ga_res["objective"], "合計文字数": ga_res["total_tokens"], "カバー数": ga_res["clusters_covered"], "時間(ms)": ga_res["elapsed_ms"]},
                ]
            )
            st.dataframe(comp, width="stretch", hide_index=True)

    with tab_rec:
        fb, apply_learning, active_cids = _get_learning_controls()
        ctrl_l, ctrl_r = st.columns([3, 1.3])
        with ctrl_l:
            st.toggle(
                "学習影響を推薦順位・メイン集計に反映する",
                key="apply_learning_effect", on_change=_set_main_panel, args=("pulp",),
            )
        with ctrl_r:
            st.button(
                "学習履歴リセット", key="btn_reset_learning", width="stretch",
                on_click=_reset_learning_history, disabled=(len(fb) == 0),
            )

        ordered_cids = sort_cluster_ids_special_last(df["cluster"].unique().tolist())
        cluster_id_to_label = {
            int(c): (str(df[df["cluster"] == c]["cluster_label"].iloc[0]) if "cluster_label" in df.columns else f"クラスター{int(c) + 1}")
            for c in ordered_cids
        }
        if fb:
            learned_label_map = {
                f"{cluster_id_to_label.get(int(cid), f'クラスター{int(cid) + 1}')} ({int(v.get('clicks', 0))}回学習)": int(cid)
                for cid, v in fb.items() if int(v.get("clicks", 0)) > 0
            }
            default_labels = [lbl for lbl, cid in learned_label_map.items() if cid in active_cids]
            selected_labels = st.multiselect(
                "適用中の学習ソース",
                options=list(learned_label_map.keys()), default=default_labels,
                key="active_learning_labels_select", disabled=not bool(st.session_state["apply_learning_effect"]),
                on_change=_set_main_panel, args=("pulp",),
            )
            st.session_state["active_learning_cids"] = [learned_label_map[lbl] for lbl in selected_labels]
            active_cids = st.session_state["active_learning_cids"]

        focus_mode = st.radio(
            "注目度の重視方針",
            ["人気トピック重視", "未発見コメント重視"],
            horizontal=True,
            key="ucb_focus_mode_radio",
            on_change=_set_main_panel,
            args=("pulp",),
        )
        kappa = 0.2 if focus_mode == "人気トピック重視" else 2.5

        rec_df = recommend_islands_bayesian(
            df, kappa=kappa, island_feedback=fb,
            apply_learning=bool(st.session_state["apply_learning_effect"]),
            active_feedback_clusters=active_cids,
        )

        if len(rec_df) > 0 and "cluster" in rec_df.columns:
            like_map = {}
            reply_map = {}
            for cid in rec_df["cluster"].tolist():
                grp = df[df["cluster"] == cid]
                like_map[cid] = float(np.log1p(grp["like_count"].mean())) if len(grp) else 0.0
                reply_map[cid] = float(np.log1p(grp["reply_count"].mean())) if len(grp) else 0.0

            base_ucb = rec_df["ベイズ獲得スコア(UCB)"].astype(float)
            like_bonus = rec_df["cluster"].map(like_map).fillna(0.0)
            reply_bonus = rec_df["cluster"].map(reply_map).fillna(0.0)
            if focus_mode == "人気トピック重視":
                rec_df["ベイズ獲得スコア(UCB)"] = (base_ucb + like_bonus * 0.6 + reply_bonus * 0.8).round(2)
            else:
                rec_df["ベイズ獲得スコア(UCB)"] = (base_ucb + like_bonus * 0.25 + reply_bonus * 0.6).round(2)

            rec_df["_c_order"] = rec_df["cluster"].apply(lambda c: 9999 if int(c) == -1 else int(c))
            rec_df = rec_df.sort_values("_c_order", ascending=True).drop(columns=["_c_order"]).reset_index(drop=True)

        rec_display = rec_df.drop(
            columns=["cluster", "類似ブースト", "感情標準偏差(対立度)", "タイプ判定"],
            errors="ignore",
        ).rename(
            columns={
                "島ラベル": "クラスターラベル",
                "深掘り学習回数": "あなたの注目マーク数",
                "ベイズ獲得スコア(UCB)": "次に見るべき注目度",
            }
        )
        st.dataframe(
            rec_display, width="stretch", hide_index=True,
            column_config={
                "クラスターラベル": st.column_config.TextColumn(width="medium"),
                "コメント数": st.column_config.NumberColumn(width="small"),
                "あなたの注目マーク数": st.column_config.NumberColumn(width="small"),
                "次に見るべき注目度": st.column_config.NumberColumn(width="small"),
            },
        )

        fb_col1, fb_col2 = st.columns([3, 1])
        cluster_opts = {label: cid for cid, label in cluster_id_to_label.items()}
        with fb_col1:
            fb_label = st.selectbox(
                "特徴が良かったクラスターを選択",
                list(cluster_opts.keys()), key="fb_island_select", on_change=_set_main_panel, args=("pulp",),
            )
        with fb_col2:
            st.write("")
            if st.button(
                "有用として学習", key="btn_island_feedback", type="primary",
                width="stretch", on_click=_enable_learning_panel,
            ):
                cid = cluster_opts[fb_label]
                cur = st.session_state["island_feedback"].get(cid, {"clicks": 0, "reward_sum": 0.0})
                st.session_state["island_feedback"][cid] = {
                    "clicks": int(cur["clicks"]) + 1, "reward_sum": float(cur["reward_sum"]) + 1.5,
                }
                if cid not in st.session_state["active_learning_cids"]:
                    st.session_state["active_learning_cids"].append(cid)
                st.success(f"「{fb_label}」を学習しました。")
                st.rerun()


def _render_semantic_query_bar_block(
    styled_df: pd.DataFrame,
    ordered_labels: list[str],
    section_key: str,
    placeholder: str,
    gemini_key: str,
    bar_color: str,
) -> None:
    q_text = st.text_input(
        "このテキストにそったコメントを優先表示",
        placeholder=placeholder,
        key=f"sem_q_{section_key}",
        on_change=_set_main_panel,
        args=("discover",),
    )

    if not q_text.strip():
        return

    matched_s, scores_s, backend = _cached_semantic_match(styled_df, q_text.strip(), "標準", gemini_key)
    work = styled_df.copy()
    work["_sem_score"] = scores_s
    hit_df = work[matched_s].copy()

    rows = []
    top3_by_cluster: list[tuple[str, pd.DataFrame]] = []
    for lbl in ordered_labels:
        sub = hit_df[hit_df["cluster_label"] == lbl]
        rows.append(
            {
                "cluster_label": lbl,
                "該当コメント数": len(sub),
                "top3_html": _format_top3_hover_html(sub),
            }
        )
        if len(sub) > 0:
            top3_by_cluster.append((lbl, sub.sort_values("like_count", ascending=False).head(3)))

    res_df = pd.DataFrame(rows)
    fig_q = px.bar(
        res_df,
        x="cluster_label",
        y="該当コメント数",
        custom_data=["top3_html"],
        title=f"「{q_text.strip()}」に沿うコメント数（計 {len(hit_df):,} 件）",
        color_discrete_sequence=[bar_color],
    )
    fig_q.update_traces(
        hovertemplate="<b>%{x}</b><br>該当件数: %{y}件<br><br><b>いいね上位3件:</b><br>%{customdata[0]}<extra></extra>"
    )
    fig_q.update_layout(xaxis_title="クラスターラベル", yaxis_title="該当コメント数", height=320, hoverlabel=dict(align="left"))
    st.plotly_chart(fig_q, width="stretch")

    if top3_by_cluster:
        with st.expander(f"「{q_text.strip()}」のクラスター別 いいね上位3件（全文表示）", expanded=True):
            for lbl, sub_top in top3_by_cluster:
                st.markdown(f"**{lbl}**")
                for rank_i, (_, r) in enumerate(sub_top.iterrows(), start=1):
                    st.markdown(
                        f"- **{rank_i}位**（いいね {int(r.get('like_count', 0))} / 類似度 {float(r.get('_sem_score', 0.0)):.3f}）：{str(r.get('text', ''))}"
                    )
    else:
        st.caption(f"条件に一致するコメントが 0 件でした（別の表現に変えて試してください / 判定方式: {backend}）。")


def render_style_and_flow_section(df: pd.DataFrame, exclude_terms: list[str] | None = None) -> None:
    styled_df = classify_posting_styles(df)
    if len(styled_df) == 0:
        st.caption("対象コメントがありません。")
        return

    show_yt_meta = _has_youtube_source(styled_df)
    yt_api_key = _get_youtube_api_key_silent()
    gemini_key = _get_gemini_api_key_silent()
    ordered_cids = sort_cluster_ids_special_last(styled_df["cluster"].unique().tolist())
    ordered_labels = [str(styled_df[styled_df["cluster"] == c]["cluster_label"].iloc[0]) for c in ordered_cids]

    t_style, t_flow = st.tabs(["1. 投稿スタイル・感情比較", "2. 会話の流れ（前・本文・後）"])

    with t_style:
        st.caption("棒グラフにカーソルを重ねると、各区分のいいね上位3件の全文が表示されます。")

        style_rows = []
        for (lbl, st_name), grp in styled_df.groupby(["cluster_label", "posting_style"], sort=False):
            style_rows.append(
                {
                    "cluster_label": lbl,
                    "posting_style": st_name,
                    "件数": len(grp),
                    "top3_html": _format_top3_hover_html(grp),
                }
            )
        cross_style = pd.DataFrame(style_rows)
        fig_style = px.bar(
            cross_style, x="cluster_label", y="件数", color="posting_style",
            custom_data=["posting_style", "top3_html"],
            category_orders={"cluster_label": ordered_labels},
            barmode="stack", title="クラスターごとの投稿スタイル構成比",
            color_discrete_map={
                "称賛・熱狂": "#16A34A",
                "批判・改善要望": "#E63946",
                "長文考察・解説": "#1D4ED8",
                "質問・議論": "#9333EA",
                "見どころ共有（タイムスタンプ）": "#06B6D4",
                "雑談・その他": "#94A3B8",
            },
        )
        fig_style.update_traces(
            hovertemplate="<b>%{x}</b><br>区分: %{customdata[0]} (%{y}件)<br><br><b>いいね上位3件:</b><br>%{customdata[1]}<extra></extra>"
        )
        fig_style.update_layout(
            xaxis_title="クラスターラベル", yaxis_title="コメント数", height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            hoverlabel=dict(align="left"),
        )
        st.plotly_chart(fig_style, width="stretch")

        _render_semantic_query_bar_block(
            styled_df, ordered_labels, section_key="style",
            placeholder="例: 演出やBGMを詳しく解説・考察している声",
            gemini_key=gemini_key, bar_color="#1D4ED8",
        )

        st.divider()

        pol_rows = []
        for (lbl, pol_name), grp in styled_df.groupby(["cluster_label", "polarity_ja"], sort=False):
            pol_rows.append(
                {
                    "cluster_label": lbl,
                    "polarity_ja": pol_name,
                    "件数": len(grp),
                    "top3_html": _format_top3_hover_html(grp),
                }
            )
        cross_pol = pd.DataFrame(pol_rows)
        fig_pol = px.bar(
            cross_pol, x="cluster_label", y="件数", color="polarity_ja",
            custom_data=["polarity_ja", "top3_html"],
            category_orders={"cluster_label": ordered_labels},
            barmode="stack", title="クラスターごとの文脈ポジネガ 4 分類構成比",
            color_discrete_map={
                "ポジティブのみ": "#16A34A", "ネガティブのみ": "#E63946",
                "両方（混在）": "#F97316", "いずれでもない（中立）": "#94A3B8",
            },
        )
        fig_pol.update_traces(
            hovertemplate="<b>%{x}</b><br>区分: %{customdata[0]} (%{y}件)<br><br><b>いいね上位3件:</b><br>%{customdata[1]}<extra></extra>"
        )
        fig_pol.update_layout(
            xaxis_title="クラスターラベル", yaxis_title="コメント数", height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            hoverlabel=dict(align="left"),
        )
        st.plotly_chart(fig_pol, width="stretch")

        _render_semantic_query_bar_block(
            styled_df, ordered_labels, section_key="polarity",
            placeholder="例: 課金圧やガチャの渋さに不満を持っている声",
            gemini_key=gemini_key, bar_color="#E63946",
        )

    with t_flow:
        all_total_n = max(1, len(styled_df))
        all_choice_label = f"全体（全クラスター合計・{len(styled_df):,}件）"
        island_choices = [all_choice_label] + ordered_labels
        focus_island = st.selectbox(
            "会話の流れを見る対象を選択",
            island_choices, key="flow_focus_island", on_change=_set_main_panel, args=("discover",),
        )
        sub_df = styled_df.copy() if focus_island == all_choice_label else styled_df[styled_df["cluster_label"] == focus_island].copy()
        cluster_n = len(sub_df)
        top2_body = sub_df.sort_values("like_count", ascending=False).head(2)

        pct_of_all = cluster_n / all_total_n * 100.0
        avg_l = float(sub_df["text"].astype(str).str.len().mean()) if cluster_n else 0.0
        freq_kws = extract_stage_keywords(sub_df["text"].tolist(), top_n=3, exclude_terms=exclude_terms)
        cooc_pairs = extract_cooccurrence_pairs(sub_df["text"].tolist(), top_n=3, exclude_terms=exclude_terms)

        m1, m2, m3 = st.columns([1.4, 1.8, 2.2])
        with m1:
            st.metric(
                "全体での割合",
                f"{pct_of_all:.1f}%",
                delta=f"{cluster_n} / {all_total_n} 件 (平均{avg_l:.0f}字)",
                delta_color="off",
            )
        with m2:
            st.markdown("**本文の頻出語（上位3つ）**")
            st.write("・".join(freq_kws) if freq_kws else "（抽出なし）")
        with m3:
            st.markdown("**本文の共起語（上位3ペア）**")
            st.write(" ／ ".join(cooc_pairs) if cooc_pairs else "（共起ペアなし）")

        st.divider()

        hdr_p, hdr_a1, hdr_b, hdr_a2, hdr_n = st.columns([3, 0.3, 3.4, 0.3, 3])
        with hdr_p:
            st.markdown("**前（直前コメント）**")
        with hdr_b:
            st.markdown("**本文（いいね上位2件）**")
        with hdr_n:
            st.markdown("**後（直後コメント）**")

        if len(top2_body) == 0:
            st.caption("（該当コメントなし）")
        else:
            for rank_idx, (_, brow) in enumerate(top2_body.iterrows(), start=1):
                p_item, n_item = _find_prev_next_comments(brow, styled_df, yt_api_key, show_yt_meta)
                c_prev, c_arr1, c_body, c_arr2, c_next = st.columns([3, 0.3, 3.4, 0.3, 3])

                with c_prev:
                    with st.container(border=True):
                        st.caption(f"▼ 本文{rank_idx}位の直前")
                        if p_item is None:
                            st.caption("（直前のコメントなし）")
                        else:
                            txt = str(p_item.get("text", ""))
                            shown = txt if len(txt) <= 100 else txt[:100] + "…"
                            st.caption(f"(いいね{int(p_item.get('like_count', 0) or 0)}) {shown}")
                            if show_yt_meta:
                                cite_md = _format_video_citation_md(p_item)
                                if cite_md:
                                    st.caption(f"引用元: {cite_md}")

                with c_arr1:
                    st.markdown("<div style='text-align:center; font-size:20px; padding-top:28px;'>-></div>", unsafe_allow_html=True)

                with c_body:
                    with st.container(border=True):
                        txt = str(brow["text"])
                        shown = txt if len(txt) <= 110 else txt[:110] + "…"
                        st.caption(f"**{rank_idx}位** (いいね{int(brow['like_count'])}) {shown}")
                        if show_yt_meta:
                            cite_md = _format_video_citation_md(brow)
                            if cite_md:
                                st.caption(f"引用元: {cite_md}")

                with c_arr2:
                    st.markdown("<div style='text-align:center; font-size:20px; padding-top:28px;'>-></div>", unsafe_allow_html=True)

                with c_next:
                    with st.container(border=True):
                        st.caption(f"▼ 本文{rank_idx}位の直後")
                        if n_item is None:
                            st.caption("（直後のコメントなし）")
                        else:
                            prefix = "[返信] " if n_item.get("_is_reply") else ""
                            txt = str(n_item.get("text", ""))
                            shown = txt if len(txt) <= 100 else txt[:100] + "…"
                            st.caption(f"{prefix}(いいね{int(n_item.get('like_count', 0) or 0)}) {shown}")
                            if show_yt_meta:
                                cite_md = _format_video_citation_md(n_item)
                                if cite_md:
                                    st.caption(f"引用元: {cite_md}")


def render_main_workspace(df: pd.DataFrame, source_note: str, is_real: bool) -> pd.DataFrame:
    if "active_override_df" in st.session_state:
        st.warning(f"現在のデータ: {source_note}（左サイドバーのボタンで初期の蓄積実データへ戻せます）")
    elif is_real:
        st.success(f"現在のデータ: {source_note}")
    else:
        st.info(f"現在のデータ: {source_note}")

    if "fast_path_result" in st.session_state:
        with st.expander("直近の Cloud Run Fast Path レスポンス", expanded=True):
            st.json(st.session_state["fast_path_result"])

    if "cluster_params" not in st.session_state:
        st.session_state["cluster_params"] = {
            "min_likes": 0, "min_replies": 0, "n_clusters": 5, "min_sim": 0.05,
            "date_range": None, "global_kws": ["", "", ""], "global_mode": "AND",
        }
    cp = st.session_state["cluster_params"]
    if "seed_by_slot" not in st.session_state:
        st.session_state["seed_by_slot"] = {}
    if "seed_comment_ids" not in st.session_state:
        st.session_state["seed_comment_ids"] = []

    dt_series, _ = extract_datetime_series(df)
    has_dates = dt_series is not None and dt_series.notna().sum() >= 2

    with st.container(border=True):
        st.markdown("#### 分析条件・クラスター形成を決める")

        r1c1, r1c2, r1c3, r1c4 = st.columns([1.5, 1.5, 1.5, 1.5])
        with r1c1:
            max_like = int(df["like_count"].max()) if len(df) else 100
            f_min_likes = st.slider(
                "いいね数フィルタ（下限）", 0, max(10, max_like),
                min(int(cp["min_likes"]), max(10, max_like)), key="ui_min_likes",
            )
            st.caption("このいいね数以上を残します。")
        with r1c2:
            max_rep = int(df["reply_count"].max()) if len(df) else 5
            f_min_replies = st.slider(
                "返信数フィルタ（下限）", 0, max(5, max_rep),
                min(int(cp["min_replies"]), max(5, max_rep)), key="ui_min_replies",
            )
            st.caption("返信が付いた投稿に絞れます。")
        with r1c3:
            f_n_clusters = st.slider(
                "クラスター形成数", 2, 8,
                min(8, max(2, int(cp["n_clusters"]))), key="ui_n_clusters",
            )
            st.caption("話題をいくつに分けるか指定。")
        with r1c4:
            f_min_sim = st.slider(
                "コサイン類似度", 0.00, 1.00,
                float(cp["min_sim"]), step=0.05, key="ui_min_sim",
            )
            st.caption("高値圏は高類似度のみ集約")

        f_date_range = None
        if has_dates and dt_series is not None:
            min_d, max_d = dt_series.min().date(), dt_series.max().date()
            if min_d < max_d:
                saved_dr = cp.get("date_range")
                default_dr = (saved_dr[0], saved_dr[1]) if (isinstance(saved_dr, (list, tuple)) and len(saved_dr) == 2 and min_d <= saved_dr[0] <= saved_dr[1] <= max_d) else (min_d, max_d)
                f_date_range = st.slider("投稿期間フィルタ", min_value=min_d, max_value=max_d, value=default_dr, key="ui_date_range")
        else:
            st.caption("投稿期間フィルタ：現在の蓄積データには投稿日時列がないため無効です（API直接取得・日時付きXファイル・サンプルで有効化）。")

        base_for_filter = df.copy()
        applied_dr = cp.get("date_range")
        if has_dates and dt_series is not None and isinstance(applied_dr, (list, tuple)) and len(applied_dr) == 2:
            mask_dt = (dt_series.dt.date >= applied_dr[0]) & (dt_series.dt.date <= applied_dr[1])
            base_for_filter = base_for_filter[mask_dt].copy()

        filtered = filter_comments_three_slots(
            base_for_filter, min_likes=int(cp["min_likes"]), min_replies=int(cp["min_replies"]),
            keywords=[], mode="AND",
        )
        active_seeds = list(st.session_state.get("seed_comment_ids", []))
        if active_seeds:
            existing_cids = set(filtered["comment_id"].astype(str).tolist())
            missing_seeds = [c for c in active_seeds if c not in existing_cids]
            if missing_seeds:
                extra_seed_rows = df[df["comment_id"].astype(str).isin(missing_seeds)]
                filtered = pd.concat([filtered, extra_seed_rows], ignore_index=True)

        if len(filtered) == 0:
            st.warning("条件に一致するコメントがありません。フィルタ条件を緩めて再実行してください。")
            if st.button("この分析条件で再クラスタリングを実行", type="primary", width="stretch", key="btn_recluster_empty"):
                st.session_state["cluster_params"] = {
                    "min_likes": f_min_likes, "min_replies": f_min_replies,
                    "n_clusters": f_n_clusters, "min_sim": f_min_sim, "date_range": f_date_range,
                    "global_kws": ["", "", ""], "global_mode": "AND",
                }
                st.rerun()
            return filtered

        exclude_terms = st.session_state.get("active_exclude_terms", [])
        gemini_key = _get_gemini_api_key_silent()
        with st.spinner("コメントのクラスターを計算中..."):
            cached_df, backend_name, _ = _cached_recluster(
                filtered,
                n_clusters=int(cp["n_clusters"]),
                min_similarity=float(cp["min_sim"]),
                exclude_terms=tuple(exclude_terms),
                gemini_api_key=gemini_key,
                seed_comment_ids=tuple(active_seeds),
            )
            working_df = cached_df.copy()
        st.session_state["last_embedding_backend"] = backend_name

        st.divider()
        ik_hdr_l, ik_hdr_r = st.columns([3.5, 1.5])
        with ik_hdr_l:
            st.markdown("**各クラスターごとの個別単語絞り込み ＆ 基準コメント選定**")
        with ik_hdr_r:
            st.button(
                "個別単語・基準をすべて消去",
                key="btn_clear_island_kw_integrated",
                width="stretch",
                on_click=_clear_island_keywords_and_seeds,
            )

        all_cluster_ids = sort_cluster_ids_special_last(working_df["cluster"].unique().tolist())
        valid_all_cids = set(df["comment_id"].astype(str).tolist())
        seed_by_slot: dict[int, str] = {
            int(k): str(v) for k, v in st.session_state.get("seed_by_slot", {}).items() if str(v) in valid_all_cids
        }
        all_df_sorted = df.sort_values("like_count", ascending=False).copy()

        per_cluster_kws: dict[int, list[str]] = {}
        per_island_dfs = []
        updated_seed_by_slot: dict[int, str] = dict(seed_by_slot)

        for idx_i, cid in enumerate(all_cluster_ids):
            sub_island = working_df[working_df["cluster"] == cid]
            island_name = str(sub_island["cluster_label"].iloc[0])
            ic1, ic2, ic3, ic4 = st.columns([1.4, 1.4, 1.4, 1.3])
            with ic1:
                ik1 = st.text_input(f"{island_name}｜単語1", key=f"ikw_{idx_i}_1")
            with ic2:
                ik2 = st.text_input("単語2", key=f"ikw_{idx_i}_2")
            with ic3:
                ik3 = st.text_input("単語3", key=f"ikw_{idx_i}_3")
            with ic4:
                imode = st.radio("条件", ["全て含む", "いずれか含む"], horizontal=True, key=f"imode_{idx_i}")

            kw_list = [ik1, ik2, ik3]
            mode_str = "AND" if imode == "全て含む" else "OR"
            per_cluster_kws[int(cid)] = kw_list
            per_island_dfs.append(filter_comments_three_slots(sub_island, 0, 0, kw_list, mode_str))

            if int(cid) != -1:
                other_chosen = {v for k, v in updated_seed_by_slot.items() if k != idx_i}
                cur_slot_seed = updated_seed_by_slot.get(idx_i, "")
                cand_pool = filter_comments_three_slots(all_df_sorted, 0, 0, kw_list, mode_str)
                cand_pool = cand_pool[~cand_pool["comment_id"].astype(str).isin(other_chosen)].copy()

                seed_preview = ""
                if cur_slot_seed:
                    m_row = df[df["comment_id"].astype(str) == cur_slot_seed]
                    if len(m_row) > 0:
                        seed_preview = f"（選択中: 「{str(m_row['text'].iloc[0]).replace(chr(10), ' ')[:20]}…」）"

                with st.expander(f"基準コメントを選ぶ（{island_name}）{seed_preview}", expanded=False):
                    if len(cand_pool) == 0:
                        st.caption("条件に一致する候補コメントがありません。")
                    else:
                        slot_tbl = pd.DataFrame(
                            {
                                "基準": cand_pool["comment_id"].astype(str) == cur_slot_seed,
                                "comment_id": cand_pool["comment_id"].astype(str),
                                "いいね数": cand_pool["like_count"].astype(int),
                                "コメント本文": cand_pool["text"].astype(str),
                            }
                        )
                        edited_slot = st.data_editor(
                            slot_tbl,
                            key=f"seed_slot_editor_{idx_i}",
                            width="stretch",
                            height=180,
                            hide_index=True,
                            disabled=["comment_id", "いいね数", "コメント本文"],
                            column_config={
                                "基準": st.column_config.CheckboxColumn("基準", width="small"),
                                "comment_id": None,
                                "いいね数": st.column_config.NumberColumn("いいね数", width="small"),
                                "コメント本文": st.column_config.TextColumn("コメント本文（1件選択・他クラスターと重複不可）", width="large"),
                            },
                        )
                        checked_ids = edited_slot.loc[edited_slot["基準"], "comment_id"].astype(str).tolist()
                        if len(checked_ids) == 0:
                            updated_seed_by_slot.pop(idx_i, None)
                        else:
                            newly = [c for c in checked_ids if c != cur_slot_seed]
                            updated_seed_by_slot[idx_i] = newly[0] if newly else checked_ids[0]

        st.session_state["seed_by_slot"] = updated_seed_by_slot

        if per_island_dfs:
            working_df = pd.concat(per_island_dfs, ignore_index=True)

        st.divider()
        if st.button("この分析条件で再クラスタリングを実行", type="primary", width="stretch", key="btn_recluster_bottom"):
            ordered_seed_ids = [
                updated_seed_by_slot[k] for k in sorted(updated_seed_by_slot.keys())
                if updated_seed_by_slot.get(k)
            ]
            st.session_state["seed_comment_ids"] = ordered_seed_ids
            st.session_state["cluster_params"] = {
                "min_likes": f_min_likes, "min_replies": f_min_replies,
                "n_clusters": f_n_clusters, "min_sim": f_min_sim, "date_range": f_date_range,
                "global_kws": ["", "", ""], "global_mode": "AND",
            }
            st.rerun()

    if len(working_df) == 0:
        st.warning("個別単語に一致するコメントがありません。")
        return working_df

    working_df = apply_keyword_island_labels(
        working_df,
        global_keywords=[],
        per_cluster_keywords=per_cluster_kws,
        exclude_terms=exclude_terms,
    )
    show_yt_meta = _has_youtube_source(working_df)

    if show_yt_meta:
        vid_tbl = _build_source_videos_table(working_df)
        if len(vid_tbl) > 0:
            with st.expander(f"取得元動画の一覧（{len(vid_tbl)}本・計{len(working_df):,}件）", expanded=False):
                st.dataframe(
                    vid_tbl,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "動画タイトル": st.column_config.TextColumn(width="large"),
                        "チャンネル名": st.column_config.TextColumn(width="medium"),
                        "取得親コメント数": st.column_config.NumberColumn(width="small"),
                        "いいね合計": st.column_config.NumberColumn(width="small"),
                        "動画URL": st.column_config.LinkColumn("動画URL", display_text="動画を開く", width="small"),
                    },
                )

    fb, apply_learning, active_cids = _get_learning_controls()
    comment_boost = compute_learning_comment_boost(working_df, island_feedback=fb, apply_learning=apply_learning, active_feedback_clusters=active_cids)
    has_active_boost = bool(apply_learning and len(active_cids) > 0 and float(comment_boost.max() if len(comment_boost) else 0.0) > 0.0)

    _, _, summary_map = get_active_summary_model_and_map(working_df)

    with st.expander("上位エンゲージメントコメント (行クリックで返信上位3件)", expanded=False):
        ranked_base = working_df.copy()
        ranked_base["learning_boost"] = comment_boost.values if len(comment_boost) == len(ranked_base) else 0.0
        n_cls = max(1, int(ranked_base["cluster"].nunique()))
        ranked = select_top_comments_balanced(ranked_base, top_n=max(18, n_cls * 3), min_per_cluster=3)
        if has_active_boost and len(ranked) > 0:
            ranked["_sort_key"] = np.log1p(ranked["like_count"].astype(float)) + ranked["learning_boost"].astype(float) * 3.0
            ranked = ranked.sort_values("_sort_key", ascending=False).reset_index(drop=True)
        else:
            ranked = _sort_df_cluster_order(ranked)

        ranked_view = ranked.copy()
        ranked_view["ai_summary"] = [summary_map.get(str(lbl), "-") for lbl in ranked_view["cluster_label"].astype(str)]

        base_cols = ["cluster_label", "text", "ai_summary", "like_count", "reply_count", "pos_neg_ratio"]
        if show_yt_meta:
            for mcol in ("source_title", "channel_title", "video_url"):
                if mcol in ranked_view.columns:
                    base_cols.append(mcol)
        display_cols = [c for c in base_cols if c in ranked_view.columns]
        rename_map = {
            "cluster_label": "クラスターラベル",
            "text": "コメント本文",
            "ai_summary": "クラスター内容のAI要約モデル",
            "like_count": "いいね数",
            "reply_count": "返信数",
            "pos_neg_ratio": "ポジネガ比率 (各0〜1)",
            "source_title": "元動画タイトル",
            "channel_title": "チャンネル名",
            "video_url": "動画URL",
        }
        table_event = st.dataframe(
            ranked_view[display_cols].rename(columns=rename_map),
            width="stretch", height=340, hide_index=True, on_select="rerun", selection_mode="single-row", key="top_comments_table",
            column_config={
                "クラスターラベル": st.column_config.TextColumn(width="small"),
                "コメント本文": st.column_config.TextColumn(width="medium"),
                "クラスター内容のAI要約モデル": st.column_config.TextColumn(width="medium"),
                "いいね数": st.column_config.NumberColumn(width="small"),
                "返信数": st.column_config.NumberColumn(width="small"),
                "ポジネガ比率 (各0〜1)": st.column_config.TextColumn(width="small"),
                "元動画タイトル": st.column_config.TextColumn(width="medium"),
                "チャンネル名": st.column_config.TextColumn(width="small"),
                "動画URL": st.column_config.LinkColumn("動画URL", display_text="動画を開く", width="small"),
            },
        )

        selected_rows = table_event.selection.rows if hasattr(table_event, "selection") and table_event.selection else []
        if selected_rows:
            sel_idx = selected_rows[0]
            if 0 <= sel_idx < len(ranked):
                sel_row = ranked.iloc[sel_idx]
                replies = parse_top_replies(sel_row.get("top_replies"), max_n=3)
                with st.container(border=True):
                    st.markdown(f"**選択中のコメント（いいね {int(sel_row['like_count'])} / `{sel_row['cluster_label']}`）**")
                    st.write(str(sel_row["text"]))
                    if show_yt_meta:
                        cite_md = _format_video_citation_md(sel_row)
                        if cite_md:
                            st.markdown(f"**引用元動画:** {cite_md}")
                    if replies:
                        st.markdown(f"**返信上位 {len(replies)} 件:**")
                        for idx_r, rep in enumerate(replies, start=1):
                            st.markdown(f"- **{idx_r}位** (いいね{int(rep.get('like_count', 0))}) {rep.get('text', '')}")
                    else:
                        st.caption("このコメントには返信データがありません。")

    with st.expander("メイングラフの表示切替", expanded=False):
        map_mode = st.radio(
            "グラフ種別を選択",
            [
                "話題の近さマップ (文意が近いほど近くに点同士が配置)",
                "反応マップ (縦軸：いいね数 × 横軸：返信数)",
            ],
            horizontal=True,
            key="scatter_axis_mode",
        )

        plot_df, color_map, legend_order = _build_island_color_map_with_counts(working_df)
        plot_df["いいね数"] = plot_df["like_count"]
        plot_df["返信数"] = plot_df["reply_count"]
        plot_df["ポジネガ比率"] = plot_df["pos_neg_ratio"]
        plot_df["本文"] = plot_df["text"].apply(_wrap_hover_text)

        extra_hover: dict[str, bool] = {}
        if show_yt_meta:
            if "source_title" in plot_df.columns:
                plot_df["元動画"] = plot_df["source_title"].fillna("").astype(str).apply(lambda s: _wrap_hover_text(s, width=28, max_len=70))
                extra_hover["元動画"] = True
            if "channel_title" in plot_df.columns:
                plot_df["チャンネル名"] = plot_df["channel_title"].fillna("").astype(str)
                extra_hover["チャンネル名"] = True
            if "video_url" in plot_df.columns:
                plot_df["動画URL"] = plot_df["video_url"].fillna("").astype(str)
                extra_hover["動画URL"] = True

        if map_mode.startswith("話題"):
            ax_col_y, ax_col_x = st.columns(2)
            with ax_col_y:
                axis_y_kw = st.text_input(
                    "縦軸（上側）に近づける単語・文意",
                    placeholder="例: 感動・神演出（強い性質ほど左上へ集中）",
                    key="scatter_axis_y_kw",
                )
            with ax_col_x:
                axis_x_kw = st.text_input(
                    "横軸（右側）に近づける単語・文意",
                    placeholder="例: 課金・改善要望（強い性質ほど右下へ集中）",
                    key="scatter_axis_x_kw",
                )

            if not (axis_x_kw.strip() and axis_y_kw.strip()):
                st.info("縦軸と横軸の両方に単語・文意を入力すると、それぞれの性質を帯びたコメントが左上・右下に分布するマップが表示されます。")
            else:
                axis_res = _cached_axis_scores(plot_df, axis_x_kw.strip(), axis_y_kw.strip(), gemini_key)
                if axis_res is not None:
                    x_vals, y_vals, _ = axis_res
                    plot_df["_plot_x"] = x_vals
                    plot_df["_plot_y"] = y_vals
                    x_label = f"横軸（右ほど「{axis_x_kw.strip()}」の性質が強い → 右下に集中）"
                    y_label = f"縦軸（上ほど「{axis_y_kw.strip()}」の性質が強い → 左上に集中）"
                    hover_cfg = {
                        "_plot_x": False, "_plot_y": False, "island_legend": False,
                        "いいね数": True, "返信数": True, "ポジネガ比率": True, "本文": True, **extra_hover,
                    }
                    fig = px.scatter(
                        plot_df, x="_plot_x", y="_plot_y", color="island_legend", color_discrete_map=color_map,
                        category_orders={"island_legend": legend_order},
                        hover_data=hover_cfg,
                        title="コメントのクラスター分布（話題の近さマップ）", height=500,
                    )
                    fig.update_layout(
                        xaxis_title=x_label,
                        yaxis_title=y_label,
                        legend_title_text="クラスター（件数）",
                        margin=dict(l=95, r=20, t=55, b=65),
                    )
                    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white"), opacity=0.88))
                    st.plotly_chart(fig, width="stretch")
        else:
            hover_cfg = {
                "reply_count": False, "like_count": False, "island_legend": False,
                "いいね数": True, "返信数": True, "ポジネガ比率": True, "本文": True, **extra_hover,
            }
            fig = px.scatter(
                plot_df, x="reply_count", y="like_count", color="island_legend", color_discrete_map=color_map,
                category_orders={"island_legend": legend_order},
                hover_data=hover_cfg,
                title="反応マップ（縦軸：いいね数 × 横軸：返信数）", height=480,
            )
            fig.update_layout(xaxis_title="返信数", yaxis_title="いいね数", legend_title_text="クラスター（件数）")
            fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white"), opacity=0.88))
            st.plotly_chart(fig, width="stretch")

            if int(working_df["reply_count"].max()) == 0:
                st.caption("補足：現在の蓄積データは返信数がすべて 0 件のため、横軸 0 の位置に縦並びで表示されています（API直接取得やサンプルで横方向にも広がります）。")

    with st.expander("クラスター別 コメント数・感情構成サマリー", expanded=False):
        summary_tbl = _build_cluster_summary_table(working_df)
        st.dataframe(
            summary_tbl, width="stretch", hide_index=True,
            column_config={
                "クラスターラベル": st.column_config.TextColumn(width="medium"),
                "表示コメント数": st.column_config.TextColumn(width="small"),
                "ポジティブコメントのみ": st.column_config.TextColumn(width="small"),
                "ネガティブコメントのみ": st.column_config.TextColumn(width="small"),
                "両方（混在）": st.column_config.TextColumn(width="small"),
                "いずれでもない": st.column_config.TextColumn(width="small"),
            },
        )

    with st.expander(f"全コメント一覧（条件無視・読み込み全 {len(df):,} 件 / 単語絞り込み）", expanded=False):
        rk1, rk2, rk3, rk4, rk5 = st.columns([1.3, 1.3, 1.3, 1.3, 0.9])
        with rk1:
            raw_kw1 = st.text_input("単語絞り込み 1", placeholder="例1: 演出", key="raw_all_kw_1")
        with rk2:
            raw_kw2 = st.text_input("単語絞り込み 2", placeholder="例2: 声優", key="raw_all_kw_2")
        with rk3:
            raw_kw3 = st.text_input("単語絞り込み 3", placeholder="例3: ライブ", key="raw_all_kw_3")
        with rk4:
            raw_mode = st.radio("条件", ["全て含む", "いずれか含む"], horizontal=True, key="raw_all_kw_mode")
        with rk5:
            st.write("")
            st.button("消去", key="btn_clear_raw_all_kw", width="stretch", on_click=_clear_raw_all_keywords)

        raw_mode_str = "AND" if raw_mode == "全て含む" else "OR"
        raw_filtered = filter_comments_three_slots(df, 0, 0, [raw_kw1, raw_kw2, raw_kw3], raw_mode_str)
        raw_filtered = raw_filtered.sort_values("like_count", ascending=False).reset_index(drop=True)
        st.caption(f"表示中: {len(raw_filtered):,} / 全 {len(df):,} 件（いいね数・返信数・期間・クラスター条件を無視した全件表示）")

        raw_cols = ["text", "like_count", "reply_count", "pos_neg_ratio"]
        if _has_youtube_source(raw_filtered):
            for mcol in ("source_title", "channel_title", "video_url"):
                if mcol in raw_filtered.columns:
                    raw_cols.append(mcol)
        raw_cols = [c for c in raw_cols if c in raw_filtered.columns]
        raw_rename = {
            "text": "コメント本文",
            "like_count": "いいね数",
            "reply_count": "返信数",
            "pos_neg_ratio": "ポジネガ比率 (各0〜1)",
            "source_title": "元動画タイトル",
            "channel_title": "チャンネル名",
            "video_url": "動画URL",
        }
        st.dataframe(
            raw_filtered[raw_cols].rename(columns=raw_rename),
            width="stretch",
            height=360,
            hide_index=True,
            column_config={
                "コメント本文": st.column_config.TextColumn(width="large"),
                "いいね数": st.column_config.NumberColumn(width="small"),
                "返信数": st.column_config.NumberColumn(width="small"),
                "ポジネガ比率 (各0〜1)": st.column_config.TextColumn(width="small"),
                "元動画タイトル": st.column_config.TextColumn(width="medium"),
                "チャンネル名": st.column_config.TextColumn(width="small"),
                "動画URL": st.column_config.LinkColumn("動画URL", display_text="動画を開く", width="small"),
            },
        )

    st.divider()
    st.markdown("#### サブ：分析や集計の補足機能")

    render_hover_tip(
        "パネル1の概要（カーソルを合わせる）",
        "「クラスター内容のAI要約モデル」で適用するAIモデルを決めます。",
    )
    with st.expander(
        "1. AI要約モデルの選考",
        expanded=(st.session_state.get("active_main_panel") == "ab"),
    ):
        render_ab_inline_section(working_df)

    render_hover_tip(
        "パネル2の概要（カーソルを合わせる）",
        "各クラスターに関して、貴方の好みに合う代表コメントを選べます。",
    )
    with st.expander(
        "2. 代表コメント選定 ＆ コメント推薦機能の調整（記憶学習）",
        expanded=(st.session_state.get("active_main_panel") == "pulp"),
    ):
        render_pulp_and_recommend_section(working_df, learning_boost=comment_boost if has_active_boost else None)

    render_hover_tip(
        "パネル3の概要（カーソルを合わせる）",
        "各クラスターの投稿スタイル・感情比率を比較し、文意条件での定量分析や本文1位・2位の前後コメントを確認できます。",
    )
    with st.expander(
        "3. クラスター別のコメント傾向比較 ＆ 会話の流れ",
        expanded=(st.session_state.get("active_main_panel") == "discover"),
    ):
        render_style_and_flow_section(working_df, exclude_terms=exclude_terms)

    return working_df


def main() -> None:
    if not check_access_gate():
        return
    _inject_tooltip_css()

    st.title("C109 YouTube / X Analytics")

    render_fast_path_sidebar()

    if "active_override_df" in st.session_state:
        df = st.session_state["active_override_df"]
        source_note = st.session_state.get("active_override_note", "即時取得データ")
        is_real = True
    else:
        df, source_note, is_real = load_cluster_dataset()

    active_df = render_main_workspace(df, source_note, is_real)
    base_df = active_df if len(active_df) > 0 else df

    render_sidebar_ai_assistants(base_df)
    render_sidebar_export_and_guide(base_df)


if __name__ == "__main__":
    main()