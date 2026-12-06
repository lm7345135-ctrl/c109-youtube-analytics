import html
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from ab_testing_report import (
    get_active_summary_model_and_map,
    render_ab_inline_section,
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
    describe_umap_axes,
    enrich_sentiment_columns,
    extract_stage_keywords,
    parse_top_replies,
    recluster_with_constraints,
    select_top_comments_balanced,
)
from optimizers import recommend_islands_bayesian, solve_portfolio_ga, solve_portfolio_pulp
from persona_ai import (
    MODEL_CHOICES,
    MULTILINGUAL_PRESETS,
    analyze_multilingual_comment,
    answer_as_persona,
    explain_multilingual_context,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT_DIR / "data" / "outputs"

ISLAND_PALETTE = [
    "#E63946",  # 鮮やかな赤
    "#1D4ED8",  # 濃い青
    "#16A34A",  # 鮮やかな緑
    "#F97316",  # オレンジ
    "#9333EA",  # 紫
    "#06B6D4",  # シアン
    "#EC4899",  # マゼンタ
    "#84CC16",  # ライム
]

SOURCE_GUIDE_TEXT = {
    SOURCE_MODES[0]: "指定した YouTube チャンネルの最新複数動画から、親コメントと返信（いいね上位3件）をまとめて取得します。",
    SOURCE_MODES[1]: "入力した検索キーワードでヒットした上位 YouTube 動画群のコメントを横断集計します。",
    SOURCE_MODES[2]: "規約遵守のため、Step 1 ブラウザ拡張機能で検索結果画面から抽出したローカル DOM ファイル（JSON/CSV）を取り込みます。",
    SOURCE_MODES[3]: "規約遵守のため、Step 1 ブラウザ拡張機能で特定アカウント画面から抽出したローカル DOM ファイル（JSON/CSV）を取り込みます。",
}

st.set_page_config(
    page_title="C109 YouTube / X Analytics & MLOps Studio (分析スタジオ)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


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
    """2段階セキュア認証ゲート（Google OAuth / パスワード / 公開デモモード）"""
    if _has_google_oauth_config() and hasattr(st, "login") and hasattr(st, "user"):
        is_logged_in = getattr(st.user, "is_logged_in", False)
        if not is_logged_in:
            st.title("🔒 C109 Analytics Studio - Google OAuth (Google認証)")
            st.info("権限管理されたダッシュボードです。Google アカウントでログインしてください。")
            if st.button("Google アカウントでログイン", type="primary"):
                st.login("google")
            return False
        user_email = getattr(st.user, "email", "authenticated-user")
        st.sidebar.caption(f"👤 Google ログイン中: `{user_email}`")
        if st.sidebar.button("ログアウト"):
            st.logout()
        return True

    expected = None
    try:
        expected = st.secrets.get("APP_PASSWORD")
    except Exception:
        expected = os.getenv("APP_PASSWORD")

    if not expected:
        return True

    if st.session_state.get("authenticated"):
        return True

    st.title("🔒 C109 Analytics Studio - アクセス認証")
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
        out["cluster_label"] = out["cluster"].apply(lambda c: f"島{c}")
    return enrich_sentiment_columns(out)


def build_sample_dataset_with_replies() -> pd.DataFrame:
    """初見ユーザー向けに「返信上位3件ポップアップ」と「実スレッド会話フロー」を即体験できるサンプルデータ"""
    rng = np.random.default_rng(7)
    records = [
        {
            "comment_id": "DEMO_001",
            "text": "デアリングタクトの三冠演出、終盤のBGM切り替わりで完全に鳥肌が立った！",
            "like_count": 1240,
            "reply_count": 4,
            "top_replies": json.dumps(
                [
                    {"text": "わかる！あそこの静寂から一気に光が広がるカメラワーク神すぎる", "like_count": 185},
                    {"text": "初見でマジで泣いた、リピートが止まらない", "like_count": 92},
                    {"text": "2:14 あたりの表情変化に気づいた人いる？細かすぎる", "like_count": 47},
                    {"text": "演出班に拍手したい", "like_count": 12},
                ],
                ensure_ascii=False,
            ),
        },
        {
            "comment_id": "DEMO_002",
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
        records.append(
            {
                "comment_id": f"DEMO_{idx:03d}",
                "text": txt,
                "like_count": int(rng.integers(20, 420)),
                "reply_count": int(rng.integers(0, 2)),
                "top_replies": "[]",
            }
        )
    return _normalize_cluster_df(pd.DataFrame(records))


@st.cache_data(ttl=300)
def load_cluster_dataset() -> tuple[pd.DataFrame, str, bool]:
    """Step 3 の実データ CSV（リポジトリ内 / 出力フォルダ）を優先読込"""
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
    """いいね・返信下限＋キーワード3枠（AND/OR）によるフィルタリング"""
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


def _build_island_color_map_with_counts(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """凡例に件数を併記し、見分けやすい高コントラスト配色を割り当て（島-1は薄グレー固定）"""
    out = df.copy()
    color_map: dict[str, str] = {}
    if len(out) == 0:
        out["island_legend"] = []
        return out, color_map

    legend_map: dict[int, str] = {}
    color_idx = 0
    for cid, grp in out.groupby("cluster"):
        cid_int = int(cid)
        base_lbl = str(grp["cluster_label"].iloc[0])
        leg = f"{base_lbl} ({len(grp)}件)"
        legend_map[cid_int] = leg
        if cid_int == -1:
            color_map[leg] = "#B0B7C3"
        else:
            color_map[leg] = ISLAND_PALETTE[color_idx % len(ISLAND_PALETTE)]
            color_idx += 1

    out["island_legend"] = out["cluster"].map(legend_map)
    return out, color_map


def select_stage_representative_top3(sub_df: pd.DataFrame, keywords: list[str], top_n: int = 3) -> pd.DataFrame:
    """
    会話フローの各 Lv において、傾向ワードを象徴する（含む）コメントを優先し、
    いいね数が多い上位 3 件を抽出する。
    """
    if len(sub_df) == 0:
        return sub_df.copy()
    work = sub_df.copy()
    if keywords:
        low_texts = work["text"].astype(str).str.lower()
        work["_kw_hits"] = [sum(1 for kw in keywords if kw.lower() in t) for t in low_texts]
        return work.sort_values(["_kw_hits", "like_count"], ascending=[False, False]).head(top_n)
    return work.sort_values("like_count", ascending=False).head(top_n)


def build_hover_popup_ranking_html(ranked: pd.DataFrame, summary_map: dict[str, str]) -> str:
    """
    上位エンゲージメントコメント表を HTML/CSS で構築。
    ・コメント本文にマウスカーソルを重ねると「💬 返信上位3件」がポップアップ表示される
    ・各行に現在採用中 AI モデルのクラスター要約を追記
    """
    css = """
    <style>
    .c109-table-wrap { overflow-x: auto; overflow-y: visible; margin-top: 6px; margin-bottom: 12px; }
    .c109-table { width: 100%; border-collapse: collapse; font-size: 13px; background: #ffffff; }
    .c109-table th { background: #f1f5f9; color: #0f172a; text-align: left; padding: 8px 10px; border-bottom: 2px solid #cbd5e1; white-space: nowrap; }
    .c109-table td { padding: 8px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: top; color: #1e293b; }
    .c109-table tr:hover { background: #f8fafc; }
    .c109-comment-cell { position: relative; cursor: help; min-width: 260px; max-width: 420px; }
    .c109-reply-badge { display: inline-block; margin-left: 6px; padding: 1px 6px; font-size: 11px; border-radius: 10px; background: #e0f2fe; color: #0369a1; font-weight: 600; }
    .c109-popup {
        display: none; position: absolute; left: 0; top: 100%; z-index: 9999;
        width: 380px; max-width: 90vw; padding: 10px 12px;
        background: #0f172a; color: #f8fafc; border-radius: 8px;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.35);
        font-size: 12px; line-height: 1.5; white-space: normal;
    }
    .c109-comment-cell:hover .c109-popup { display: block; }
    .c109-popup-title { font-weight: 700; color: #38bdf8; margin-bottom: 6px; border-bottom: 1px solid #334155; padding-bottom: 4px; }
    .c109-popup-item { margin-bottom: 5px; }
    .c109-summary-cell { min-width: 220px; max-width: 340px; font-size: 12px; color: #334155; background: #f8fafc; }
    </style>
    """
    rows_html = []
    for _, row in ranked.iterrows():
        cluster_lbl = html.escape(str(row.get("cluster_label", "")))
        likes = int(row.get("like_count", 0))
        replies_cnt = int(row.get("reply_count", 0))
        pol_ja = html.escape(str(row.get("polarity_ja", "")))
        ratio = html.escape(str(row.get("pos_neg_ratio", "")))
        text_esc = html.escape(str(row.get("text", "")))
        summary_esc = html.escape(str(summary_map.get(str(row.get("cluster_label", "")), "-")))

        top_reps = parse_top_replies(row.get("top_replies"), max_n=3)
        if top_reps:
            badge = f"<span class='c109-reply-badge'>💬 返信{len(top_reps)}件（ホバーで表示）</span>"
            rep_items = "".join(
                f"<div class='c109-popup-item'><b>{i}位</b> (👍{int(r.get('like_count', 0))}) {html.escape(str(r.get('text', '')))}</div>"
                for i, r in enumerate(top_reps, start=1)
            )
            popup_html = f"<div class='c109-popup'><div class='c109-popup-title'>💬 返信上位 {len(top_reps)} 件</div>{rep_items}</div>"
        else:
            badge = ""
            popup_html = (
                "<div class='c109-popup'>"
                "<div class='c109-popup-title'>💬 返信データなし</div>"
                "左サイドバーの「🧪 返信付きサンプルで体験」または「API 直接取得」で返信上位3件がここに表示されます。"
                "</div>"
            )

        rows_html.append(
            f"<tr>"
            f"<td><b>{cluster_lbl}</b></td>"
            f"<td>{likes:,}</td>"
            f"<td>{replies_cnt}</td>"
            f"<td>{pol_ja}<br><span style='font-size:11px;color:#64748b;'>{ratio}</span></td>"
            f"<td class='c109-comment-cell'>{text_esc}{badge}{popup_html}</td>"
            f"<td class='c109-summary-cell'>{summary_esc}</td>"
            f"</tr>"
        )

    table_html = (
        f"{css}<div class='c109-table-wrap'><table class='c109-table'>"
        "<thead><tr>"
        "<th>島ラベル</th><th>いいね</th><th>返信</th><th>文脈分類・比率</th>"
        "<th>コメント本文（カーソルを重ねると返信上位3件を表示）</th>"
        "<th>✨ AI要約（採用中モデル）</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )
    return table_html


# --- コールバック群 ---
def _clear_global_keywords() -> None:
    for k in ("global_kw_1", "global_kw_2", "global_kw_3"):
        st.session_state[k] = ""


def _clear_island_keywords() -> None:
    for k in list(st.session_state.keys()):
        if k.startswith("ikw_"):
            st.session_state[k] = ""
    st.session_state["exp_open_island_kw"] = True


def _reset_all_conditions() -> None:
    _clear_global_keywords()
    for k in list(st.session_state.keys()):
        if k.startswith("ikw_"):
            st.session_state[k] = ""
    st.session_state["cluster_params"] = {
        "min_likes": 0,
        "min_replies": 0,
        "n_clusters": 5,
        "min_sim": 0.05,
    }
    st.session_state["exclude_noise_island"] = False


def _sync_intl_preset() -> None:
    preset = st.session_state.get("sb_intl_preset")
    if preset in MULTILINGUAL_PRESETS:
        st.session_state["sb_intl_text"] = MULTILINGUAL_PRESETS[preset]
    st.session_state["exp_open_intl"] = True


def _clear_persona_chat() -> None:
    st.session_state["persona_chat"] = []
    st.session_state["exp_open_persona"] = True


def _keep_open(flag_key: str) -> None:
    st.session_state[flag_key] = True


def render_fast_path_sidebar() -> None:
    st.sidebar.header("⚡ データ取得・ソース切替")
    selected_mode = st.sidebar.selectbox("分析対象ソース（4種切替）", SOURCE_MODES, key="source_mode_select")
    st.sidebar.caption(f"ℹ️ {SOURCE_GUIDE_TEXT[selected_mode]}")

    default_url = os.getenv(
        "CLOUD_RUN_URL",
        "https://youtube-fast-path-service-643940969500.us-central1.run.app",
    )
    default_yt_key = os.getenv("YOUTUBE_API_KEY", "")
    try:
        if not default_yt_key:
            default_yt_key = str(st.secrets.get("YOUTUBE_API_KEY", ""))
    except Exception:
        pass

    with st.sidebar.expander("⚙️ 開発者・高度な接続設定 (API鍵・URL)", expanded=False):
        service_url = st.text_input("Cloud Run URL (即時解析API住所)", value=default_url, key="dev_cloud_run_url")
        id_token = st.text_input("Bearer トークン (IAM認証鍵・任意)", type="password", key="dev_bearer_token")
        yt_api_key = st.text_input("YouTube Data API v3 キー (任意)", value=default_yt_key, type="password", key="dev_yt_key")

        url_status = "設定済み" if service_url.strip() else "未設定"
        yt_status = "設定済み" if yt_api_key.strip() else "未設定"
        st.caption(f"📡 接続ステータス: Cloud Run `{url_status}` / YouTube API鍵 `{yt_status}`")

        if st.button("MLOps ルーター状態を取得", use_container_width=True, key="btn_mlops_status"):
            headers = {"Authorization": f"Bearer {id_token}"} if id_token.strip() else {}
            try:
                with st.spinner("Cloud Run へ接続中..."):
                    resp = requests.get(f"{service_url.rstrip('/')}/mlops/status", headers=headers, timeout=15)
                if resp.status_code == 200:
                    data = resp.json().get("router", {})
                    st.success(f"Backend: {data.get('backend')} / Pulls: {data.get('total_pulls')}")
                    st.json(data.get("ucb_scores", {}))
                else:
                    st.warning(f"HTTP {resp.status_code}: IAM認証トークン入力で本番連動します。")
            except Exception as e:
                st.error(f"接続エラー: {e}")

    st.session_state["cloud_run_url"] = service_url
    st.session_state["cloud_run_token"] = id_token

    if selected_mode.startswith("YouTube"):
        placeholder = "https://www.youtube.com/@..." if "チャンネル" in selected_mode else "例: ウマ娘 ライブ 演出"
        target_input = st.sidebar.text_input("対象URL または 検索キーワード", placeholder=placeholder, key="yt_target_input")
        has_target = bool(target_input.strip())
        has_yt_key = bool(yt_api_key.strip())

        col_a, col_b = st.sidebar.columns(2)
        with col_a:
            run_cloud = st.button(
                "Cloud Run 実行",
                type="primary",
                use_container_width=True,
                disabled=not has_target,
                help="対象URLまたはキーワードを入力すると押せます",
            )
        with col_b:
            run_direct = st.button(
                "API 直接取得",
                use_container_width=True,
                disabled=not (has_target and has_yt_key),
                help="対象入力＋高度な接続設定に YouTube API キーがあると押せます",
            )
        if not has_target:
            st.sidebar.caption("※ URL またはキーワードを入力すると実行ボタンが有効になります。")

        if run_cloud:
            with st.spinner("Cloud Run Fast Path を実行中..."):
                res_json, msg = call_cloud_run_fast_path(service_url, id_token, selected_mode, target_input)
            if res_json is not None:
                st.session_state["fast_path_result"] = res_json
                st.sidebar.success(msg)
            else:
                st.sidebar.warning(msg)

        if run_direct:
            with st.spinner("YouTube Data API v3 からコメント＆返信を取得中..."):
                df_new, msg = fetch_youtube_comments_with_replies(selected_mode, target_input, yt_api_key)
            if not df_new.empty:
                st.session_state["active_override_df"] = _normalize_cluster_df(df_new)
                st.session_state["active_override_note"] = f"{selected_mode}｜{msg}"
                st.sidebar.success(msg)
                st.rerun()
            else:
                st.sidebar.warning(msg)
    else:
        x_query = st.sidebar.text_input(
            "対象キーワード / アカウント名（ラベル用・任意）",
            placeholder="例: #ウマ娘 または @uma_musu",
            key="x_target_label",
        )
        uploaded = st.sidebar.file_uploader(
            "X 拡張機能抽出ファイル (.json / .jsonl / .csv)",
            type=["json", "jsonl", "csv"],
            key="x_dom_uploader",
        )
        if uploaded is not None:
            df_x, msg = parse_x_dom_upload(uploaded.getvalue(), uploaded.name, f"{selected_mode} {x_query}".strip())
            if not df_x.empty:
                st.session_state["active_override_df"] = _normalize_cluster_df(df_x)
                st.session_state["active_override_note"] = f"{selected_mode}｜{msg}"
                st.sidebar.success(msg)
            else:
                st.sidebar.error(msg)

    if st.sidebar.button("🧪 返信付きサンプルで体験", use_container_width=True, key="btn_load_reply_sample"):
        st.session_state["active_override_df"] = build_sample_dataset_with_replies()
        st.session_state["active_override_note"] = "体験用サンプル（返信上位3件ポップアップ＆実スレッド付き・15件）"
        st.rerun()

    if "active_override_df" in st.session_state:
        if st.sidebar.button("🔄 初期の蓄積実データへ戻す", use_container_width=True):
            del st.session_state["active_override_df"]
            del st.session_state["active_override_note"]
            st.rerun()


def render_sidebar_ai_assistants(df: pd.DataFrame) -> None:
    """左サイドバーへ「ファンペルソナ AI」と「多言語・文化文脈ナビ AI」を常設収納"""
    if "persona_chat" not in st.session_state:
        st.session_state["persona_chat"] = []

    st.sidebar.divider()
    with st.sidebar.expander(
        "💬 ファンペルソナ AI (仮想インタビュー)",
        expanded=bool(st.session_state.get("exp_open_persona", False)),
    ):
        if len(df) == 0:
            st.caption("対象データがありません。")
        else:
            cluster_opts = {
                (df[df["cluster"] == c]["cluster_label"].iloc[0] if "cluster_label" in df.columns else f"島{c}"): int(c)
                for c in sorted(df["cluster"].unique())
            }
            chosen_label = st.selectbox("対象クラスター（島）", list(cluster_opts.keys()), key="persona_island_select")
            model_choice = st.selectbox("使用AIモデル", MODEL_CHOICES, key="persona_model_select")
            chosen_cid = cluster_opts[chosen_label]

            with st.form("persona_chat_form", clear_on_submit=False):
                q = st.text_input("質問を入力", value="一番心が動いたポイントと次回への期待は？")
                submitted = st.form_submit_button(
                    "インタビューを送信",
                    type="primary",
                    use_container_width=True,
                    on_click=_keep_open,
                    args=("exp_open_persona",),
                )
            if submitted and q.strip():
                with st.spinner("ペルソナAIが根拠コメントを参照中..."):
                    res = answer_as_persona(df, chosen_cid, q, model_choice=model_choice)
                st.session_state["persona_chat"].append({"role": "user", "content": f"【{chosen_label}】{q}"})
                st.session_state["persona_chat"].append(
                    {
                        "role": "assistant",
                        "content": f"{res['answer']}\n\n*model: `{res['mode']}` / 根拠: {', '.join(res['citations'])}*",
                    }
                )
                st.rerun()

            if st.session_state["persona_chat"]:
                st.button("🗑️ 会話履歴をクリア", key="btn_clear_persona", use_container_width=True, on_click=_clear_persona_chat)
                latest = st.session_state["persona_chat"][-2:]
                for msg in latest:
                    if msg["role"] == "user":
                        st.markdown(f"**🧑 あなた:** {msg['content']}")
                    else:
                        st.info(msg["content"])
                if len(st.session_state["persona_chat"]) > 2:
                    st.caption(f"（過去のやり取り {len(st.session_state['persona_chat']) // 2 - 1} 往復あり）")

    preset_keys = list(MULTILINGUAL_PRESETS.keys())
    if "sb_intl_text" not in st.session_state:
        st.session_state["sb_intl_text"] = MULTILINGUAL_PRESETS[preset_keys[0]]

    with st.sidebar.expander(
        "🌏 多言語・文化文脈ナビ (海外スラング)",
        expanded=bool(st.session_state.get("exp_open_intl", False)),
    ):
        st.selectbox("プリセット選択", preset_keys, key="sb_intl_preset", on_change=_sync_intl_preset)
        custom_intl = st.text_area("解析対象（英/韓/中など自由入力）", height=70, key="sb_intl_text")
        if custom_intl.strip():
            analyzed = analyze_multilingual_comment(custom_intl)
            st.info(f"**判定言語:** {analyzed['lang_label']}\n\n🌏 {analyzed['cultural_note']}")

        notes = explain_multilingual_context(df)
        if notes:
            st.caption("データ内の海外コメント:")
            for item in notes[:3]:
                st.caption(f"・[{item['lang_label']}] 👍{item['like_count']} {item['original_text'][:40]}")


def render_pulp_inline_section(df: pd.DataFrame) -> None:
    """パネル①：企画用ベスト引用コメント集（PuLP / GA アルゴリズム切替・各島最低1件・記憶学習）"""
    if "portfolio_pref" not in st.session_state:
        st.session_state["portfolio_pref"] = {
            "max_items": max(6, int(df["cluster"].nunique()) if len(df) else 6),
            "max_tokens": 360,
            "div_bonus": 4.0,
            "min_one": True,
            "solver": "PuLP",
            "saved_count": 0,
        }
    pref = st.session_state["portfolio_pref"]
    n_islands = int(df["cluster"].nunique()) if len(df) else 1

    st.caption(
        "会議資料や要約プロンプトにそのまま貼れる代表コメントを予算内で自動選出します。"
        "PuLP（厳密・網羅重視）と GA（高速・多様性重視）を切り替えて結果を選べます（※記憶状態は閲覧セッション中有効）。"
    )

    solver_choice = st.radio(
        "選出に使うアルゴリズムを選択",
        ["🎯 PuLP（厳密・全島網羅重視）", "⚡ GA（遺伝的アルゴリズム・多様性重視）"],
        index=0 if pref.get("solver", "PuLP") == "PuLP" else 1,
        horizontal=True,
        key="opt_solver_choice",
    )
    use_pulp = solver_choice.startswith("🎯")

    c1, c2, c3, c4 = st.columns([1.4, 1.4, 1.4, 1.4])
    with c1:
        max_items = st.slider("選出する代表コメント上限（件数）", max(2, n_islands), 15, max(int(pref["max_items"]), n_islands), key="opt_max_items")
    with c2:
        max_tokens = st.slider("文字数予算上限 (Tokens)", 150, 900, int(pref["max_tokens"]), step=30, key="opt_max_tokens")
    with c3:
        div_bonus = st.slider("話題の多様性重視度", 0.0, 10.0, float(pref["div_bonus"]), step=0.5, key="opt_div_bonus")
    with c4:
        st.write("")
        min_one = st.checkbox(
            "各クラスターから最低1件以上を選出",
            value=bool(pref["min_one"]),
            key="opt_min_one",
            disabled=not use_pulp,
        )

    pulp_res = solve_portfolio_pulp(
        df,
        max_items=max_items,
        max_tokens=max_tokens,
        diversity_bonus=div_bonus,
        min_one_per_cluster=min_one,
    )
    ga_res = solve_portfolio_ga(df, max_items=max_items, max_tokens=max_tokens, diversity_bonus=div_bonus)
    active_res = pulp_res if use_pulp else ga_res
    st.session_state["latest_pulp_selected"] = active_res["selected"]

    if use_pulp and min_one and not pulp_res["min_one_enforced"] and n_islands > 1:
        st.info("※ 文字数予算がタイトなため「各島最低1件」制約を一部自動緩和して最適解を算出しました。")

    mem_l, mem_r = st.columns([3, 1.5])
    with mem_l:
        if pref["saved_count"] > 0:
            st.caption(
                f"🧠 記憶済みの好み設定（学習 {pref['saved_count']} 回）: "
                f"`{pref.get('solver', 'PuLP')}` / 件数 `{pref['max_items']}` / 文字予算 `{pref['max_tokens']}` / 多様性 `{pref['div_bonus']}`"
            )
        else:
            st.caption("💡 良い選出バランスが見つかったら、右のボタンで好みを記憶できます。")
    with mem_r:
        if st.button(
            "👍 この選出バランスを好みに記憶",
            key="btn_save_portfolio_pref",
            type="primary",
            use_container_width=True,
            on_click=_keep_open,
            args=("exp_open_pulp",),
        ):
            st.session_state["portfolio_pref"] = {
                "max_items": max_items,
                "max_tokens": max_tokens,
                "div_bonus": div_bonus,
                "min_one": min_one,
                "solver": "PuLP" if use_pulp else "GA",
                "saved_count": int(pref["saved_count"]) + 1,
            }
            st.success("この選出バランスをあなたの好みとして記憶しました！")
            st.rerun()

    cols = [c for c in ["cluster_label", "like_count", "token_cost", "pos_neg_ratio", "text"] if c in active_res["selected"].columns]
    sel_rename = {
        "cluster_label": "話題の島",
        "like_count": "いいね数",
        "token_cost": "文字コスト",
        "pos_neg_ratio": "ポジネガ比率",
        "text": "代表コメント本文",
    }
    st.dataframe(
        active_res["selected"][cols].rename(columns=sel_rename),
        use_container_width=True,
        hide_index=True,
        column_config={"代表コメント本文": st.column_config.TextColumn(width="large")},
    )

    with st.expander("⚙️ アルゴリズム比較（どちらを選ぶかの判断材料：PuLP vs GA）", expanded=False):
        comp = pd.DataFrame(
            [
                {
                    "手法 (Solver)": "🎯 PuLP (整数線形計画法・厳密解)",
                    "総合価値スコア": pulp_res["objective"],
                    "消費文字コスト / 上限": f"{pulp_res['total_tokens']} / {max_tokens}",
                    "カバー島数": pulp_res["clusters_covered"],
                    "計算時間 (ms)": pulp_res["elapsed_ms"],
                },
                {
                    "手法 (Solver)": "⚡ GA (遺伝的アルゴリズム・近似解)",
                    "総合価値スコア": ga_res["objective"],
                    "消費文字コスト / 上限": f"{ga_res['total_tokens']} / {max_tokens}",
                    "カバー島数": ga_res["clusters_covered"],
                    "計算時間 (ms)": ga_res["elapsed_ms"],
                },
            ]
        )
        st.dataframe(comp, use_container_width=True, hide_index=True)


def render_island_discovery_and_flow_section(df: pd.DataFrame) -> None:
    """パネル②：UCB 注目島推薦 ＋ 島別投稿スタイル比較 ＋ 同一話題の会話の流れ（傾向ワード象徴×各Lv上位3件）"""
    if "island_feedback" not in st.session_state:
        st.session_state["island_feedback"] = {}

    st.markdown("**1. 次に深掘りすべき注目「島」の自動推薦（ベイズ最適化 UCB ＆ クリック学習）**")
    kappa = st.slider(
        "定番の人気トピック重視 (0.2) ⇔ 未確認の穴場トピック重視 (3.0)［探索係数 κ］",
        0.2,
        3.0,
        1.2,
        step=0.2,
        key="ucb_kappa_slider",
    )
    rec_df = recommend_islands_bayesian(df, kappa=kappa, island_feedback=st.session_state["island_feedback"])
    st.dataframe(rec_df.drop(columns=["cluster"], errors="ignore"), use_container_width=True, hide_index=True)

    fb_col1, fb_col2 = st.columns([3, 1])
    cluster_opts = {
        (df[df["cluster"] == c]["cluster_label"].iloc[0] if "cluster_label" in df.columns else f"島{c}"): int(c)
        for c in sorted(df["cluster"].unique())
    }
    with fb_col1:
        fb_label = st.selectbox("深掘りして役に立った「島」を選択（クリック報酬学習）", list(cluster_opts.keys()), key="fb_island_select")
    with fb_col2:
        st.write("")
        if st.button(
            "👍 有用として学習",
            key="btn_island_feedback",
            use_container_width=True,
            on_click=_keep_open,
            args=("exp_open_discover",),
        ):
            cid = cluster_opts[fb_label]
            cur = st.session_state["island_feedback"].get(cid, {"clicks": 0, "reward_sum": 0.0})
            st.session_state["island_feedback"][cid] = {
                "clicks": int(cur["clicks"]) + 1,
                "reward_sum": float(cur["reward_sum"]) + 1.5,
            }
            st.success(f"「{fb_label}」の学習報酬を更新しました（深掘り回数: {st.session_state['island_feedback'][cid]['clicks']}）")
            st.rerun()

    st.divider()
    st.markdown("**2. 島ごとの投稿スタイル ＆ ポジネガ 4 分類比較**")
    styled_df = classify_posting_styles(df)
    if len(styled_df) == 0:
        return

    c_left, c_right = st.columns(2)
    with c_left:
        cross_style = styled_df.groupby(["cluster_label", "posting_style"]).size().reset_index(name="件数")
        fig_style = px.bar(
            cross_style,
            x="cluster_label",
            y="件数",
            color="posting_style",
            barmode="stack",
            title="島ごとの投稿スタイル構成比",
        )
        fig_style.update_layout(xaxis_title="クラスター (話題の島)", yaxis_title="コメント数", height=310)
        st.plotly_chart(fig_style, use_container_width=True)

    with c_right:
        cross_pol = styled_df.groupby(["cluster_label", "polarity_ja"]).size().reset_index(name="件数")
        fig_pol = px.bar(
            cross_pol,
            x="cluster_label",
            y="件数",
            color="polarity_ja",
            barmode="stack",
            title="島ごとの文脈ポジネガ 4 分類構成比",
            color_discrete_map={
                "ポジティブのみ": "#16A34A",
                "ネガティブのみ": "#E63946",
                "両方（混在）": "#F97316",
                "いずれでもない（中立）": "#94A3B8",
            },
        )
        fig_pol.update_layout(xaxis_title="クラスター (話題の島)", yaxis_title="コメント数", height=310)
        st.plotly_chart(fig_pol, use_container_width=True)

    st.divider()
    st.markdown("**3. 🌊 同一話題・同一スレッド内の会話の流れ（傾向ワード象徴 × 各Lvいいね上位3件）**")

    thread_rows = []
    for _, r in styled_df.sort_values("like_count", ascending=False).iterrows():
        reps = parse_top_replies(r.get("top_replies"), max_n=3)
        if reps:
            thread_rows.append((r, reps))
            if len(thread_rows) >= 2:
                break

    if thread_rows:
        st.success("💬 同一投稿に対する実際の返信スレッド（親コメント ➡ 返信の連鎖）を検出しました。")
        for parent_row, reps in thread_rows:
            st.markdown(f"**【親投稿・火種】** `{parent_row['cluster_label']}` (👍{int(parent_row['like_count'])}) {parent_row['text']}")
            for idx_r, rep in enumerate(reps, start=1):
                st.caption(f" ↳ **返信 {idx_r}** (👍{int(rep.get('like_count', 0))}) {rep.get('text', '')}")
        st.divider()

    island_choices = sorted(styled_df["cluster_label"].unique().tolist())
    focus_island = st.selectbox("会話の流れを見る対象の島（同一話題内で追跡）", island_choices, key="flow_focus_island")
    sub_df = styled_df[styled_df["cluster_label"] == focus_island]
    total_n = max(1, len(sub_df))

    lv1 = sub_df[(sub_df["polarity"] == "neutral") & (sub_df["text"].astype(str).str.len() < 40)]
    lv2 = sub_df[sub_df["polarity"] != "neutral"]
    lv3 = sub_df[(sub_df["text"].astype(str).str.len() >= 40) | (sub_df["reply_count"] >= 1)]

    kw1 = extract_stage_keywords(lv1["text"].tolist(), top_n=3)
    kw2 = extract_stage_keywords(lv2["text"].tolist(), top_n=3)
    kw3 = extract_stage_keywords(lv3["text"].tolist(), top_n=3)

    p1 = len(lv1) / total_n * 100.0
    p2 = len(lv2) / total_n * 100.0
    p3 = len(lv3) / total_n * 100.0

    s1, arr1, s2, arr2, s3 = st.columns([3, 0.35, 3, 0.35, 3])
    stages = [
        (s1, "Lv1. 火種・ライト反応", p1, lv1, kw1, 60),
        (s2, "Lv2. 感情の増幅・分岐", p2, lv2, kw2, 80),
        (s3, "Lv3. 具体的考察・議論深化", p3, lv3, kw3, 110),
    ]
    for col, title, pct, sub, kws, clip_len in stages:
        with col:
            st.markdown(f"**{title}**")
            st.metric("この島内での割合", f"{pct:.1f}% ({len(sub)} / {total_n} 件)")
            if kws:
                st.caption(f"🏷️ 傾向ワード: `{'` `'.join(kws)}`")
            top3_stage = select_stage_representative_top3(sub, kws, top_n=3)
            if len(top3_stage) == 0:
                st.caption("（該当コメントなし）")
            for idx_ex, (_, ex) in enumerate(top3_stage.iterrows(), start=1):
                txt = str(ex["text"])
                shown = txt if len(txt) <= clip_len else txt[:clip_len] + "…"
                st.caption(f"**{idx_ex}位** (👍{int(ex['like_count'])}) {shown}")

    with arr1:
        st.markdown("<div style='text-align:center; font-size:24px; padding-top:70px;'>➡</div>", unsafe_allow_html=True)
    with arr2:
        st.markdown("<div style='text-align:center; font-size:24px; padding-top:70px;'>➡</div>", unsafe_allow_html=True)


def render_main_workspace(df: pd.DataFrame, source_note: str, is_real: bool) -> pd.DataFrame:
    if is_real:
        st.success(f"データソース (情報元): {source_note}")
    else:
        st.caption(f"データソース (情報元): {source_note}")

    if "fast_path_result" in st.session_state:
        with st.expander("⚡ 直近の Cloud Run Fast Path (即時解析) レスポンス", expanded=True):
            st.json(st.session_state["fast_path_result"])

    if "cluster_params" not in st.session_state:
        st.session_state["cluster_params"] = {
            "min_likes": 0,
            "min_replies": 0,
            "n_clusters": 5,
            "min_sim": 0.05,
        }
    cp = st.session_state["cluster_params"]

    active_island_kw_keys = [
        k for k in list(st.session_state.keys())
        if k.startswith("ikw_") and str(st.session_state.get(k, "")).strip()
    ]
    has_island_kw = len(active_island_kw_keys) > 0

    hdr_l, hdr_r = st.columns([3.5, 1.3])
    with hdr_l:
        st.markdown("#### 🎛️ 分析条件・クラスター形成の事前調整")
    with hdr_r:
        st.button("🔄 分析条件を初期値にリセット", key="btn_reset_all_cond", use_container_width=True, on_click=_reset_all_conditions)

    if has_island_kw:
        st.caption("🔒 各クラスター（島）ごとの個別キーワードが入力されているため、全体キーワードはロック中です（矛盾防止）。")

    k1, k2, k3, k4, k5 = st.columns([1.4, 1.4, 1.4, 1.2, 0.9])
    with k1:
        g_kw1 = st.text_input("全体キーワード 1", placeholder="例①: ライブ", key="global_kw_1", disabled=has_island_kw)
    with k2:
        g_kw2 = st.text_input("全体キーワード 2", placeholder="例②: 演出", key="global_kw_2", disabled=has_island_kw)
    with k3:
        g_kw3 = st.text_input("全体キーワード 3", placeholder="例③: 声優", key="global_kw_3", disabled=has_island_kw)
    with k4:
        g_mode = st.radio(
            "全体3枠の条件",
            ["AND (すべて含む)", "OR (いずれか含む)"],
            key="global_kw_mode",
            disabled=has_island_kw,
        )
    with k5:
        st.write("")
        st.write("")
        st.button("🧹 クリア", key="btn_clear_global_kw", use_container_width=True, on_click=_clear_global_keywords, disabled=has_island_kw)

    active_global_kws = [] if has_island_kw else [g_kw1, g_kw2, g_kw3]
    has_global_kw = any(k.strip() for k in active_global_kws)
    global_mode_key = "AND" if str(g_mode).startswith("AND") else "OR"

    with st.form("recluster_condition_form"):
        r1c1, r1c2, r1c3, r1c4 = st.columns([1.5, 1.5, 1.5, 1.5])
        with r1c1:
            max_like = int(df["like_count"].max()) if len(df) else 100
            f_min_likes = st.slider("いいね数フィルタ（下限）", 0, max(10, max_like), int(cp["min_likes"]))
        with r1c2:
            max_rep = int(df["reply_count"].max()) if len(df) else 5
            f_min_replies = st.slider("返信数フィルタ（下限）", 0, max(5, max_rep), int(cp["min_replies"]))
        with r1c3:
            f_n_clusters = st.slider("クラスター（島）形成数 (2〜8)", 2, 8, min(8, max(2, int(cp["n_clusters"]))))
        with r1c4:
            f_min_sim = st.slider(
                "コサイン類似度 一律閾値 (0〜1)",
                0.00,
                1.00,
                float(cp["min_sim"]),
                step=0.05,
                help="0〜1 で調整できます。0.8 以上にすると大半が「島-1: 独立・その他」に分離されます。",
            )

        submitted = st.form_submit_button("🔄 この分析条件で再クラスタリングを実行", type="primary", use_container_width=True)
        if submitted:
            st.session_state["cluster_params"] = {
                "min_likes": f_min_likes,
                "min_replies": f_min_replies,
                "n_clusters": f_n_clusters,
                "min_sim": f_min_sim,
            }
            cp = st.session_state["cluster_params"]

    filtered = filter_comments_three_slots(
        df,
        min_likes=int(cp["min_likes"]),
        min_replies=int(cp["min_replies"]),
        keywords=active_global_kws,
        mode=global_mode_key,
    )

    if len(filtered) == 0:
        st.warning("条件に一致するコメントがありません。フィルタ条件を緩めてください。")
        return filtered

    with st.spinner("コメントの島を計算中..."):
        working_df = recluster_with_constraints(
            filtered,
            n_clusters=int(cp["n_clusters"]),
            min_similarity=float(cp["min_sim"]),
        )

    if -1 in set(working_df["cluster"].tolist()):
        exclude_noise = st.checkbox(
            "🧹 島-1（独立・その他）を除外して純粋な話題クラスターだけを表示する",
            key="exclude_noise_island",
        )
        if exclude_noise:
            non_noise = working_df[working_df["cluster"] != -1].copy()
            if len(non_noise) > 0:
                working_df = non_noise

    all_cluster_ids = sorted(working_df["cluster"].unique().tolist())
    per_cluster_kws: dict[int, list[str]] = {}
    active_island_count = len({k.split("_")[1] for k in active_island_kw_keys if len(k.split("_")) >= 2})
    exp_title = (
        f"🔍 各クラスター（島）ごとの個別キーワード絞り込み（現在 {active_island_count} 島で絞り込み中）"
        if active_island_count > 0
        else "🔍 各クラスター（島）ごとの個別キーワード絞り込み（各島上限3つ・AND/OR対応）"
    )
    with st.expander(exp_title, expanded=bool(st.session_state.get("exp_open_island_kw", False))):
        top_l, top_r = st.columns([3.5, 1.3])
        with top_l:
            if has_global_kw:
                st.info("🔒 全体キーワードが入力されているため、各島ごとの個別キーワードはロック中です（矛盾防止）。")
            else:
                st.caption("島ごとにキーワード（例①・例②・例③）を入れると、散布図の島ラベルにも入力語がそのまま反映されます。")
        with top_r:
            st.button(
                "🧹 島別KWをすべてクリア",
                key="btn_clear_island_kw",
                use_container_width=True,
                on_click=_clear_island_keywords,
                disabled=has_global_kw,
            )

        per_island_dfs = []
        for idx_i, cid in enumerate(all_cluster_ids):
            sub_island = working_df[working_df["cluster"] == cid]
            island_name = str(sub_island["cluster_label"].iloc[0])
            ic1, ic2, ic3, ic4 = st.columns([1.4, 1.4, 1.4, 1.1])
            with ic1:
                ik1 = st.text_input(f"{island_name}｜KW1", key=f"ikw_{idx_i}_1", disabled=has_global_kw)
            with ic2:
                ik2 = st.text_input("KW2", key=f"ikw_{idx_i}_2", disabled=has_global_kw)
            with ic3:
                ik3 = st.text_input("KW3", key=f"ikw_{idx_i}_3", disabled=has_global_kw)
            with ic4:
                imode = st.radio("条件", ["AND", "OR"], horizontal=True, key=f"imode_{idx_i}", disabled=has_global_kw)
            if has_global_kw:
                per_island_dfs.append(sub_island)
            else:
                per_cluster_kws[int(cid)] = [ik1, ik2, ik3]
                per_island_dfs.append(filter_comments_three_slots(sub_island, 0, 0, [ik1, ik2, ik3], imode))
        if per_island_dfs:
            working_df = pd.concat(per_island_dfs, ignore_index=True)

    if len(working_df) == 0:
        st.warning("クラスター個別キーワードに一致するコメントがありません。")
        return working_df

    working_df = apply_keyword_island_labels(
        working_df,
        global_keywords=active_global_kws,
        per_cluster_keywords=per_cluster_kws,
    )

    pos_n = int((working_df["polarity"] == "positive").sum())
    neg_n = int((working_df["polarity"] == "negative").sum())
    both_n = int((working_df["polarity"] == "both").sum())
    neu_n = int((working_df["polarity"] == "neutral").sum())
    tot = max(1, len(working_df))

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("表示コメント数", f"{len(working_df):,} 件 ({working_df['cluster'].nunique()}島)")
    m2.metric("ポジティブのみ", f"{pos_n / tot * 100:.1f}% ({pos_n}件)")
    m3.metric("ネガティブのみ", f"{neg_n / tot * 100:.1f}% ({neg_n}件)")
    m4.metric("両方（混在）", f"{both_n / tot * 100:.1f}% ({both_n}件)")
    m5.metric("いずれでもない", f"{neu_n / tot * 100:.1f}% ({neu_n}件)")

    map_mode = st.radio(
        "散布図の2軸表示切替",
        ["🗺️ 話題の近さマップ (UMAP / 言葉が近いほど近くに配置)", "📈 反応マップ (縦軸：いいね数 × 横軸：返信数)"],
        horizontal=True,
        key="scatter_axis_mode",
    )
    plot_df, color_map = _build_island_color_map_with_counts(working_df)
    plot_df["いいね数"] = plot_df["like_count"]
    plot_df["返信数"] = plot_df["reply_count"]
    plot_df["文脈分類"] = plot_df["polarity_ja"]
    plot_df["ポジネガ比率"] = plot_df["pos_neg_ratio"]
    plot_df["本文"] = plot_df["text"].apply(_wrap_hover_text)

    if map_mode.startswith("🗺️"):
        x_label, y_label = describe_umap_axes(plot_df)
        fig = px.scatter(
            plot_df,
            x="umap_x",
            y="umap_y",
            color="island_legend",
            color_discrete_map=color_map,
            size=np.clip(plot_df["like_count"] + 5, 5, 250),
            hover_data={
                "umap_x": False,
                "umap_y": False,
                "island_legend": True,
                "いいね数": True,
                "返信数": True,
                "文脈分類": True,
                "ポジネガ比率": True,
                "本文": True,
            },
            title="コメントの島（UMAP / 話題の近さマップ × いいね数バブル）",
            height=480,
        )
        fig.update_layout(
            xaxis_title=x_label,
            yaxis_title=y_label,
            legend_title_text="クラスター (話題の島・件数)",
        )
    else:
        fig = px.scatter(
            plot_df,
            x="reply_count",
            y="like_count",
            color="island_legend",
            color_discrete_map=color_map,
            size=np.clip(plot_df["like_count"] + 5, 5, 250),
            hover_data={
                "reply_count": False,
                "like_count": False,
                "island_legend": True,
                "いいね数": True,
                "返信数": True,
                "文脈分類": True,
                "ポジネガ比率": True,
                "本文": True,
            },
            title="反応マップ（縦軸：いいね数 × 横軸：返信数）",
            height=480,
        )
        fig.update_layout(
            xaxis_title="返信数 (Replies)",
            yaxis_title="いいね数 (Likes)",
            legend_title_text="クラスター (話題の島・件数)",
        )
    fig.update_traces(marker=dict(line=dict(width=1, color="white"), opacity=0.88))
    st.plotly_chart(fig, use_container_width=True)

    # 上位エンゲージメントコメント（ホバー返信3件ポップアップ ＋ 採用中AI要約列連動）
    _, active_model_name, summary_map = get_active_summary_model_and_map(working_df)
    st.subheader("上位エンゲージメントコメント（各島最低1件保証 ＆ 行クリックで返信上位3件）")
    st.caption(f"✨ AI要約列の適用モデル: `{active_model_name}`（下のパネル3「AI要約モデルの選考」で採用が多いモデルへ自動切替）｜💡 **表の行をクリック／タッチすると、下に返信上位3件が表示されます**")

    polarity_filter = st.radio(
        "文脈の感情分類で絞り込み",
        ["すべて表示", "ポジティブのみ", "ネガティブのみ", "両方（混在）", "いずれでもない（中立）"],
        horizontal=True,
        key="top_polarity_filter",
    )
    ranked_base = working_df.copy()
    if polarity_filter != "すべて表示":
        ranked_base = ranked_base[ranked_base["polarity_ja"] == polarity_filter]
    ranked = select_top_comments_balanced(ranked_base, top_n=15).reset_index(drop=True)

    ranked_view = ranked.copy()
    ranked_view["ai_summary"] = ranked_view["cluster_label"].map(lambda x: summary_map.get(str(x), "-"))
    display_cols = [
        c
        for c in ["cluster_label", "like_count", "reply_count", "polarity_ja", "pos_neg_ratio", "text", "ai_summary"]
        if c in ranked_view.columns
    ]
    rename_map = {
        "cluster_label": "島ラベル",
        "like_count": "いいね数",
        "reply_count": "返信数",
        "polarity_ja": "文脈分類",
        "pos_neg_ratio": "ポジネガ比率 (0〜1)",
        "text": "コメント本文",
        "ai_summary": "✨ AI要約（採用中モデル）",
    }
    table_event = st.dataframe(
        ranked_view[display_cols].rename(columns=rename_map),
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="top_comments_table",
        column_config={
            "コメント本文": st.column_config.TextColumn(width="large"),
            "✨ AI要約（採用中モデル）": st.column_config.TextColumn(width="large"),
        },
    )

    selected_rows = table_event.selection.rows if hasattr(table_event, "selection") and table_event.selection else []
    if selected_rows:
        sel_idx = selected_rows[0]
        if 0 <= sel_idx < len(ranked):
            sel_row = ranked.iloc[sel_idx]
            replies = parse_top_replies(sel_row.get("top_replies"), max_n=3)
            with st.container(border=True):
                st.markdown(f"**💬 選択中のコメント（👍 {int(sel_row['like_count'])} / `{sel_row['cluster_label']}`）**")
                st.write(str(sel_row["text"]))
                if replies:
                    st.markdown(f"**返信上位 {len(replies)} 件:**")
                    for idx_r, rep in enumerate(replies, start=1):
                        st.markdown(f"- **{idx_r}位** (👍 {int(rep.get('like_count', 0))}) {rep.get('text', '')}")
                else:
                    st.caption("※ このコメントには返信データがありません。返信付きの行を選ぶか、左サイドバーの「🧪 返信付きサンプルで体験」でお試しください。")
    else:
        st.caption("👆 返信を見たいコメントの行（左端のチェックボックスまたは行内）をクリック／タッチしてください。")
        # 重複を解消した 3 パネル構成（PDF 要件 100% 維持）
    st.divider()
    with st.expander(
        "📌 1. 企画書・AI要約用「ベスト引用コメント集」自動作成（PuLP / GA 切替・記憶学習）",
        expanded=bool(st.session_state.get("exp_open_pulp", False)),
    ):
        render_pulp_inline_section(working_df)

    with st.expander(
        "🧭 2. 注目島の発見（UCBクリック学習）＆ 島別深掘り（投稿スタイル・会話の流れ）",
        expanded=bool(st.session_state.get("exp_open_discover", False)),
    ):
        render_island_discovery_and_flow_section(working_df)

    with st.expander(
        "🧪 3. AI要約モデルの選考（ブラインド A/Bテスト ＆ メイン表への自動反映）",
        expanded=bool(st.session_state.get("exp_open_ab", False)),
    ):
        render_ab_inline_section(working_df)

    return working_df


def main() -> None:
    if not check_access_gate():
        return

    st.title("📊 C109 YouTube / X Analytics & MLOps Studio (SNS分析・AI運用スタジオ)")
    st.caption("メイン画面 1 枚（島マップ・ホバー返信付きランキング・3統合パネル）＋ 万能サイドバーで全分析が完結")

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