import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from ab_testing_report import render_ab_report_tab, render_sidebar_export_and_guide
from data_sources import (
    SOURCE_MODES,
    call_cloud_run_fast_path,
    fetch_youtube_comments_with_replies,
    parse_x_dom_upload,
)
from nlp_analysis import (
    classify_posting_styles,
    enrich_sentiment_columns,
    parse_top_replies,
    recluster_with_constraints,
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

    rng = np.random.default_rng(42)
    topics = [
        (0, "三冠・レース演出共感", 1.8, 2.2),
        (1, "衣装・ビジュアル（雅）", -2.1, 1.5),
        (2, "ライブ・カメラワーク熱狂", 2.4, -1.7),
        (3, "ガチャ・育成環境議論", -1.9, -2.0),
        (4, "海外勢・多言語リアクション", 0.2, 0.1),
    ]
    samples = {
        0: ["デアリングタクトの三冠演出、何度見ても鳥肌が立つ！", "レース終盤のBGM切り替わりで完全に泣いた"],
        1: ["ヴィルシーナの勝負服の色使いが雅で最高すぎる", "和風モチーフの小物と表情が美しすぎる"],
        2: ["7thイベントの照明とカメラワークが過去最高レベル", "ライブ会場の一体感が映像越しでも伝わってくる"],
        3: ["天井まで回して爆死したけどストーリーだけは良い", "課金圧がきつくて正直ここは改悪で不満"],
        4: ["Uma Musume stage production is honestly next level!", "The choreography and lighting sync gave me chills!"],
    }
    rows = []
    for cid, label, cx, cy in topics:
        for i in range(40):
            rows.append(
                {
                    "comment_id": f"C{cid}_{i:03d}",
                    "cluster": cid,
                    "cluster_label": f"島{cid}: {label}",
                    "umap_x": float(cx + rng.normal(0, 0.65)),
                    "umap_y": float(cy + rng.normal(0, 0.65)),
                    "like_count": int(rng.exponential(scale=45) + 10),
                    "reply_count": int(rng.poisson(lam=1.8 if cid == 3 else 0.8)),
                    "top_replies": "[]",
                    "language": "en" if cid == 4 and i % 2 == 0 else "ja",
                    "text": samples[cid][i % len(samples[cid])],
                }
            )
    return _normalize_cluster_df(pd.DataFrame(rows)), "デモデータ (CSV未配置時の自動フォールバック)", False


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


def render_fast_path_sidebar() -> None:
    st.sidebar.header("⚡ データ取得・ソース切替")
    selected_mode = st.sidebar.selectbox("分析対象ソース（4種切替）", SOURCE_MODES, key="source_mode_select")
    st.sidebar.caption(f"ℹ️ {SOURCE_GUIDE_TEXT[selected_mode]}")

    # 開発者・高度な接続設定は折りたたみへ収納（通常利用時の圧迫感を解消）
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
        if st.button("MLOps ルーター状態を取得", use_container_width=True, key="btn_mlops_status"):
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
            res_json, msg = call_cloud_run_fast_path(service_url, id_token, selected_mode, target_input)
            if res_json is not None:
                st.session_state["fast_path_result"] = res_json
                st.sidebar.success(msg)
            else:
                st.sidebar.warning(msg)

        if run_direct:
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

    if "active_override_df" in st.session_state:
        if st.sidebar.button("🔄 初期の蓄積実データへ戻す", use_container_width=True):
            del st.session_state["active_override_df"]
            del st.session_state["active_override_note"]
            st.rerun()


def render_cluster_style_comparison(df: pd.DataFrame) -> None:
    """メイン画面直下に統合した、クラスター単位の投稿スタイル比較 ＆ ポジネガ構成比"""
    st.divider()
    st.subheader("📊 クラスター（島）単位の投稿スタイル ＆ ポジネガ比較")
    st.caption("「どの島に長文考察が多いか」「どの島に批判・要望が集まっているか」を島単位で横並び比較できます。")

    styled_df = classify_posting_styles(df)
    if len(styled_df) == 0:
        return

    # 島ごとの比較サマリー表
    summary_rows = []
    for label, grp in styled_df.groupby("cluster_label"):
        top_style = grp["posting_style"].mode().iloc[0] if len(grp) else "-"
        summary_rows.append(
            {
                "話題の島 (Cluster)": label,
                "コメント数": len(grp),
                "平均文字数": round(float(grp["text"].astype(str).str.len().mean()), 1),
                "ポジティブ (件)": int((grp["polarity"] == "positive").sum()),
                "ネガティブ (件)": int((grp["polarity"] == "negative").sum()),
                "最多の投稿スタイル": top_style,
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        cross_style = styled_df.groupby(["cluster_label", "posting_style"]).size().reset_index(name="件数")
        fig_style = px.bar(
            cross_style,
            x="cluster_label",
            y="件数",
            color="posting_style",
            barmode="stack",
            title="島ごとの投稿スタイル構成比（文字数・記号・時刻・返信・文脈）",
        )
        fig_style.update_layout(xaxis_title="クラスター (話題の島)", yaxis_title="コメント数", height=340)
        st.plotly_chart(fig_style, use_container_width=True)

    with c_right:
        cross_pol = styled_df.groupby(["cluster_label", "polarity"]).size().reset_index(name="件数")
        pol_map = {"positive": "ポジティブ共感", "neutral": "中立・事実記述", "negative": "ネガティブ共感"}
        cross_pol["文脈極性"] = cross_pol["polarity"].map(pol_map)
        fig_pol = px.bar(
            cross_pol,
            x="cluster_label",
            y="件数",
            color="文脈極性",
            barmode="stack",
            title="島ごとの文脈ポジネガ構成比",
            color_discrete_map={"ポジティブ共感": "#2ca02c", "中立・事実記述": "#7f7f7f", "ネガティブ共感": "#d62728"},
        )
        fig_pol.update_layout(xaxis_title="クラスター (話題の島)", yaxis_title="コメント数", height=340)
        st.plotly_chart(fig_pol, use_container_width=True)

    # PDF 要件の「関与度段階分析」は折りたたみに整理（押し付け感を排除）
    with st.expander("📈 参考：コメント関与度レベル分布（閲覧的短文 → 感情表出 → 具体的考察・議論）", expanded=False):
        has_emotion = int((styled_df["polarity"] != "neutral").sum())
        deep_post = int(((styled_df["text"].astype(str).str.len() >= 40) | (styled_df["reply_count"] >= 1)).sum())
        fig_funnel = go.Figure(
            go.Funnel(
                y=["1. 全収集コメント", "2. 明確な感情表出（ポジ/ネガ）", "3. 具体的考察・議論（40文字以上 or 返信あり）"],
                x=[len(styled_df), has_emotion, deep_post],
                textinfo="value+percent initial",
            )
        )
        fig_funnel.update_layout(height=260, margin=dict(t=20, b=20))
        st.plotly_chart(fig_funnel, use_container_width=True)


def render_island_tab(df: pd.DataFrame, source_note: str, is_real: bool) -> pd.DataFrame:
    if is_real:
        st.success(f"データソース (情報元): {source_note}")
    else:
        st.caption(f"データソース (情報元): {source_note}")

    if "fast_path_result" in st.session_state:
        with st.expander("⚡ 直近の Cloud Run Fast Path (即時解析) レスポンス", expanded=True):
            st.json(st.session_state["fast_path_result"])

    # 適用済みクラスタリング条件の初期化
    if "cluster_params" not in st.session_state:
        st.session_state["cluster_params"] = {
            "min_likes": 0,
            "min_replies": 0,
            "kw1": "",
            "kw2": "",
            "kw3": "",
            "search_mode": "AND",
            "n_clusters": 5,
            "min_sim": 0.05,
        }
    cp = st.session_state["cluster_params"]

    st.markdown("#### 🎛️ 分析条件・クラスター形成の事前調整")
    with st.form("recluster_condition_form"):
        r1c1, r1c2, r1c3, r1c4 = st.columns([1.5, 1.5, 1.5, 1.5])
        with r1c1:
            max_like = int(df["like_count"].max()) if len(df) else 100
            f_min_likes = st.slider("いいね数フィルタ（下限）", 0, max(10, max_like), int(cp["min_likes"]))
        with r1c2:
            max_rep = int(df["reply_count"].max()) if len(df) else 5
            f_min_replies = st.slider("返信数フィルタ（下限）", 0, max(5, max_rep), int(cp["min_replies"]))
        with r1c3:
            f_n_clusters = st.slider("クラスター（島）形成数", 2, 10, int(cp["n_clusters"]))
        with r1c4:
            f_min_sim = st.slider(
                "文脈類似度（コサイン）一律閾値",
                0.00,
                0.60,
                float(cp["min_sim"]),
                step=0.05,
                help="高いほど文脈が強く一致するコメントだけで島を形成し、外れコメントは「島-1: 独立・その他」に分離します。",
            )

        k1, k2, k3, k4 = st.columns([1.5, 1.5, 1.5, 1.2])
        with k1:
            f_kw1 = st.text_input("キーワード 1", value=cp["kw1"], placeholder="例: ライブ")
        with k2:
            f_kw2 = st.text_input("キーワード 2", value=cp["kw2"], placeholder="例: 演出")
        with k3:
            f_kw3 = st.text_input("キーワード 3", value=cp["kw3"], placeholder="例: 声優")
        with k4:
            f_mode = st.radio(
                "3枠の検索条件",
                ["AND (すべて含む)", "OR (いずれか含む)"],
                index=0 if cp["search_mode"] == "AND" else 1,
                horizontal=False,
            )

        submitted = st.form_submit_button("🔄 この分析条件で再クラスタリングを実行", type="primary", use_container_width=True)
        if submitted:
            st.session_state["cluster_params"] = {
                "min_likes": f_min_likes,
                "min_replies": f_min_replies,
                "kw1": f_kw1,
                "kw2": f_kw2,
                "kw3": f_kw3,
                "search_mode": "AND" if f_mode.startswith("AND") else "OR",
                "n_clusters": f_n_clusters,
                "min_sim": f_min_sim,
            }
            cp = st.session_state["cluster_params"]

    filtered = filter_comments_three_slots(
        df,
        min_likes=int(cp["min_likes"]),
        min_replies=int(cp["min_replies"]),
        keywords=[cp["kw1"], cp["kw2"], cp["kw3"]],
        mode=cp["search_mode"],
    )

    if len(filtered) == 0:
        st.warning("条件に一致するコメントがありません。フィルタ条件を緩めて再度「再クラスタリングを実行」を押してください。")
        return filtered

    working_df = recluster_with_constraints(
        filtered,
        n_clusters=int(cp["n_clusters"]),
        min_similarity=float(cp["min_sim"]),
    )

    # 特定クラスターへの追加絞り込み（3枠キーワード結果の島別確認用）
    all_islands = sorted(working_df["cluster_label"].unique().tolist())
    selected_islands = st.multiselect(
        "表示するクラスター（島）を選択（空欄ですべて表示）",
        all_islands,
        default=all_islands,
        key="island_focus_multiselect",
    )
    if selected_islands:
        working_df = working_df[working_df["cluster_label"].isin(selected_islands)].copy()

    pos_df = working_df[working_df["polarity"] == "positive"]
    neg_df = working_df[working_df["polarity"] == "negative"]
    pos_rate = len(pos_df) / max(1, len(working_df)) * 100.0
    neg_rate = len(neg_df) / max(1, len(working_df)) * 100.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("表示コメント数", f"{len(working_df):,} / {len(df):,} 件")
    m2.metric("クラスター（島）数", f"{working_df['cluster'].nunique()} 島")
    m3.metric("ポジティブ共感 (好意・称賛)", f"{pos_rate:.1f}% ({len(pos_df)} 件)")
    m4.metric("ネガティブ共感 (不満・批判)", f"{neg_rate:.1f}% ({len(neg_df)} 件)")

    hover_cols = [c for c in ["like_count", "reply_count", "polarity", "pos_score", "neg_score", "context_similarity", "text"] if c in working_df.columns]
    fig = px.scatter(
        working_df,
        x="umap_x",
        y="umap_y",
        color="cluster_label",
        size=np.clip(working_df["like_count"] + 5, 5, 250),
        hover_data=hover_cols,
        title="コメントの島（UMAP / 次元圧縮マップ × いいね数バブル）",
        height=500,
    )
    fig.update_layout(
        xaxis_title="次元 1 (UMAP_X / 文脈軸1)",
        yaxis_title="次元 2 (UMAP_Y / 文脈軸2)",
        legend_title_text="クラスター (話題の島)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # 上位エンゲージメントコメント（返信上位3件展開付き）
    st.subheader("上位エンゲージメントコメント（高反応ランキング ＆ 返信上位3件）")
    polarity_filter = st.radio(
        "感情極性で絞り込み",
        ["すべて表示", "ポジティブ共感のみ", "ネガティブ共感のみ"],
        horizontal=True,
        key="top_polarity_filter",
    )
    ranked = working_df.copy()
    if polarity_filter == "ポジティブ共感のみ":
        ranked = ranked[ranked["polarity"] == "positive"]
    elif polarity_filter == "ネガティブ共感のみ":
        ranked = ranked[ranked["polarity"] == "negative"]
    ranked = ranked.sort_values("like_count", ascending=False).head(15)

    display_cols = [
        c
        for c in ["cluster_label", "like_count", "reply_count", "polarity", "pos_score", "neg_score", "text"]
        if c in ranked.columns
    ]
    rename_map = {
        "cluster_label": "島ラベル (Cluster)",
        "like_count": "いいね数 (Likes)",
        "reply_count": "返信数 (Replies)",
        "polarity": "文脈判定 (Polarity)",
        "pos_score": "ポジティブ度 (Pos)",
        "neg_score": "ネガティブ度 (Neg)",
        "text": "コメント本文 (Text)",
    }
    st.dataframe(ranked[display_cols].rename(columns=rename_map), use_container_width=True, hide_index=True)

    has_any_replies = False
    for _, row in ranked.iterrows():
        replies = parse_top_replies(row.get("top_replies"), max_n=3)
        if replies:
            has_any_replies = True
            with st.expander(f"💬 返信上位{len(replies)}件を見る｜👍 {int(row['like_count'])} — {str(row['text'])[:50]}..."):
                for idx_r, rep in enumerate(replies, start=1):
                    st.markdown(f"**{idx_r}位** (👍 {int(rep.get('like_count', 0))}) {rep.get('text', '')}")
    if not has_any_replies:
        st.caption("※ 現在のデータセットには返信本文が格納されていません。サイドバーの「API 直接取得」または X 拡張機能ファイル（返信付き）を読み込むと、いいね上位 3 件の返信がここに自動展開されます。")

    # クラスター単位の投稿スタイル比較をメイン画面直下へ統合
    render_cluster_style_comparison(working_df)

    return working_df


def render_opt_persona_tab(df: pd.DataFrame) -> None:
    if "island_feedback" not in st.session_state:
        st.session_state["island_feedback"] = {}
    if "persona_chat" not in st.session_state:
        st.session_state["persona_chat"] = []
    if "portfolio_pref" not in st.session_state:
        st.session_state["portfolio_pref"] = {"max_items": 6, "max_tokens": 320, "div_bonus": 4.0, "saved_count": 0}

    pref = st.session_state["portfolio_pref"]

    st.subheader("1. 企画書・AI要約用「ベスト引用コメント集」自動作成（記憶学習対応）")
    st.caption(
        "会議資料や要約プロンプトにそのまま貼れる代表コメントを予算内で自動選出します。"
        "良い組み合わせが出たら「👍 好みに記憶する」を押すことで、次回以降も同じバランスを即座に再現できます。"
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        max_items = st.slider("選出する代表コメント上限（件数）", 3, 15, int(pref["max_items"]), key="opt_max_items")
    with c2:
        max_tokens = st.slider("AI入力・紙面の文字数予算上限 (Tokens)", 120, 800, int(pref["max_tokens"]), step=20, key="opt_max_tokens")
    with c3:
        div_bonus = st.slider("話題の多様性重視度 (複数島カバー加点)", 0.0, 10.0, float(pref["div_bonus"]), step=0.5, key="opt_div_bonus")

    pulp_res = solve_portfolio_pulp(df, max_items=max_items, max_tokens=max_tokens, diversity_bonus=div_bonus)
    ga_res = solve_portfolio_ga(df, max_items=max_items, max_tokens=max_tokens, diversity_bonus=div_bonus)
    st.session_state["latest_pulp_selected"] = pulp_res["selected"]

    # 記憶学習バー
    mem_l, mem_r = st.columns([3, 1.5])
    with mem_l:
        if pref["saved_count"] > 0:
            st.caption(
                f"🧠 記憶済みの好みバランス（学習 {pref['saved_count']} 回）: "
                f"件数 `{pref['max_items']}` / 文字予算 `{pref['max_tokens']}` / 多様性 `{pref['div_bonus']}`"
            )
        else:
            st.caption("💡 スライダーで理想のバランスを見つけたら、右のボタンで好みを記憶できます。")
    with mem_r:
        if st.button("👍 この選出バランスを好みに記憶", key="btn_save_portfolio_pref", type="primary", use_container_width=True):
            st.session_state["portfolio_pref"] = {
                "max_items": max_items,
                "max_tokens": max_tokens,
                "div_bonus": div_bonus,
                "saved_count": int(pref["saved_count"]) + 1,
            }
            st.success("この選出バランスをあなたの好みとして記憶しました！")
            st.rerun()

    st.markdown("**📌 選出されたベスト引用コメント一覧（PuLP 厳密最適解）**")
    cols = [c for c in ["comment_id", "cluster_label", "like_count", "token_cost", "text"] if c in pulp_res["selected"].columns]
    sel_rename = {
        "comment_id": "コメントID",
        "cluster_label": "話題の島",
        "like_count": "いいね数",
        "token_cost": "文字コスト",
        "text": "代表コメント本文",
    }
    st.dataframe(pulp_res["selected"][cols].rename(columns=sel_rename), use_container_width=True, hide_index=True)

    # 企画資料・チャットAIへそのまま貼れるコピー用テキスト
    copy_lines = [
        f"- [{r.get('cluster_label', '')}] (👍{int(r.get('like_count', 0))}) {r.get('text', '')}"
        for _, r in pulp_res["selected"].iterrows()
    ]
    with st.expander("📋 資料・プロンプト貼付用テキストをコピーする", expanded=False):
        st.code("\n".join(copy_lines), language="markdown")

    with st.expander("⚙️ 計算アルゴリズムの性能検証（PuLP 厳密解 vs 遺伝的アルゴリズム GA 近似解）", expanded=False):
        comp = pd.DataFrame(
            [
                {
                    "手法 (Solver)": "PuLP (整数線形計画法・100%最適解)",
                    "総合価値スコア (目的関数)": pulp_res["objective"],
                    "消費文字コスト / 上限": f"{pulp_res['total_tokens']} / {max_tokens}",
                    "カバー島数": pulp_res["clusters_covered"],
                    "計算時間 (ミリ秒)": pulp_res["elapsed_ms"],
                },
                {
                    "手法 (Solver)": "GA (遺伝的アルゴリズム・大規模向け近似解)",
                    "総合価値スコア (目的関数)": ga_res["objective"],
                    "消費文字コスト / 上限": f"{ga_res['total_tokens']} / {max_tokens}",
                    "カバー島数": ga_res["clusters_covered"],
                    "計算時間 (ミリ秒)": ga_res["elapsed_ms"],
                },
            ]
        )
        st.dataframe(comp, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("2. 次に深掘りすべき注目「島」の自動推薦（ベイズ最適化 UCB ＆ クリック学習）")
    st.caption(
        "「すでに人気の定番トピック（活用）」と「あなたがまだ確認していない穴場トピック（探索）」のバランスを調整し、"
        "「👍 有用として学習」を押すほどあなたの好みに合わせて順位が賢くなります。"
    )
    kappa = st.slider(
        "定番の人気トピック重視 (0.2) ⇔ 未確認の穴場トピック重視 (3.0)［探索係数 κ］",
        0.2,
        3.0,
        1.2,
        step=0.2,
    )
    rec_df = recommend_islands_bayesian(df, kappa=kappa, island_feedback=st.session_state["island_feedback"])
    st.dataframe(rec_df, use_container_width=True, hide_index=True)

    fb_col1, fb_col2 = st.columns([3, 1])
    cluster_opts = {
        (df[df["cluster"] == c]["cluster_label"].iloc[0] if "cluster_label" in df.columns else f"島{c}"): int(c)
        for c in sorted(df["cluster"].unique())
    }
    with fb_col1:
        fb_label = st.selectbox("深掘りして役に立った「島」を選択（クリック報酬学習）", list(cluster_opts.keys()), key="fb_island_select")
    with fb_col2:
        st.write("")
        if st.button("👍 有用として学習", key="btn_island_feedback", use_container_width=True):
            cid = cluster_opts[fb_label]
            cur = st.session_state["island_feedback"].get(cid, {"clicks": 0, "reward_sum": 0.0})
            st.session_state["island_feedback"][cid] = {
                "clicks": int(cur["clicks"]) + 1,
                "reward_sum": float(cur["reward_sum"]) + 1.5,
            }
            st.success(f"「{fb_label}」の学習報酬を更新しました（深掘り回数: {st.session_state['island_feedback'][cid]['clicks']}）")
            st.rerun()

    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.subheader("3. チャット型ファンペルソナ AI (仮想ユーザーインタビュー)")
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            chosen_label = st.selectbox("インタビュー対象のクラスター（島）", list(cluster_opts.keys()), key="persona_island_select")
        with p_col2:
            model_choice = st.selectbox("使用AIモデル（API制限回避・切替）", MODEL_CHOICES, key="persona_model_select")
        chosen_cid = cluster_opts[chosen_label]

        for msg in st.session_state["persona_chat"][-6:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        with st.form("persona_chat_form", clear_on_submit=False):
            q = st.text_input("ペルソナ (仮想ファン代表) への質問", value="この動画やイベントで一番心が動いたポイントと、次回に期待する企画は？")
            submitted = st.form_submit_button("インタビューを送信", type="primary")
        if submitted and q.strip():
            res = answer_as_persona(df, chosen_cid, q, model_choice=model_choice)
            st.session_state["persona_chat"].append({"role": "user", "content": f"【対象: {chosen_label}】{q}"})
            st.session_state["persona_chat"].append(
                {
                    "role": "assistant",
                    "content": f"{res['answer']}\n\n*使用モデル: `{res['mode']}` / 引用根拠 (Citation): {', '.join(res['citations'])}*",
                }
            )
            st.rerun()

    with right:
        st.subheader("4. 多言語・文化文脈ナビゲーション AI (海外スラング解説)")
        preset_key = st.selectbox("海外コメント即時テスト（プリセット選択）", list(MULTILINGUAL_PRESETS.keys()))
        custom_intl = st.text_area("解析対象コメント（英語・韓国語・繁体字など自由入力可）", value=MULTILINGUAL_PRESETS[preset_key], height=75)
        if custom_intl.strip():
            analyzed = analyze_multilingual_comment(custom_intl)
            st.info(f"**判定言語:** {analyzed['lang_label']}（`{analyzed['mode']}`）\n\n🌏 **文化文脈解説:** {analyzed['cultural_note']}")

        st.caption("データセット内の検出コメント:")
        notes = explain_multilingual_context(df)
        if not notes:
            st.caption("（現在の実データは日本語が中心です。上の即時テスト欄で英語・韓国語・繁体字の解析を検証できます）")
        for item in notes:
            st.markdown(f"**[{item['comment_id']}]** ({item['lang_label']}) 👍 {item['like_count']} — *{item['original_text'][:80]}*")
            st.caption(f"🌏 {item['cultural_note']}")


def main() -> None:
    if not check_access_gate():
        return

    st.title("📊 C109 YouTube / X Analytics & MLOps Studio (SNS分析・AI運用スタジオ)")
    st.caption("メイン画面「コメントの島 ＆ クラスター比較」を中心に、4種データ切替・記憶学習・AI深掘り・継続的学習 (CT) を統合")

    render_fast_path_sidebar()

    if "active_override_df" in st.session_state:
        df = st.session_state["active_override_df"]
        source_note = st.session_state.get("active_override_note", "即時取得データ")
        is_real = True
    else:
        df, source_note, is_real = load_cluster_dataset()

    tab1, tab2, tab3 = st.tabs(
        [
            "🏝️ 【メイン】コメントの島 ＆ クラスター比較",
            "🧮 【サブ】企画用ベストコメント抽出 ＆ AI深掘り",
            "🧪 【サブ】AI要約ブラインド A/Bテスト (比較検証)",
        ]
    )

    with tab1:
        active_df = render_island_tab(df, source_note, is_real)
    base_df = active_df if len(active_df) > 0 else df
    with tab2:
        render_opt_persona_tab(base_df)
    with tab3:
        render_ab_report_tab(base_df)

    # 全画面共通のサイドバー常設ツール（出力・保存 ＆ Q&Aボット）
    render_sidebar_export_and_guide(base_df)


if __name__ == "__main__":
    main()