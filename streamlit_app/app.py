import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from ab_testing_report import render_ab_report_tab
from optimizers import recommend_islands_bayesian, solve_portfolio_ga, solve_portfolio_pulp
from persona_ai import (
    MULTILINGUAL_PRESETS,
    analyze_multilingual_comment,
    answer_as_persona,
    explain_multilingual_context,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT_DIR / "data" / "outputs"

st.set_page_config(
    page_title="C109 YouTube Analytics & MLOps Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _has_google_oauth_config() -> bool:
    """Streamlit Secrets に [auth.google] 設定が存在するか確認"""
    try:
        auth_cfg = st.secrets.get("auth", {})
        if isinstance(auth_cfg, dict) or hasattr(auth_cfg, "get"):
            google_cfg = auth_cfg.get("google", {})
            return bool(google_cfg.get("client_id")) and bool(google_cfg.get("client_secret"))
    except Exception:
        return False
    return False


def check_access_gate() -> bool:
    """
    2段階セキュア認証ゲート:
    1. Secrets に [auth.google] がある場合 → Streamlit 標準 OIDC (st.login("google"))
    2. Secrets / 環境変数に APP_PASSWORD がある場合 → パスワード認証ゲート
    3. いずれも未設定の場合 → ポートフォリオ公開モードでそのまま許可
    """
    if _has_google_oauth_config() and hasattr(st, "login") and hasattr(st, "user"):
        is_logged_in = getattr(st.user, "is_logged_in", False)
        if not is_logged_in:
            st.title("🔒 C109 Analytics Studio - Google OAuth 認証")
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

    st.title("🔒 C109 Analytics Studio - 認証")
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
    if "cluster" not in out.columns:
        out["cluster"] = 0
    if "like_count" not in out.columns:
        out["like_count"] = 0
    if "reply_count" not in out.columns:
        out["reply_count"] = 0
    if "text" not in out.columns:
        for col in ["comment_text", "text_display", "body"]:
            if col in out.columns:
                out["text"] = out[col].astype(str)
                break
        else:
            out["text"] = out.iloc[:, 0].astype(str)
    if "sentiment" not in out.columns:
        out["sentiment"] = 0.75
    if "cluster_label" not in out.columns:
        out["cluster_label"] = out["cluster"].apply(lambda c: f"島{c}")
    return out


@st.cache_data(ttl=300)
def load_cluster_dataset() -> tuple[pd.DataFrame, str, bool]:
    """Step 3 の実データ CSV（リポジトリ内 / 出力フォルダ / 外部URL）を優先読込"""
    candidates = [
        APP_DIR / "data" / "clustered_comments.csv",
        OUTPUTS_DIR / "nlp" / "clustered_comments.csv",
        OUTPUTS_DIR / "clustered_comments.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            if {"umap_x", "umap_y"}.issubset(df.columns):
                return _normalize_cluster_df(df), f"実データ読込: {path.relative_to(ROOT_DIR)}", True

    data_url = os.getenv("CLUSTER_DATA_URL", "").strip()
    if not data_url:
        try:
            data_url = str(st.secrets.get("CLUSTER_DATA_URL", "")).strip()
        except Exception:
            data_url = ""
    if data_url:
        try:
            df = pd.read_csv(data_url)
            if {"umap_x", "umap_y"}.issubset(df.columns):
                return _normalize_cluster_df(df), f"実データ読込（Remote）: {data_url}", True
        except Exception:
            pass

    rng = np.random.default_rng(42)
    topics = [
        (0, "三冠・レース演出共感", 1.8, 2.2, 0.88),
        (1, "衣装・ビジュアル（雅）", -2.1, 1.5, 0.84),
        (2, "ライブ・カメラワーク熱狂", 2.4, -1.7, 0.91),
        (3, "ガチャ・育成環境議論", -1.9, -2.0, 0.56),
        (4, "海外勢・多言語リアクション", 0.2, 0.1, 0.82),
    ]
    samples = {
        0: [
            "デアリングタクトの三冠演出、何度見ても鳥肌が立つ",
            "ミホノブルボンの逃げ切りシーンが神がかっていた",
            "レース終盤のBGM切り替わりで完全に泣いた",
        ],
        1: [
            "ヴィルシーナの勝負服の色使いが雅で最高すぎる",
            "和風モチーフの小物と表情の繊細さが好みど真ん中",
            "ラッキーライラックのイラスト演出が美しすぎる",
        ],
        2: [
            "7thイベントの照明とカメラワークが過去最高レベル",
            "ライブ会場の一体感が映像越しでも伝わってくる",
            "コールの一体感で何回もアーカイブを見返している",
        ],
        3: [
            "天井まで回したけど性能とストーリー両方で満足",
            "チャンミ環境での固有スキル発動条件が議論になりそう",
            "サポカ編成の自由度が上がって育成が楽しくなった",
        ],
        4: [
            "Uma Musume stage production is honestly next level!",
            "海外勢だけど日本語コメントの熱量と一緒に楽しめて最高",
            "The choreography and lighting sync gave me chills!",
        ],
    }
    rows = []
    for cid, label, cx, cy, base_sent in topics:
        for i in range(40):
            rows.append(
                {
                    "comment_id": f"C{cid}_{i:03d}",
                    "cluster": cid,
                    "cluster_label": f"島{cid}: {label}",
                    "umap_x": float(cx + rng.normal(0, 0.65)),
                    "umap_y": float(cy + rng.normal(0, 0.65)),
                    "like_count": int(rng.exponential(scale=45) + (15 if cid in (0, 2) else 5)),
                    "reply_count": int(rng.poisson(lam=2.2 if cid == 3 else 1.1)),
                    "sentiment": float(np.clip(base_sent + rng.normal(0, 0.1), 0.05, 0.99)),
                    "language": "en" if cid == 4 and i % 2 == 0 else "ja",
                    "text": samples[cid][i % len(samples[cid])],
                    "fan_segment": rng.choice(["新規ファン", "コアファン", "離脱予備軍"], p=[0.35, 0.48, 0.17]),
                }
            )
    return pd.DataFrame(rows), "デモデータ（streamlit_app/data/clustered_comments.csv 配置で実データへ自動切替）", False


def filter_comments(df: pd.DataFrame, min_likes: int, query: str, mode: str) -> pd.DataFrame:
    filtered = df[df["like_count"] >= min_likes].copy()
    if query.strip():
        terms = [t.strip() for t in query.split() if t.strip()]
        if terms:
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


def render_island_tab(df: pd.DataFrame, source_note: str, is_real: bool) -> None:
    if is_real:
        st.success(f"データソース: {source_note}")
    else:
        st.caption(f"データソース: {source_note}")

    if "fast_path_result" in st.session_state:
        with st.expander("⚡ 直近の Cloud Run Fast Path 即時解析レスポンス", expanded=True):
            st.json(st.session_state["fast_path_result"])

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        max_like = int(df["like_count"].max()) if len(df) else 100
        min_likes = st.slider("いいね数フィルタ（下限）", 0, max(10, max_like), 0)
    with c2:
        keyword = st.text_input("キーワード検索（スペース区切り）", placeholder="例: ライブ 演出")
    with c3:
        search_mode = st.radio("検索条件", ["AND", "OR"], horizontal=True)

    filtered = filter_comments(df, min_likes, keyword, search_mode)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("表示コメント数", f"{len(filtered):,} / {len(df):,}")
    m2.metric("クラスター（島）数", f"{filtered['cluster'].nunique() if len(filtered) else 0}")
    m3.metric("平均いいね数", f"{filtered['like_count'].mean():.1f}" if len(filtered) else "0.0")
    m4.metric("ポジティブ共感率", f"{(filtered['sentiment'] >= 0.7).mean() * 100:.1f}%" if len(filtered) else "0.0%")

    if len(filtered) == 0:
        st.warning("条件に一致するコメントがありません。フィルタを緩めてください。")
        return

    color_col = "cluster_label" if "cluster_label" in filtered.columns else "cluster"
    fig = px.scatter(
        filtered,
        x="umap_x",
        y="umap_y",
        color=color_col,
        size=np.clip(filtered["like_count"] + 5, 5, 250),
        hover_data=["like_count", "reply_count", "sentiment", "text"],
        title="コメントの島（UMAP / 2次元マップ × いいね数バブル）",
        height=520,
    )
    fig.update_layout(legend_title_text="クラスター")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("上位エンゲージメントコメント")
    display_cols = [c for c in ["cluster_label", "like_count", "reply_count", "sentiment", "text"] if c in filtered.columns]
    st.dataframe(
        filtered.sort_values("like_count", ascending=False)[display_cols].head(20),
        use_container_width=True,
        hide_index=True,
    )


def render_kpi_journey_tab(df: pd.DataFrame) -> None:
    st.subheader("KPIツリー分解：エンゲージメント総量モデル")
    total_likes = int(df["like_count"].sum()) if len(df) else 0
    est_impressions = max(10000, len(df) * 150 + total_likes * 5)
    comment_rate = len(df) / est_impressions
    positive_rate = float((df["sentiment"] >= 0.7).mean()) if len(df) else 0.0
    reply_chain_rate = float((df["reply_count"] >= 2).mean()) if len(df) else 0.0
    engagement_score = est_impressions * comment_rate * positive_rate * (1.0 + reply_chain_rate)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("推定インプレッション", f"{est_impressions:,}")
    k2.metric("コメント率（対推定）", f"{comment_rate * 100:.2f}%")
    k3.metric("ポジティブ共感率（実測）", f"{positive_rate * 100:.1f}%")
    k4.metric("返信連鎖率（実測・2件+）", f"{reply_chain_rate * 100:.1f}%")
    k5.metric("総合エンゲージメント指数", f"{engagement_score:.1f}")

    active_repliers = int((df["reply_count"] >= 1).sum())
    core_fans = int(((df["like_count"] >= df["like_count"].median()) & (df["sentiment"] >= 0.7)).sum()) if len(df) else 0
    churn_risk = int((df["sentiment"] < 0.6).sum())
    new_fans = max(0, len(df) - core_fans - churn_risk)

    left, right = st.columns(2)
    with left:
        seg_counts = pd.DataFrame(
            {"セグメント": ["コアファン（高共感・高反応）", "新規・一般ファン", "離脱予備軍（低共感）"], "人数": [core_fans, new_fans, churn_risk]}
        )
        fig_seg = px.pie(seg_counts, names="セグメント", values="人数", hole=0.45, title="データ駆動ファン層セグメント構成比")
        st.plotly_chart(fig_seg, use_container_width=True)

    with right:
        stages = ["1. 推定視聴（インプレッション）", "2. コメント投稿（実測）", "3. 返信交流あり（実測）", "4. コアファン定着（実測）", "5. 離脱予備軍（要フォロー）"]
        values = [est_impressions, len(df), active_repliers, core_fans, churn_risk]
        fig_funnel = go.Figure(go.Funnel(y=stages, x=values, textinfo="value+percent initial"))
        fig_funnel.update_layout(title="カスタマージャーニー・ファネル可視化")
        st.plotly_chart(fig_funnel, use_container_width=True)


def render_fast_path_sidebar() -> None:
    st.sidebar.header("⚡ Fast Path 即時解析（Cloud Run）")
    default_url = os.getenv(
        "CLOUD_RUN_URL",
        "https://youtube-fast-path-service-643940969500.us-central1.run.app",
    )
    service_url = st.sidebar.text_input("Cloud Run URL", value=default_url)
    id_token = st.sidebar.text_input("Bearer トークン（IAM認証時・任意）", type="password")
    st.session_state["cloud_run_url"] = service_url
    st.session_state["cloud_run_token"] = id_token

    video_url = st.sidebar.text_input("YouTube 動画 URL / ID（即時解析）", placeholder="https://www.youtube.com/watch?v=...")
    if st.sidebar.button("Fast Path 即時解析を実行", type="primary"):
        if not video_url.strip():
            st.sidebar.warning("動画 URL または ID を入力してください。")
        else:
            headers = {"Authorization": f"Bearer {id_token}"} if id_token.strip() else {}
            try:
                resp = requests.post(
                    f"{service_url.rstrip('/')}/analyze",
                    headers=headers,
                    json={"video_url": video_url.strip(), "max_results": 20},
                    timeout=20,
                )
                if resp.status_code == 404:
                    resp = requests.get(
                        f"{service_url.rstrip('/')}/",
                        headers=headers,
                        params={"video_url": video_url.strip()},
                        timeout=20,
                    )
                if resp.status_code == 200:
                    st.session_state["fast_path_result"] = resp.json()
                    st.sidebar.success("Fast Path 即時解析が完了しました（Tab 1 上部に表示）。")
                else:
                    st.sidebar.warning(f"HTTP {resp.status_code}: IAM認証トークンが必要な場合は入力してください。")
            except Exception as e:
                st.sidebar.error(f"Fast Path 接続エラー: {e}")

    st.sidebar.divider()
    if st.sidebar.button("MLOps ルーター状態を取得"):
        headers = {"Authorization": f"Bearer {id_token}"} if id_token.strip() else {}
        try:
            resp = requests.get(f"{service_url.rstrip('/')}/mlops/status", headers=headers, timeout=15)
            if resp.status_code == 200:
                data = resp.json().get("router", {})
                st.sidebar.success(f"Backend: {data.get('backend')} / Pulls: {data.get('total_pulls')}")
                st.sidebar.json(data.get("ucb_scores", {}))
            else:
                st.sidebar.warning(f"HTTP {resp.status_code}: IAM認証トークンが必要な場合は入力してください。")
        except Exception as e:
            st.sidebar.error(f"接続エラー: {e}")


def render_opt_persona_tab(df: pd.DataFrame) -> None:
    if "island_feedback" not in st.session_state:
        st.session_state["island_feedback"] = {}
    if "persona_chat" not in st.session_state:
        st.session_state["persona_chat"] = []

    st.subheader("1. 数理最適化（PuLP）vs 遺伝的アルゴリズム（GA）代表コメント抽出")
    c1, c2, c3 = st.columns(3)
    with c1:
        max_items = st.slider("表示枠上限（件数）", 3, 15, 6)
    with c2:
        max_tokens = st.slider("LLM トークン予算上限", 120, 800, 320, step=20)
    with c3:
        div_bonus = st.slider("トピック多様性ボーナス", 0.0, 10.0, 4.0, step=0.5)

    pulp_res = solve_portfolio_pulp(df, max_items=max_items, max_tokens=max_tokens, diversity_bonus=div_bonus)
    ga_res = solve_portfolio_ga(df, max_items=max_items, max_tokens=max_tokens, diversity_bonus=div_bonus)

    comp = pd.DataFrame(
        [
            {
                "手法": pulp_res["solver"],
                "目的関数スコア": pulp_res["objective"],
                "消費トークン": f"{pulp_res['total_tokens']} / {max_tokens}",
                "カバー島数": pulp_res["clusters_covered"],
                "計算時間(ms)": pulp_res["elapsed_ms"],
            },
            {
                "手法": ga_res["solver"],
                "目的関数スコア": ga_res["objective"],
                "消費トークン": f"{ga_res['total_tokens']} / {max_tokens}",
                "カバー島数": ga_res["clusters_covered"],
                "計算時間(ms)": ga_res["elapsed_ms"],
            },
        ]
    )
    st.dataframe(comp, use_container_width=True, hide_index=True)

    with st.expander("抽出された最適ポートフォリオ（PuLP 厳密解）を見る", expanded=False):
        cols = [c for c in ["comment_id", "cluster_label", "like_count", "token_cost", "text"] if c in pulp_res["selected"].columns]
        st.dataframe(pulp_res["selected"][cols], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("2. ベイズ最適化（UCB 獲得関数）による注目「島」レコメンド ＆ クリック学習")
    kappa = st.slider("探索重視度 κ（高いほど未開拓の島を優先）", 0.2, 3.0, 1.2, step=0.2)
    rec_df = recommend_islands_bayesian(df, kappa=kappa, island_feedback=st.session_state["island_feedback"])
    st.dataframe(rec_df, use_container_width=True, hide_index=True)

    fb_col1, fb_col2 = st.columns([3, 1])
    cluster_opts = {
        (df[df["cluster"] == c]["cluster_label"].iloc[0] if "cluster_label" in df.columns else f"島{c}"): int(c)
        for c in sorted(df["cluster"].unique())
    }
    with fb_col1:
        fb_label = st.selectbox("深掘りして有用だった「島」を選択（UCB 報酬フィードバック）", list(cluster_opts.keys()), key="fb_island_select")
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
        st.subheader("3. チャット型ファンペルソナ AI「仮想ユーザーインタビュー」")
        chosen_label = st.selectbox("インタビュー対象のクラスター（島）", list(cluster_opts.keys()), key="persona_island_select")
        chosen_cid = cluster_opts[chosen_label]

        for msg in st.session_state["persona_chat"][-6:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        with st.form("persona_chat_form", clear_on_submit=False):
            q = st.text_input("ペルソナへの質問", value="この動画やイベントで一番心が動いたポイントと、次回に期待する企画は？")
            submitted = st.form_submit_button("インタビューを送信", type="primary")
        if submitted and q.strip():
            res = answer_as_persona(df, chosen_cid, q)
            st.session_state["persona_chat"].append({"role": "user", "content": f"【対象: {chosen_label}】{q}"})
            st.session_state["persona_chat"].append(
                {
                    "role": "assistant",
                    "content": f"{res['answer']}\n\n*応答モード: `{res['mode']}` / 引用根拠: {', '.join(res['citations'])}*",
                }
            )
            st.rerun()

    with right:
        st.subheader("4. 多言語・文化文脈ナビゲーション AI")
        preset_key = st.selectbox("海外コメント即時テスト（プリセット選択）", list(MULTILINGUAL_PRESETS.keys()))
        custom_intl = st.text_area("解析対象コメント（英語・韓国語・繁体字など自由入力可）", value=MULTILINGUAL_PRESETS[preset_key], height=75)
        if custom_intl.strip():
            analyzed = analyze_multilingual_comment(custom_intl)
            st.info(f"**判定言語:** {analyzed['lang_label']}（`{analyzed['mode']}`）\n\n🌏 **文化文脈解説:** {analyzed['cultural_note']}")

        st.caption("データセット内の検出コメント:")
        notes = explain_multilingual_context(df)
        if not notes:
            st.caption("（現在の実データ211件は日本語が中心です。上の即時テスト欄で英語・韓国語・繁体字の解析を検証できます）")
        for item in notes:
            st.markdown(f"**[{item['comment_id']}]** ({item['lang_label']}) 👍 {item['like_count']} — *{item['original_text'][:80]}*")
            st.caption(f"🌏 {item['cultural_note']}")


def main() -> None:
    if not check_access_gate():
        return

    st.title("📊 C109 YouTube Analytics & MLOps Studio")
    st.caption("Step 4: セキュア分析ダッシュボード・数理最適化・継続的学習（CT）UI層")

    render_fast_path_sidebar()
    df, source_note, is_real = load_cluster_dataset()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🏝️ コメントの島（UMAP）",
            "📈 KPI分解 ＆ ジャーニー",
            "🧮 最適化 ＆ ペルソナAI",
            "🧪 A/Bテスト ＆ レポート",
        ]
    )

    with tab1:
        render_island_tab(df, source_note, is_real)
    with tab2:
        render_kpi_journey_tab(df)
    with tab3:
        render_opt_persona_tab(df)
    with tab4:
        render_ab_report_tab(df)


if __name__ == "__main__":
    main()