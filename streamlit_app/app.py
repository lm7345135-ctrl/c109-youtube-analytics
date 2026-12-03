import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from optimizers import recommend_islands_bayesian, solve_portfolio_ga, solve_portfolio_pulp
from persona_ai import answer_as_persona, explain_multilingual_context
from ab_testing_report import render_ab_report_tab

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT_DIR / "data" / "outputs"

st.set_page_config(
    page_title="C109 YouTube Analytics & MLOps Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def check_access_gate() -> bool:
    """Streamlit Secrets に APP_PASSWORD が設定されている場合のみ認証ゲートを有効化"""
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


@st.cache_data(ttl=300)
def load_cluster_dataset() -> tuple[pd.DataFrame, str]:
    """Step 3 の UMAP/HDBSCAN 出力 CSV があれば実データを読み込み、なければデモデータを生成"""
    candidates = [
        OUTPUTS_DIR / "nlp" / "clustered_comments.csv",
        OUTPUTS_DIR / "clustered_comments.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            if {"umap_x", "umap_y"}.issubset(df.columns):
                if "cluster" not in df.columns:
                    df["cluster"] = 0
                if "like_count" not in df.columns:
                    df["like_count"] = 0
                if "reply_count" not in df.columns:
                    df["reply_count"] = 0
                if "text" not in df.columns:
                    df["text"] = df.iloc[:, 0].astype(str)
                if "sentiment" not in df.columns:
                    df["sentiment"] = 0.75
                return df, f"実データ読込: {path.relative_to(ROOT_DIR)}"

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
    return pd.DataFrame(rows), "デモデータ（Step 3 出力未配置時の自動フォールバック）"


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


def render_island_tab(df: pd.DataFrame, source_note: str) -> None:
    st.caption(f"データソース: {source_note}")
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
        title="コメントの島（UMAP 2次元マップ × いいね数バブル）",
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
    impressions = max(10000, len(df) * 180)
    comment_rate = len(df) / impressions
    positive_rate = float((df["sentiment"] >= 0.7).mean()) if len(df) else 0.0
    reply_chain_rate = float((df["reply_count"] >= 2).mean()) if len(df) else 0.0
    engagement_score = impressions * comment_rate * positive_rate * (1.0 + reply_chain_rate)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("推定インプレッション", f"{impressions:,}")
    k2.metric("コメント率", f"{comment_rate * 100:.2f}%")
    k3.metric("ポジティブ共感率", f"{positive_rate * 100:.1f}%")
    k4.metric("返信連鎖率（2件以上）", f"{reply_chain_rate * 100:.1f}%")
    k5.metric("総合エンゲージメント指数", f"{engagement_score:.1f}")

    left, right = st.columns(2)
    with left:
        if "fan_segment" in df.columns:
            seg_counts = df["fan_segment"].value_counts().reset_index()
            seg_counts.columns = ["セグメント", "人数"]
        else:
            seg_counts = pd.DataFrame({"セグメント": ["新規ファン", "コアファン", "離脱予備軍"], "人数": [35, 48, 17]})
        fig_seg = px.pie(seg_counts, names="セグメント", values="人数", hole=0.45, title="ファン層セグメント構成比")
        st.plotly_chart(fig_seg, use_container_width=True)

    with right:
        stages = ["1. 初見認知（視聴）", "2. 初コメント投稿", "3. 継続・返信交流", "4. コアファン定着", "5. 離脱予備軍（要フォロー）"]
        values = [impressions, len(df), int(len(df) * 0.62), int(len(df) * 0.48), int(len(df) * 0.17)]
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
    st.subheader("2. ベイズ最適化（UCB 獲得関数）による注目「島」レコメンド")
    kappa = st.slider("探索重視度 κ（高いほど未開拓の島を優先）", 0.2, 3.0, 1.2, step=0.2)
    rec_df = recommend_islands_bayesian(df, kappa=kappa)
    st.dataframe(rec_df, use_container_width=True, hide_index=True)

    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.subheader("3. ファンペルソナ AI「仮想ユーザーインタビュー」")
        cluster_opts = {
            (df[df["cluster"] == c]["cluster_label"].iloc[0] if "cluster_label" in df.columns else f"島{c}"): int(c)
            for c in sorted(df["cluster"].unique())
        }
        chosen_label = st.selectbox("インタビュー対象のクラスター（島）", list(cluster_opts.keys()))
        chosen_cid = cluster_opts[chosen_label]
        q = st.text_input("ペルソナへの質問", value="この動画やイベントで一番心が動いたポイントと、次回に期待する企画は？")
        if st.button("インタビューを実行", type="primary"):
            res = answer_as_persona(df, chosen_cid, q)
            st.success(f"応答モード: `{res['mode']}` / 引用根拠: {', '.join(res['citations'])}")
            st.write(res["answer"])

    with right:
        st.subheader("4. 多言語・文化文脈ナビゲーション")
        notes = explain_multilingual_context(df)
        if not notes:
            st.info("海外コメントが検出されませんでした。")
        for item in notes:
            st.markdown(f"**[{item['comment_id']}]** 👍 {item['like_count']} — *{item['original_text']}*")
            st.caption(f"🌏 文脈解説: {item['cultural_note']}")


def main() -> None:
    if not check_access_gate():
        return

    st.title("📊 C109 YouTube Analytics & MLOps Studio")
    st.caption("Step 4: セキュア分析ダッシュボード・数理最適化・継続的学習（CT）UI層")

    render_fast_path_sidebar()
    df, source_note = load_cluster_dataset()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🏝️ コメントの島（UMAP）",
            "📈 KPI分解 ＆ ジャーニー",
            "🧮 最適化 ＆ ペルソナAI（Phase 4-2）",
            "🧪 A/Bテスト ＆ レポート（Phase 4-3）",
        ]
    )

    with tab1:
        render_island_tab(df, source_note)
    with tab2:
        render_kpi_journey_tab(df)
    with tab3:
        render_opt_persona_tab(df)
    with tab4:
        render_ab_report_tab(df)

if __name__ == "__main__":
    main()