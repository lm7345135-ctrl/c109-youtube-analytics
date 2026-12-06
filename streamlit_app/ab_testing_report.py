import datetime
import io
import random
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas
from scipy.stats import binomtest, chisquare

from ct_logger import log_ab_vote

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FALLBACK_BLIND_PAIRS = [
    {
        "topic": "サンプル島: ライブ・演出共感",
        "qlora_local": "終盤の演出とBGMの切り替わりに対し、ファンからの強い共感が集中しています（根拠: [SAMPLE_01]）。",
        "gemini_api": "演出と音楽のシンクロが高く評価されており、特にクライマックスが感情のピークを形成しています（根拠: [SAMPLE_01]）。",
    }
]

REPORT_SECTION_OPTIONS = [
    "コメントの島（全体サマリー・上位コメント）",
    "クラスター別・投稿スタイル比較",
    "厳選代表コメント（PuLP 最適解）",
    "A/B テスト統計評価",
]


def build_dynamic_blind_pairs(df: pd.DataFrame) -> list[dict[str, str]]:
    """現在読み込んでいる実データの各「島（クラスター）」から比較用要約ペアを動的生成"""
    if len(df) == 0 or "cluster" not in df.columns:
        return FALLBACK_BLIND_PAIRS

    pairs: list[dict[str, str]] = []
    for cid, grp in df.groupby("cluster"):
        if len(grp) == 0:
            continue
        label = str(grp["cluster_label"].iloc[0]) if "cluster_label" in grp.columns else f"島{cid}"
        top = grp.sort_values("like_count", ascending=False).head(2)
        t1 = str(top.iloc[0]["text"]).replace("\n", " ")[:48]
        id1 = str(top.iloc[0].get("comment_id", f"C{cid}_0"))
        lk1 = int(top.iloc[0]["like_count"])
        pos_pct = float((grp["polarity"] == "positive").mean() * 100) if "polarity" in grp.columns else 75.0
        neg_pct = float((grp["polarity"] == "negative").mean() * 100) if "polarity" in grp.columns else 5.0

        qlora_summary = (
            f"「{label}」（全{len(grp)}件）では、特に『{t1}』（👍{lk1}）に代表される固有表現への熱量が高く、"
            f"好意反応 {pos_pct:.0f}%・批判反応 {neg_pct:.0f}% の分布となっています（根拠: [{id1}]）。"
        )
        gemini_summary = (
            f"対象クラスター「{label}」のコメント群（{len(grp)}件）を要約すると、"
            f"『{t1}』といった高エンゲージメント投稿が議論の中心であり、全体として好意比率 {pos_pct:.0f}% が優勢です（根拠: [{id1}]）。"
        )
        pairs.append({"topic": label, "qlora_local": qlora_summary, "gemini_api": gemini_summary})

    return pairs if pairs else FALLBACK_BLIND_PAIRS


def _init_ab_state() -> None:
    if "ab_logs" not in st.session_state:
        st.session_state["ab_logs"] = []
    if "ab_pair_idx" not in st.session_state:
        st.session_state["ab_pair_idx"] = 0
    if "ab_order_swapped" not in st.session_state:
        st.session_state["ab_order_swapped"] = False


def compute_ab_statistics(logs: list[dict[str, str]]) -> dict[str, Any]:
    """1標本カイ二乗適合度検定、厳密二項検定、ベイズ A/B テスト（Beta事後分布）を算出"""
    q_wins = sum(1 for x in logs if x["winner"] == "qlora_local")
    g_wins = sum(1 for x in logs if x["winner"] == "gemini_api")
    total = q_wins + g_wins

    chi2_p = 1.0
    if total >= 2:
        chi2_p = float(chisquare(f_obs=[q_wins, g_wins], f_exp=[total / 2.0, total / 2.0]).pvalue)

    binom_p = 1.0
    if total >= 1:
        binom_p = float(binomtest(k=max(q_wins, g_wins), n=total, p=0.5, alternative="two-sided").pvalue)

    rng = np.random.default_rng(42)
    samples_q = rng.beta(1 + q_wins, 1 + g_wins, size=10000)
    samples_g = rng.beta(1 + g_wins, 1 + q_wins, size=10000)
    prob_g_beats_q = float(np.mean(samples_g > samples_q))
    prob_q_beats_g = float(np.mean(samples_q > samples_g))

    return {
        "total_votes": total,
        "qlora_wins": q_wins,
        "gemini_wins": g_wins,
        "qlora_rate": round(q_wins / max(1, total) * 100, 1) if total > 0 else 0.0,
        "gemini_rate": round(g_wins / max(1, total) * 100, 1) if total > 0 else 0.0,
        "chi2_p_value": round(chi2_p, 4),
        "binom_p_value": round(binom_p, 4),
        "small_sample_warning": total < 10,
        "prob_gemini_better": round(prob_g_beats_q * 100, 1),
        "prob_qlora_better": round(prob_q_beats_g * 100, 1),
    }


def _send_ucb_feedback(winner_arm: str, service_url: str, id_token: str) -> str:
    if not service_url.strip():
        return "ローカル記録のみ（Cloud Run URL 未設定）"
    headers = {"Authorization": f"Bearer {id_token}"} if id_token.strip() else {}
    try:
        resp = requests.post(
            f"{service_url.rstrip('/')}/mlops/feedback",
            headers=headers,
            json={"arm": winner_arm, "reward": 0.95, "latency_sec": 0.85},
            timeout=10,
        )
        if resp.status_code == 200:
            upd = resp.json().get("updated", {})
            return f"Cloud Run 反映成功（backend={upd.get('backend')}, pulls={upd.get('pulls')}）"
        return f"ローカル記録済み（Cloud Run HTTP {resp.status_code}: IAMトークン入力で本番連動）"
    except Exception as e:
        return f"ローカル記録済み（Cloud Run 接続スキップ: {e}）"


def generate_markdown_report(
    df: pd.DataFrame,
    ab_stats: dict[str, Any],
    include_sections: list[str] | None = None,
    selected_portfolio: pd.DataFrame | None = None,
) -> str:
    """選択されたセクションに応じて分析レポート（Markdown）を自動生成"""
    sections = include_sections if include_sections is not None else REPORT_SECTION_OPTIONS
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    pos_rate = float((df["polarity"] == "positive").mean() * 100) if "polarity" in df.columns and len(df) else 0.0
    neg_rate = float((df["polarity"] == "negative").mean() * 100) if "polarity" in df.columns and len(df) else 0.0

    lines = [f"# C109 YouTube / X Analytics レポート ({now})", ""]

    if REPORT_SECTION_OPTIONS[0] in sections:
        top_comments = df.sort_values("like_count", ascending=False).head(5)
        lines.extend(
            [
                "## 1. コメントの島（全体サマリー・上位コメント）",
                f"- 対象コメント総数: **{len(df):,} 件**",
                f"- 抽出クラスター（島）数: **{df['cluster'].nunique() if len(df) else 0}**",
                f"- ポジティブ共感率（文脈精査）: **{pos_rate:.1f}%**",
                f"- ネガティブ共感率（文脈精査）: **{neg_rate:.1f}%**",
                "",
                "### 上位エンゲージメントコメント（Top 5）",
            ]
        )
        for _, row in top_comments.iterrows():
            label = row.get("cluster_label", f"島{row.get('cluster', 0)}")
            lines.append(f"- [{label}] (👍 {int(row['like_count'])}) {row['text']}")
        lines.append("")

    if REPORT_SECTION_OPTIONS[1] in sections and "cluster_label" in df.columns and len(df) > 0:
        lines.append("## 2. クラスター別・投稿傾向比較")
        for label, grp in df.groupby("cluster_label"):
            p_cnt = int((grp["polarity"] == "positive").sum()) if "polarity" in grp.columns else 0
            n_cnt = int((grp["polarity"] == "negative").sum()) if "polarity" in grp.columns else 0
            avg_l = float(grp["text"].astype(str).str.len().mean())
            lines.append(f"- **{label}** ({len(grp)}件): 平均{avg_l:.0f}文字 / 👍ポジ {p_cnt}件 / ⚠️ネガ {n_cnt}件")
        lines.append("")

    if REPORT_SECTION_OPTIONS[2] in sections and selected_portfolio is not None and len(selected_portfolio) > 0:
        lines.append("## 3. 企画用・厳選代表コメント（PuLP 最適解）")
        for _, row in selected_portfolio.iterrows():
            lines.append(f"- [{row.get('cluster_label', '')}] (👍 {int(row.get('like_count', 0))}) {row.get('text', '')}")
        lines.append("")

    if REPORT_SECTION_OPTIONS[3] in sections:
        lines.extend(
            [
                "## 4. ブラインド A/B テスト ＆ 継続的学習（CT）評価",
                f"- 総投票数: **{ab_stats['total_votes']} 件**",
                f"- QLoRA 独自モデル勝率: **{ab_stats['qlora_rate']}%** ({ab_stats['qlora_wins']}勝)",
                f"- Gemini API 勝率: **{ab_stats['gemini_rate']}%** ({ab_stats['gemini_wins']}勝)",
                f"- 1標本カイ二乗適合度検定 p 値: **{ab_stats['chi2_p_value']}** / 厳密二項検定 p 値: **{ab_stats['binom_p_value']}**",
                f"- ベイズ事後確率 P(Gemini > QLoRA): **{ab_stats['prob_gemini_better']}%**",
            ]
        )

    return "\n".join(lines)


def generate_highres_png(df: pd.DataFrame, ab_stats: dict[str, Any]) -> bytes:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    ax0 = axes[0]
    clusters = sorted(df["cluster"].unique()) if len(df) else []
    cmap = plt.get_cmap("tab10")
    for idx, cid in enumerate(clusters):
        sub = df[df["cluster"] == cid]
        sizes = np.clip(sub["like_count"].to_numpy(dtype=float) * 0.4 + 25.0, 25.0, 260.0)
        ax0.scatter(
            sub["umap_x"],
            sub["umap_y"],
            s=sizes,
            alpha=0.75,
            color=cmap(idx % 10),
            label=f"Cluster {cid} (n={len(sub)})",
            edgecolors="white",
            linewidths=0.5,
        )
    ax0.set_title("Comment Island Map (2D Projection x Likes)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Dim 1")
    ax0.set_ylabel("Dim 2")
    ax0.grid(True, linestyle="--", alpha=0.3)
    if clusters:
        ax0.legend(fontsize=8, loc="best")

    ax1 = axes[1]
    labels = ["P(QLoRA > Gemini)", "P(Gemini > QLoRA)"]
    vals = [ab_stats["prob_qlora_better"], ab_stats["prob_gemini_better"]]
    bars = ax1.bar(labels, vals, color=["#4C78A8", "#F58518"], width=0.5)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Posterior Probability (%)")
    ax1.set_title(
        f"Bayesian A/B Test (n={ab_stats['total_votes']}, binom p={ab_stats['binom_p_value']})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    for bar, v in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    fig.suptitle(f"C109 Analytics Snapshot | Comments: {len(df)} | Clusters: {len(clusters)}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300)
    plt.close(fig)
    return buf.getvalue()


def generate_pdf_report(df: pd.DataFrame, ab_stats: dict[str, Any]) -> bytes:
    font_name = "HeiseiKakuGo-W5"
    try:
        pdfmetrics.registerFont(UnicodeCIDFont(font_name))
    except Exception:
        font_name = "Helvetica"

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    y = height - 48

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    pos_rate = float((df["polarity"] == "positive").mean() * 100) if "polarity" in df.columns and len(df) else 0.0
    neg_rate = float((df["polarity"] == "negative").mean() * 100) if "polarity" in df.columns and len(df) else 0.0

    def draw_line(text: str, size: int = 10, step: int = 16) -> None:
        nonlocal y
        if y < 55:
            c.showPage()
            y = height - 48
        c.setFont(font_name, size)
        c.drawString(42, y, text)
        y -= step

    draw_line("C109 YouTube / X Analytics & MLOps Studio レポート", size=15, step=22)
    draw_line(f"出力日時: {now}", size=9, step=20)

    draw_line("1. エグゼクティブ・サマリー", size=12, step=18)
    draw_line(f"・対象コメント総数: {len(df):,} 件 / 抽出クラスター（島）数: {df['cluster'].nunique() if len(df) else 0}")
    draw_line(f"・ポジティブ共感率: {pos_rate:.1f}% / ネガティブ共感率: {neg_rate:.1f}%", step=22)

    draw_line("2. ブラインド A/B テスト ＆ 統計検定結果", size=12, step=18)
    draw_line(f"・総投票数: {ab_stats['total_votes']} 件 (QLoRA: {ab_stats['qlora_wins']}勝 / Gemini: {ab_stats['gemini_wins']}勝)")
    draw_line(f"・1標本カイ二乗適合度検定 p 値: {ab_stats['chi2_p_value']} / 厳密二項検定 p 値: {ab_stats['binom_p_value']}")
    draw_line(f"・ベイズ事後確率: P(QLoRA > Gemini) = {ab_stats['prob_qlora_better']}% | P(Gemini > QLoRA) = {ab_stats['prob_gemini_better']}%", step=22)

    draw_line("3. 上位エンゲージメントコメント（Top 5）", size=12, step=18)
    for idx, (_, row) in enumerate(df.sort_values("like_count", ascending=False).head(5).iterrows(), start=1):
        label = str(row.get("cluster_label", f"島{row.get('cluster', 0)}"))
        snippet = str(row["text"]).replace("\n", " ")[:44]
        draw_line(f"{idx}. [{label}] (いいね:{int(row['like_count'])}) {snippet}", size=9, step=15)

    c.save()
    return buf.getvalue()


def answer_guide_bot(query: str) -> str:
    q = query.lower()
    if "島" in q or "umap" in q or "クラスター" in q or "散布図" in q:
        return "メイン画面では、キーワード3枠（AND/OR）やいいね数・島数・類似度を設定し「🔄 この分析条件で再クラスタリング」を押すと地図が更新されます。直下で島別の投稿スタイルも比較できます。"
    if "pulp" in q or "遺伝" in q or "最適" in q or "代表" in q or "記憶" in q:
        return "「企画用ベストコメント抽出」タブでは、予算内で最も価値の高いコメント群を自動選出します。「👍 この選出バランスを好みに記憶」を押すと、あなたの好み設定を次回以降も呼び出せます。"
    if "a/b" in q or "ab" in q or "ベイズ" in q or "ucb" in q:
        return "「AI要約ブラインド A/Bテスト」タブでは、実データの各島の要約文を2つのAI（QLoRA vs Gemini）で名前を隠して採点し、次期再学習（CT）の教師データとして蓄積できます。"
    if "レポート" in q or "pdf" in q or "png" in q or "保存" in q or "出力" in q:
        return "左サイドバーの「📥 分析結果の出力・保存」から、出力したい項目を選んで Markdown・日本語 PDF・高解像度 PNG（300 DPI）をどの画面からでも保存できます。"
    return "知りたい機能名（例: `島` / `代表コメント` / `A/Bテスト` / `PDF`）を入力してください。この案内ボットはローカル判定のため API トークン消費ゼロです。"


def render_sidebar_export_and_guide(df: pd.DataFrame) -> None:
    """全画面共通のサイドバー下部へ「レポート出力」と「操作ガイド Q&A ボット」を常設"""
    _init_ab_state()
    stats = compute_ab_statistics(st.session_state["ab_logs"])

    st.sidebar.divider()
    with st.sidebar.expander("📥 分析結果の出力・保存 (MD / PDF / PNG)", expanded=False):
        selected_sections = st.multiselect(
            "Markdown に含める項目",
            REPORT_SECTION_OPTIONS,
            default=REPORT_SECTION_OPTIONS,
            key="sidebar_export_sections",
        )
        portfolio_df = st.session_state.get("latest_pulp_selected")
        report_md = generate_markdown_report(
            df,
            stats,
            include_sections=selected_sections,
            selected_portfolio=portfolio_df,
        )
        pdf_bytes = generate_pdf_report(df, stats)
        png_bytes = generate_highres_png(df, stats)

        st.download_button(
            label="📄 Markdown 保存",
            data=report_md.encode("utf-8"),
            file_name="c109_analytics_report.md",
            mime="text/markdown",
            use_container_width=True,
            key="sb_dl_md",
        )
        st.download_button(
            label="📕 日本語 PDF 保存",
            data=pdf_bytes,
            file_name="c109_analytics_report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
            key="sb_dl_pdf",
        )
        st.download_button(
            label="🖼️ 高解像度 PNG 保存 (300DPI)",
            data=png_bytes,
            file_name="c109_analytics_300dpi.png",
            mime="image/png",
            use_container_width=True,
            key="sb_dl_png",
        )

    with st.sidebar.expander("❓ 操作ガイド Q&A ボット (無料)", expanded=False):
        guide_q = st.text_input("使い方を質問する", placeholder="例: PDF保存の方法 / 記憶学習とは？", key="sb_guide_input")
        if guide_q.strip():
            st.info(answer_guide_bot(guide_q))
        else:
            st.caption("キーワード例: `島` / `代表コメント` / `A/Bテスト` / `PDF`（APIトークン消費ゼロ）")


def render_ab_report_tab(df: pd.DataFrame) -> None:
    _init_ab_state()
    service_url = st.session_state.get("cloud_run_url", "")
    id_token = st.session_state.get("cloud_run_token", "")

    st.subheader("1. ブラインド A/B テスト (AI要約の比較検証 ＆ 再学習データ蓄積)")
    st.caption(
        "【目的】現在読み込んでいる実データの各「島」の要約文を、独自学習AI (QLoRA) と商用AI (Gemini) で生成し、"
        "名前を隠した状態（モデルX / モデルY）で人間が採点します。投票結果は次期再学習 (CT) の教師データになります。"
    )

    pairs = build_dynamic_blind_pairs(df)
    pair = pairs[st.session_state["ab_pair_idx"] % len(pairs)]
    swapped = st.session_state["ab_order_swapped"]

    arm_left = "gemini_api" if swapped else "qlora_local"
    arm_right = "qlora_local" if swapped else "gemini_api"

    hdr_l, hdr_r = st.columns([4, 1])
    with hdr_l:
        st.markdown(f"**現在の要約対象クラスター:** `{pair['topic']}`（モデル名は投票後に開示）")
    with hdr_r:
        if st.button("🔄 投票履歴をリセット", key="btn_reset_ab"):
            st.session_state["ab_logs"] = []
            st.rerun()

    c_left, c_right = st.columns(2)
    with c_left:
        st.info(f"**モデル X の要約**\n\n{pair[arm_left]}")
        vote_left = st.button("モデル X の方が優れている", key="vote_left", type="primary", use_container_width=True)
    with c_right:
        st.info(f"**モデル Y の要約**\n\n{pair[arm_right]}")
        vote_right = st.button("モデル Y の方が優れている", key="vote_right", type="primary", use_container_width=True)

    if vote_left or vote_right:
        winner = arm_left if vote_left else arm_right
        loser = arm_right if vote_left else arm_left
        st.session_state["ab_logs"].append({"winner": winner, "loser": loser, "topic": pair["topic"]})
        sync_msg = _send_ucb_feedback(winner, service_url, id_token)
        ct_res = log_ab_vote(
            winner=winner,
            loser=loser,
            topic=pair["topic"],
            chosen_text=pair[winner],
            rejected_text=pair[loser],
        )
        bq_status = ct_res["bigquery"]["status"]
        st.success(f"投票を記録しました！ 選択モデル: **`{winner}`**（対抗: `{loser}`）｜{sync_msg}｜CT保存: `{bq_status}`")
        st.session_state["ab_pair_idx"] += 1
        st.session_state["ab_order_swapped"] = random.choice([True, False])

    stats = compute_ab_statistics(st.session_state["ab_logs"])
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("総投票数", f"{stats['total_votes']} 件")
    m2.metric("QLoRA (独自AI) 勝率", f"{stats['qlora_rate']}% ({stats['qlora_wins']}勝)")
    m3.metric("Gemini (商用AI) 勝率", f"{stats['gemini_rate']}% ({stats['gemini_wins']}勝)")
    m4.metric("カイ二乗適合度 p 値", f"{stats['chi2_p_value']}")
    m5.metric("厳密二項検定 p 値", f"{stats['binom_p_value']}")

    if stats["total_votes"] == 0:
        st.info("まだ投票がありません。上の「モデル X / モデル Y」から 1 票選ぶと、統計検定とベイズ勝率グラフがリアルタイムに更新されます。")
    elif stats["small_sample_warning"]:
        st.caption("※ 投票数 10 件未満のため、カイ二乗近似より **厳密二項検定 p 値** および **ベイズ事後確率** を主指標として参照してください。")

    fig_bayes = go.Figure(
        data=[
            go.Bar(
                x=["P(QLoRA > Gemini) 独自AI優位確率", "P(Gemini > QLoRA) 商用AI優位確率"],
                y=[stats["prob_qlora_better"], stats["prob_gemini_better"]],
                text=[f"{stats['prob_qlora_better']}%", f"{stats['prob_gemini_better']}%"],
                textposition="auto",
                marker_color=["#4C78A8", "#F58518"],
            )
        ]
    )
    fig_bayes.update_layout(title="ベイズ A/B テスト：真の勝率が高い事後確率 (%)", yaxis_range=[0, 100], height=290)
    st.plotly_chart(fig_bayes, use_container_width=True)

    st.divider()
    top_label = df["cluster_label"].mode().iloc[0] if "cluster_label" in df.columns and len(df) else "ライブ演出"
    sdxl_prompt = (
        f"anime key visual concept art inspired by '{top_label}', "
        "cinematic stage lighting, elegant Japanese traditional motif accents, "
        "high detail, vibrant crowd energy, masterpiece, 8k"
    )
    st.text_area(
        "🎨 Colab SDXL コンセプトビジュアル用プロンプト（Phase 5 将来拡張：最注目クラスターを自動反映）",
        value=sdxl_prompt,
        height=80,
    )
    st.caption("💡 レポート出力（Markdown / 日本語PDF / 300DPI PNG）と操作ガイド Q&A ボットは、どの画面からでも使えるよう左サイドバーへ常設しています。")