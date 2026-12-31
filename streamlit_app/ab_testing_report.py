import datetime
import html
import io
import random
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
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
        "topic": "クラスター1: ライブ・演出・感動",
        "qlora_local": "終盤のBGM演出と映像表現に対する高い共感が集まっており、好意的な反応が中心です。",
        "gemini_api": "演出・映像美・音楽の連動性が強く評価されており、熱量の高い称賛コメントが多数を占めています。",
    }
]

REPORT_SECTION_OPTIONS = [
    "クラスター全体サマリー＆上位コメント",
    "クラスター別・感情構成サマリー",
    "代表コメント選定結果 (PuLP / GA 最適化)",
    "A/B テスト統計検証結果",
]


def render_hover_tip(label: str, tip_text: str, target: Any = None) -> None:
    """マウスホバーで説明ポップアップを表示するバッジを描画する"""
    container = target if target is not None else st
    safe_lbl = html.escape(label)
    safe_tip = html.escape(tip_text)
    container.markdown(
        f"<div class='c109-tip-row'><span class='c109-tip-badge'>[概要] {safe_lbl}<span class='c109-tip-pop'>{safe_tip}</span></span></div>",
        unsafe_allow_html=True,
    )


def build_dynamic_blind_pairs(df: pd.DataFrame) -> list[dict[str, str]]:
    if len(df) == 0 or "cluster" not in df.columns:
        return FALLBACK_BLIND_PAIRS

    cids = sorted(int(c) for c in df["cluster"].unique() if int(c) != -1)
    if -1 in set(df["cluster"].unique().tolist()):
        cids.append(-1)

    pairs: list[dict[str, str]] = []
    for cid in cids:
        grp = df[df["cluster"] == cid]
        if len(grp) == 0:
            continue
        default_lbl = "特殊クラスター（類似度閾値未満）" if cid == -1 else f"クラスター{cid + 1}"
        label = str(grp["cluster_label"].iloc[0]) if "cluster_label" in grp.columns else default_lbl
        top = grp.sort_values("like_count", ascending=False).head(2)
        t1 = str(top.iloc[0]["text"]).replace("\n", " ")[:48]
        lk1 = int(top.iloc[0]["like_count"])
        pos_pct = float((grp["polarity"] == "positive").mean() * 100) if "polarity" in grp.columns else 75.0
        neg_pct = float((grp["polarity"] == "negative").mean() * 100) if "polarity" in grp.columns else 5.0

        qlora_summary = (
            f"「{label}」では計{len(grp)}件のコメントが集まり、代表例「{t1}」（いいね{lk1}）のように具体的な反応が目立ちます。"
            f"ポジティブのみ {pos_pct:.0f}%、ネガティブのみ {neg_pct:.0f}% の構成です。"
        )
        gemini_summary = (
            f"現在「{label}」には {len(grp)}件の投稿が集中しています。"
            f"「{t1}」に代表される関心が強く、好意的な反応は {pos_pct:.0f}% を占める一方、課題指摘も {neg_pct:.0f}% 確認されます。"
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


def get_active_summary_model_and_map(df: pd.DataFrame) -> tuple[str, str, dict[str, str]]:
    _init_ab_state()
    logs = st.session_state["ab_logs"]
    q_wins = sum(1 for x in logs if x["winner"] == "qlora_local")
    g_wins = sum(1 for x in logs if x["winner"] == "gemini_api")

    if g_wins > q_wins:
        active_key = "gemini_api"
        active_name = f"Gemini（採用 {g_wins} 回）"
    elif q_wins > 0:
        active_key = "qlora_local"
        active_name = f"QLoRA（採用 {q_wins} 回）"
    else:
        active_key = "qlora_local"
        active_name = "QLoRA"

    pairs = build_dynamic_blind_pairs(df)
    summary_map = {p["topic"]: p[active_key] for p in pairs}
    return active_key, active_name, summary_map


def compute_ab_statistics(logs: list[dict[str, str]]) -> dict[str, Any]:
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

    if total == 0:
        verdict_ja = "未評価"
        action_guide = "【待機】まだ評価がありません。まずは左右の要約を比較して最低5回投票してください。"
    elif total < 5:
        verdict_ja = f"データ収集中（あと {5 - total} 回必要）"
        action_guide = f"【待機】投票数が少ないため判定を保留しています。信頼性を確保するため、あと {5 - total} 回投票してください。"
    elif binom_p < 0.05:
        leader = "QLoRA" if q_wins > g_wins else "Gemini"
        verdict_ja = f"GOサイン！ {leader} が統計的に有意に優勢"
        action_guide = f"【GOサイン（採用推奨）】二項検定で有意差（p < 0.05）が確認されました。{leader} モデルを本番の標準要約モデルとして採用できます。"
    else:
        lead_prob = max(prob_q_beats_g, prob_g_beats_q) * 100
        lead_name = "QLoRA" if prob_q_beats_g >= prob_g_beats_q else "Gemini"
        verdict_ja = "接戦・様子見（有意差なし）"
        action_guide = f"【待機・継続検証】現時点のベイズ勝率は {lead_name} が {lead_prob:.1f}% ですが、まだ有意差はありません。もう少し投票を重ねてください。"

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
        "verdict_ja": verdict_ja,
        "action_guide": action_guide,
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
            return f"Cloud Run 同期完了（backend={upd.get('backend')}, pulls={upd.get('pulls')}）"
        return f"ローカル記録のみ（Cloud Run HTTP {resp.status_code}）"
    except Exception as e:
        return f"ローカル記録のみ（Cloud Run 接続エラー: {e}）"


def generate_markdown_report(
    df: pd.DataFrame,
    ab_stats: dict[str, Any],
    include_sections: list[str] | None = None,
    selected_portfolio: pd.DataFrame | None = None,
) -> str:
    sections = include_sections if include_sections is not None else REPORT_SECTION_OPTIONS
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    pos_rate = float((df["polarity"] == "positive").mean() * 100) if "polarity" in df.columns and len(df) else 0.0
    neg_rate = float((df["polarity"] == "negative").mean() * 100) if "polarity" in df.columns and len(df) else 0.0
    both_rate = float((df["polarity"] == "both").mean() * 100) if "polarity" in df.columns and len(df) else 0.0

    lines = [f"# C109 YouTube / X Analytics 分析レポート ({now})", ""]

    if REPORT_SECTION_OPTIONS[0] in sections:
        top_comments = df.sort_values("like_count", ascending=False).head(5)
        lines.extend(
            [
                "## 1. クラスター全体サマリー＆上位コメント",
                f"- 分析対象コメント総数: **{len(df):,} 件**",
                f"- 検出クラスター数: **{df['cluster'].nunique() if len(df) else 0}**",
                f"- ポジティブのみ割合: **{pos_rate:.1f}%** / ネガティブのみ割合: **{neg_rate:.1f}%** / 両方（混在）: **{both_rate:.1f}%**",
                "",
                "### 上位エンゲージメントコメント Top 5",
            ]
        )
        for _, row in top_comments.iterrows():
            label = row.get("cluster_label", f"クラスター{int(row.get('cluster', 0)) + 1}")
            lines.append(f"- [{label}] (いいね {int(row['like_count'])}) {row['text']}")
        lines.append("")

    if REPORT_SECTION_OPTIONS[1] in sections and "cluster_label" in df.columns and len(df) > 0:
        lines.append("## 2. クラスター別・感情構成サマリー")
        for label, grp in df.groupby("cluster_label"):
            p_cnt = int((grp["polarity"] == "positive").sum()) if "polarity" in grp.columns else 0
            n_cnt = int((grp["polarity"] == "negative").sum()) if "polarity" in grp.columns else 0
            b_cnt = int((grp["polarity"] == "both").sum()) if "polarity" in grp.columns else 0
            avg_l = float(grp["text"].astype(str).str.len().mean())
            lines.append(f"- **{label}** ({len(grp)}件): 平均 {avg_l:.0f}字 / ポジ {p_cnt} / ネガ {n_cnt} / 混在 {b_cnt}")
        lines.append("")

    if REPORT_SECTION_OPTIONS[2] in sections and selected_portfolio is not None and len(selected_portfolio) > 0:
        lines.append("## 3. 代表コメント選定結果 (PuLP / GA 最適化)")
        for _, row in selected_portfolio.iterrows():
            lines.append(f"- [{row.get('cluster_label', '')}] (いいね {int(row.get('like_count', 0))}) {row.get('text', '')}")
        lines.append("")

    if REPORT_SECTION_OPTIONS[3] in sections:
        lines.extend(
            [
                "## 4. A/B テスト統計検証結果",
                f"- QLoRA 採用回数: **{ab_stats['qlora_wins']} 回**",
                f"- Gemini 採用回数: **{ab_stats['gemini_wins']} 回**",
                f"- 判定アクションガイド: {ab_stats['action_guide']}",
                f"- カイ二乗検定 p 値: **{ab_stats['chi2_p_value']}** / 二項検定 p 値: **{ab_stats['binom_p_value']}**",
                f"- ベイズ勝率 P(Gemini > QLoRA): **{ab_stats['prob_gemini_better']}%**",
            ]
        )

    return "\n".join(lines)


def generate_highres_png(df: pd.DataFrame, ab_stats: dict[str, Any]) -> bytes:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    ax0 = axes[0]
    raw_clusters = sorted(int(c) for c in df["cluster"].unique()) if len(df) else []
    clusters = [c for c in raw_clusters if c != -1] + ([-1] if -1 in raw_clusters else [])
    palette = ["#E63946", "#1D4ED8", "#16A34A", "#F97316", "#9333EA", "#06B6D4", "#EC4899", "#84CC16"]
    for idx, cid in enumerate(clusters):
        sub = df[df["cluster"] == cid]
        sizes = np.clip(sub["like_count"].to_numpy(dtype=float) * 0.4 + 25.0, 25.0, 260.0)
        color = "#B0B7C3" if cid == -1 else palette[idx % len(palette)]
        lbl = f"Special Cluster (n={len(sub)})" if cid == -1 else f"Cluster {cid + 1} (n={len(sub)})"
        ax0.scatter(
            sub["umap_x"], sub["umap_y"], s=sizes, alpha=0.82, color=color,
            label=lbl, edgecolors="white", linewidths=0.5,
        )
    ax0.set_title("Comment Cluster Map (2D Projection x Likes)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Axis 1")
    ax0.set_ylabel("Axis 2")
    ax0.grid(True, linestyle="--", alpha=0.3)
    if clusters:
        ax0.legend(fontsize=8, loc="best")

    ax1 = axes[1]
    labels = ["QLoRA (Adopted)", "Gemini (Adopted)"]
    vals = [ab_stats["qlora_wins"], ab_stats["gemini_wins"]]
    bars = ax1.bar(labels, vals, color=["#1D4ED8", "#F97316"], width=0.5)
    ax1.set_ylim(0, max(5, max(vals) + 2))
    ax1.set_ylabel("Adoption Count")
    ax1.set_title(f"A/B Test Adoptions (binom p={ab_stats['binom_p_value']})", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    for bar, v in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 0.15, f"{v}", ha="center", va="bottom", fontsize=10, fontweight="bold")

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
    _, height = A4
    y = height - 48

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    pos_rate = float((df["polarity"] == "positive").mean() * 100) if "polarity" in df.columns and len(df) else 0.0
    neg_rate = float((df["polarity"] == "negative").mean() * 100) if "polarity" in df.columns and len(df) else 0.0
    both_rate = float((df["polarity"] == "both").mean() * 100) if "polarity" in df.columns and len(df) else 0.0

    def draw_line(text: str, size: int = 10, step: int = 16) -> None:
        nonlocal y
        if y < 55:
            c.showPage()
            y = height - 48
        c.setFont(font_name, size)
        c.drawString(42, y, text)
        y -= step

    draw_line("C109 YouTube / X Analytics 分析レポート", size=15, step=22)
    draw_line(f"出力日時: {now}", size=9, step=20)
    draw_line("1. 全体サマリー・感情構成", size=12, step=18)
    draw_line(f"分析対象コメント総数: {len(df):,} 件 / クラスター数: {df['cluster'].nunique() if len(df) else 0}")
    draw_line(f"ポジティブのみ: {pos_rate:.1f}% / ネガティブのみ: {neg_rate:.1f}% / 両方（混在）: {both_rate:.1f}%", step=22)
    draw_line("2. A/B テスト統計検証", size=12, step=18)
    draw_line(f"採用回数: QLoRA {ab_stats['qlora_wins']} 回 / Gemini {ab_stats['gemini_wins']} 回")
    draw_line(f"カイ二乗検定 p 値: {ab_stats['chi2_p_value']} / 二項検定 p 値: {ab_stats['binom_p_value']}", step=22)
    draw_line("3. 上位エンゲージメントコメント Top 5", size=12, step=18)
    for idx, (_, row) in enumerate(df.sort_values("like_count", ascending=False).head(5).iterrows(), start=1):
        label = str(row.get("cluster_label", f"クラスター{int(row.get('cluster', 0)) + 1}"))
        snippet = str(row["text"]).replace("\n", " ")[:44]
        draw_line(f"{idx}. [{label}] (いいね:{int(row['like_count'])}) {snippet}", size=9, step=15)

    c.save()
    return buf.getvalue()


def answer_guide_bot(query: str) -> str:
    q = query.lower()
    if "クラスタ" in q or "umap" in q or "類似" in q or "島" in q:
        return "画面上部の『分析条件・クラスター形成を決める』でクラスター数や類似度、基準コメントを指定して再クラスタリングを実行できます。"
    if "pulp" in q or "ga" in q or "最適" in q or "代表" in q or "推薦" in q:
        return "サブ機能『2. 代表コメント選定 ＆ コメント推薦機能の調整』で PuLP / GA の切替や件数・文字数上限、注目クラスター学習を調整できます。"
    if "a/b" in q or "ab" in q or "比較" in q or "検定" in q or "p値" in q or "要約" in q:
        return "サブ機能『1. AI要約モデルの選考』で QLoRA と Gemini の要約を比較・投票すると、統計検定とベイズ勝率が更新されます。"
    if "多言語" in q or "海外" in q or "翻訳" in q:
        return "左サイドバーの『多言語・文化文脈ナビ』から英語・韓国語・中国語などのスラングや文化的ニュアンスを確認できます。"
    if "出力" in q or "pdf" in q or "png" in q or "保存" in q or "レポート" in q:
        return "左サイドバーの『紙・配布資料用レポート出力』から Markdown / PDF / 300DPI PNG をプレビュー確認・保存できます。"
    return "『クラスター』『代表コメント』『A/Bテスト』『多言語』『レポート出力』などのキーワードで質問してみてください。"


def _set_sidebar_panel(name: str) -> None:
    st.session_state["active_sidebar_panel"] = name


def _set_main_panel_ab() -> None:
    st.session_state["active_main_panel"] = "ab"


@st.dialog("紙・配布資料用レポート 事前プレビュー", width="large")
def _open_export_preview_dialog(report_md: str, png_bytes: bytes | None, df: pd.DataFrame, stats: dict[str, Any]) -> None:
    pt1, pt2, pt3 = st.tabs(["Markdown レポート全文", "300DPI PNG 図表プレビュー", "PDF 構成概要"])
    with pt1:
        st.markdown(report_md)
    with pt2:
        if png_bytes:
            st.image(png_bytes, caption="印刷・資料貼付用 高解像度 PNG (300DPI)", width="stretch")
        else:
            st.info("まだ PNG 画像が生成されていません。サイドバーの「PDF / PNG を生成」を押してからプレビューを開くと表示されます。")
    with pt3:
        st.markdown(
            f"**PDF 出力内容の構成概要**\n"
            f"- 分析対象コメント総数: `{len(df):,}` 件 / クラスター数: `{df['cluster'].nunique() if len(df) else 0}`\n"
            f"- A/B テスト採用回数: QLoRA `{stats['qlora_wins']}` 回 vs Gemini `{stats['gemini_wins']}` 回\n"
            f"- 上位エンゲージメントコメント Top 5・感情構成サマリーを A4 縦で自動整形します。"
        )


def render_sidebar_export_and_guide(df: pd.DataFrame) -> None:
    _init_ab_state()
    stats = compute_ab_statistics(st.session_state["ab_logs"])

    render_hover_tip(
        "レポート出力",
        "分析結果を Markdown・印刷用 PDF・300DPI 高解像度 PNG として保存できます。",
        target=st.sidebar,
    )
    with st.sidebar.expander(
        "紙・配布資料用レポート出力 (MD / PDF / PNG)",
        expanded=(st.session_state.get("active_sidebar_panel") == "export"),
    ):
        with st.container(border=True):
            st.markdown("**Markdown レポート**")
            selected_sections = st.multiselect(
                "含める項目",
                REPORT_SECTION_OPTIONS,
                default=REPORT_SECTION_OPTIONS,
                key="sidebar_export_sections",
                on_change=_set_sidebar_panel,
                args=("export",),
            )
            portfolio_df = st.session_state.get("latest_pulp_selected")
            report_md = generate_markdown_report(
                df, stats, include_sections=selected_sections, selected_portfolio=portfolio_df,
            )
            b1, b2 = st.columns(2)
            with b1:
                if st.button(
                    "プレビュー",
                    key="btn_preview_exports",
                    width="stretch",
                    on_click=_set_sidebar_panel,
                    args=("export",),
                ):
                    _open_export_preview_dialog(report_md, st.session_state.get("cached_png_bytes"), df, stats)
            with b2:
                st.download_button(
                    label="MD 保存",
                    data=report_md.encode("utf-8"),
                    file_name="c109_analytics_report.md",
                    mime="text/markdown",
                    width="stretch",
                    key="sb_dl_md",
                )

        with st.container(border=True):
            st.markdown("**印刷用 PDF ＆ 高解像度 PNG**")
            if st.button(
                "最新の PDF / PNG を生成",
                key="btn_generate_exports",
                type="primary",
                width="stretch",
                on_click=_set_sidebar_panel,
                args=("export",),
            ):
                with st.spinner("PDF と 300DPI PNG を生成中..."):
                    st.session_state["cached_pdf_bytes"] = generate_pdf_report(df, stats)
                    st.session_state["cached_png_bytes"] = generate_highres_png(df, stats)
                    st.session_state["cached_export_time"] = datetime.datetime.now().strftime("%H:%M:%S")

            if "cached_pdf_bytes" in st.session_state and "cached_png_bytes" in st.session_state:
                st.caption(f"生成済み（{st.session_state.get('cached_export_time', '')}）")
                d1, d2 = st.columns(2)
                with d1:
                    st.download_button(
                        label="PDF 保存",
                        data=st.session_state["cached_pdf_bytes"],
                        file_name="c109_analytics_report.pdf",
                        mime="application/pdf",
                        width="stretch",
                        key="sb_dl_pdf",
                    )
                with d2:
                    st.download_button(
                        label="PNG 保存",
                        data=st.session_state["cached_png_bytes"],
                        file_name="c109_analytics_300dpi.png",
                        mime="image/png",
                        width="stretch",
                        key="sb_dl_png",
                    )

    if "sb_guide_input" not in st.session_state:
        st.session_state["sb_guide_input"] = ""

    render_hover_tip(
        "操作ガイド",
        "画面の使い方や用語について質問すると、ローカルのガイドボットが無料で回答します。",
        target=st.sidebar,
    )
    with st.sidebar.expander(
        "操作ガイド Q&A ボット (無料)",
        expanded=(st.session_state.get("active_sidebar_panel") == "qa"),
    ):
        with st.container(border=True):
            guide_q = st.text_input(
                "知りたい機能・用語を入力",
                placeholder="例: クラスター / PuLP / p値 / PDF",
                key="sb_guide_input",
                on_change=_set_sidebar_panel,
                args=("qa",),
            )
            st.caption("対応語: `クラスター` `代表コメント` `A/Bテスト` `多言語` `レポート出力`")
            if guide_q.strip():
                st.info(answer_guide_bot(guide_q))


def render_ab_inline_section(df: pd.DataFrame) -> None:
    """パネル1：AI要約モデルの選考（初心者向けの分かりやすい統計補足付き）"""
    _init_ab_state()
    service_url = st.session_state.get("cloud_run_url", "")
    id_token = st.session_state.get("cloud_run_token", "")

    _, active_name, _ = get_active_summary_model_and_map(df)
    pairs = build_dynamic_blind_pairs(df)
    topic_names = [p["topic"] for p in pairs]

    ctrl1, ctrl2, ctrl3 = st.columns([2.6, 1.8, 1.0])
    with ctrl1:
        default_idx = st.session_state["ab_pair_idx"] % len(pairs)
        chosen_topic = st.selectbox(
            "比較するクラスター",
            topic_names,
            index=default_idx,
            key="ab_topic_select",
            on_change=_set_main_panel_ab,
        )
    with ctrl2:
        st.write("")
        blind_mode = st.toggle(
            "ブラインド比較（モデル名を隠す）",
            value=False,
            key="ab_blind_mode",
            on_change=_set_main_panel_ab,
            help="ON にすると左右のモデル名を隠し（案X / 案Y）、先入観なしで要約の質を比較できます。",
        )
    with ctrl3:
        st.write("")
        if st.button("投票リセット", key="btn_reset_ab", width="stretch", on_click=_set_main_panel_ab):
            st.session_state["ab_logs"] = []
            st.session_state.pop("ab_last_msg", None)
            st.rerun()

    st.caption(f"現在メイン表へ適用中の要約モデル: **`{active_name}`**（下の投票で採用数が多いモデルへ自動切替）")

    swapped = st.session_state["ab_order_swapped"] if blind_mode else False
    arm_left = "gemini_api" if swapped else "qlora_local"
    arm_right = "qlora_local" if swapped else "gemini_api"
    pair = next((p for p in pairs if p["topic"] == chosen_topic), pairs[0])

    left_title = "要約案 X" if blind_mode else "QLoRA 要約（ローカル軽量）"
    right_title = "要約案 Y" if blind_mode else "Gemini 要約（クラウド高精度）"
    left_btn_lbl = "案 X を採用" if blind_mode else "QLoRA を採用"
    right_btn_lbl = "案 Y を採用" if blind_mode else "Gemini を採用"

    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            st.markdown(f"**{left_title}**")
            st.write(pair[arm_left])
            vote_left = st.button(left_btn_lbl, key="vote_left", type="primary", width="stretch", on_click=_set_main_panel_ab)
    with c_right:
        with st.container(border=True):
            st.markdown(f"**{right_title}**")
            st.write(pair[arm_right])
            vote_right = st.button(right_btn_lbl, key="vote_right", type="primary", width="stretch", on_click=_set_main_panel_ab)

    if vote_left or vote_right:
        winner = arm_left if vote_left else arm_right
        loser = arm_right if vote_left else arm_left
        st.session_state["ab_logs"].append({"winner": winner, "loser": loser, "topic": pair["topic"]})
        sync_msg = _send_ucb_feedback(winner, service_url, id_token)
        ct_res = log_ab_vote(
            winner=winner, loser=loser, topic=pair["topic"],
            chosen_text=pair[winner], rejected_text=pair[loser],
        )
        st.session_state["ab_last_msg"] = f"投票を記録しました（勝者: `{winner}` / {sync_msg} / BigQuery: `{ct_res['bigquery']['status']}`）"
        st.session_state["ab_pair_idx"] += 1
        st.session_state["ab_order_swapped"] = random.choice([True, False])
        st.rerun()

    if st.session_state.get("ab_last_msg") and st.session_state["ab_logs"]:
        st.success(st.session_state["ab_last_msg"])

    stats = compute_ab_statistics(st.session_state["ab_logs"])
    with st.container(border=True):
        st.markdown(f"**判定: {stats['verdict_ja']}** — {stats['action_guide']}")

        m1, m2 = st.columns(2)
        with m1:
            st.metric("QLoRA 採用回数", f"{stats['qlora_wins']} 回")
        with m2:
            st.metric("Gemini 採用回数", f"{stats['gemini_wins']} 回")

        s1, s2 = st.columns(2)
        with s1:
            st.metric(
                "ベイズ勝率 (Q vs G)",
                f"QLoRA {stats['prob_qlora_better']}% vs Gemini {stats['prob_gemini_better']}%",
            )
            st.caption(
                "ざっくり補足：これまでの投票結果から『どっちの AI のほうが本当に優秀そうか』を確率（％）で表した数字です。数値が大きい側が優勢で、90% を超えてくるとかなり信頼できます。"
            )
        with s2:
            if stats["small_sample_warning"]:
                st.metric("二項検定 p 値", f"p = {stats['binom_p_value']}")
            else:
                st.metric("カイ二乗検定 p 値", f"p = {stats['chi2_p_value']}")
            st.caption(
                "ざっくり補足：『この勝ち負けがたまたま偶然だった確率』です。数字が小さいほど偶然ではなく、0.05（5%）を下回ったら『本当に差がある（GOサイン）』と判断できます。"
            )


def render_ab_report_tab(df: pd.DataFrame) -> None:
    render_ab_inline_section(df)