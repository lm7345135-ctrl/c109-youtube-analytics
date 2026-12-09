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
        "topic": "クラスター1: ライブ・演出共感",
        "qlora_local": "終盤の演出とBGMの切り替わりに対し、ファンからの強い共感が集中しています（根拠: [SAMPLE_01]）。",
        "gemini_api": "演出と音楽のシンクロが高く評価されており、特にクライマックスが感情のピークを形成しています（根拠: [SAMPLE_01]）。",
    }
]

REPORT_SECTION_OPTIONS = [
    "コメントの島（全体サマリー・上位コメント）",
    "クラスター別・投稿スタイル比較",
    "厳選代表コメント（PuLP / GA 最適解）",
    "A/B テスト統計評価",
]


def render_hover_tip(label: str, tip_text: str, target: Any = None) -> None:
    """タブを開く前にマウスカーソルを重ねるだけで概要がポップアップする小型バッジ"""
    container = target if target is not None else st
    safe_lbl = html.escape(label)
    safe_tip = html.escape(tip_text)
    container.markdown(
        f"<div class='c109-tip-row'><span class='c109-tip-badge'>ℹ️ {safe_lbl}<span class='c109-tip-pop'>{safe_tip}</span></span></div>",
        unsafe_allow_html=True,
    )


def build_dynamic_blind_pairs(df: pd.DataFrame) -> list[dict[str, str]]:
    if len(df) == 0 or "cluster" not in df.columns:
        return FALLBACK_BLIND_PAIRS

    pairs: list[dict[str, str]] = []
    for cid, grp in df.groupby("cluster"):
        if len(grp) == 0:
            continue
        default_lbl = "その他（類似度閾値未満）" if int(cid) == -1 else f"クラスター{int(cid) + 1}"
        label = str(grp["cluster_label"].iloc[0]) if "cluster_label" in grp.columns else default_lbl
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
            f"対象「{label}」のコメント群（{len(grp)}件）を要約すると、"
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


def get_active_summary_model_and_map(df: pd.DataFrame) -> tuple[str, str, dict[str, str]]:
    _init_ab_state()
    logs = st.session_state["ab_logs"]
    q_wins = sum(1 for x in logs if x["winner"] == "qlora_local")
    g_wins = sum(1 for x in logs if x["winner"] == "gemini_api")

    if g_wins > q_wins:
        active_key = "gemini_api"
        active_name = f"Gemini（採用 {g_wins}回で優勢）"
    elif q_wins > 0:
        active_key = "qlora_local"
        active_name = f"QLoRA（採用 {q_wins}回で優勢）"
    else:
        active_key = "qlora_local"
        active_name = "QLoRA（初期デフォルト）"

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
        verdict_ja = "未評価（初期デフォルト適用中）"
        action_guide = "【待機】まだ採用履歴がありません。まずは5回ほど良い要約を採用すると傾向が見えてきます。"
    elif total < 5:
        verdict_ja = f"データ収集中（あと {5 - total} 回ほど採用）"
        action_guide = f"【待機（誤判定防止）】採用数が少ないため偶然の偏りの可能性があります。あと {5 - total} 回ほど続けると安全です。"
    elif binom_p < 0.05:
        leader = "QLoRA" if q_wins > g_wins else "Gemini"
        verdict_ja = f"GOサイン：{leader} が統計的に優勢"
        action_guide = f"【GOサイン（切替推奨）】偶然ではない確証（p < 0.05）が出ました。今後は「{leader}」を標準採用するのが合理的です。"
    else:
        lead_prob = max(prob_q_beats_g, prob_g_beats_q) * 100
        lead_name = "QLoRA" if prob_q_beats_g >= prob_g_beats_q else "Gemini"
        verdict_ja = "現時点では互角（継続評価を推奨）"
        action_guide = f"【待機（継続観察）】現時点のリード率は「{lead_name}」が {lead_prob:.1f}% ですが、まだ確証ライン未満です。"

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
            return f"Cloud Run 反映成功（backend={upd.get('backend')}, pulls={upd.get('pulls')}）"
        return f"ローカル記録済み（Cloud Run HTTP {resp.status_code}）"
    except Exception as e:
        return f"ローカル記録済み（Cloud Run 接続スキップ: {e}）"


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

    lines = [f"# C109 YouTube / X Analytics レポート ({now})", ""]

    if REPORT_SECTION_OPTIONS[0] in sections:
        top_comments = df.sort_values("like_count", ascending=False).head(5)
        lines.extend(
            [
                "## 1. クラスター全体サマリー・上位コメント",
                f"- 対象コメント総数: **{len(df):,} 件**",
                f"- 抽出クラスター数: **{df['cluster'].nunique() if len(df) else 0}**",
                f"- ポジティブコメントのみ: **{pos_rate:.1f}%** / ネガティブコメントのみ: **{neg_rate:.1f}%** / 両方（混在）: **{both_rate:.1f}%**",
                "",
                "### 上位エンゲージメントコメント（Top 5）",
            ]
        )
        for _, row in top_comments.iterrows():
            label = row.get("cluster_label", f"クラスター{int(row.get('cluster', 0)) + 1}")
            lines.append(f"- [{label}] (👍 {int(row['like_count'])}) {row['text']}")
        lines.append("")

    if REPORT_SECTION_OPTIONS[1] in sections and "cluster_label" in df.columns and len(df) > 0:
        lines.append("## 2. クラスター別・投稿傾向比較")
        for label, grp in df.groupby("cluster_label"):
            p_cnt = int((grp["polarity"] == "positive").sum()) if "polarity" in grp.columns else 0
            n_cnt = int((grp["polarity"] == "negative").sum()) if "polarity" in grp.columns else 0
            b_cnt = int((grp["polarity"] == "both").sum()) if "polarity" in grp.columns else 0
            avg_l = float(grp["text"].astype(str).str.len().mean())
            lines.append(f"- **{label}** ({len(grp)}件): 平均{avg_l:.0f}文字 / 👍ポジ {p_cnt} / ⚠️ネガ {n_cnt} / ⚖️混在 {b_cnt}")
        lines.append("")

    if REPORT_SECTION_OPTIONS[2] in sections and selected_portfolio is not None and len(selected_portfolio) > 0:
        lines.append("## 3. 企画用・厳選代表コメント（PuLP / GA 最適解）")
        for _, row in selected_portfolio.iterrows():
            lines.append(f"- [{row.get('cluster_label', '')}] (👍 {int(row.get('like_count', 0))}) {row.get('text', '')}")
        lines.append("")

    if REPORT_SECTION_OPTIONS[3] in sections:
        lines.extend(
            [
                "## 4. A/B テスト ＆ 継続的学習（CT）評価",
                f"- QLoRA 採用回数: **{ab_stats['qlora_wins']} 回**",
                f"- Gemini 採用回数: **{ab_stats['gemini_wins']} 回**",
                f"- 判定: **{ab_stats['verdict_ja']}**",
                f"- 運用おすすめアクション: {ab_stats['action_guide']}",
                f"- カイ二乗適合度 p 値: **{ab_stats['chi2_p_value']}** / 厳密二項 p 値: **{ab_stats['binom_p_value']}**",
                f"- ベイズリード率 P(Gemini > QLoRA): **{ab_stats['prob_gemini_better']}%**",
            ]
        )

    return "\n".join(lines)


def generate_highres_png(df: pd.DataFrame, ab_stats: dict[str, Any]) -> bytes:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    ax0 = axes[0]
    clusters = sorted(df["cluster"].unique()) if len(df) else []
    palette = ["#E63946", "#1D4ED8", "#16A34A", "#F97316", "#9333EA", "#06B6D4", "#EC4899", "#84CC16"]
    for idx, cid in enumerate(clusters):
        sub = df[df["cluster"] == cid]
        sizes = np.clip(sub["like_count"].to_numpy(dtype=float) * 0.4 + 25.0, 25.0, 260.0)
        color = "#B0B7C3" if int(cid) == -1 else palette[idx % len(palette)]
        lbl = f"Other (n={len(sub)})" if int(cid) == -1 else f"Cluster {int(cid) + 1} (n={len(sub)})"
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

    draw_line("C109 YouTube / X Analytics & MLOps Studio レポート", size=15, step=22)
    draw_line(f"出力日時: {now}", size=9, step=20)
    draw_line("1. エグゼクティブ・サマリー", size=12, step=18)
    draw_line(f"・対象コメント総数: {len(df):,} 件 / 抽出クラスター数: {df['cluster'].nunique() if len(df) else 0}")
    draw_line(f"・ポジのみ: {pos_rate:.1f}% / ネガのみ: {neg_rate:.1f}% / 両方(混在): {both_rate:.1f}%", step=22)
    draw_line("2. A/B テスト ＆ 統計検定結果", size=12, step=18)
    draw_line(f"・採用回数: QLoRA {ab_stats['qlora_wins']} 回 / Gemini {ab_stats['gemini_wins']} 回")
    draw_line(f"・判定: {ab_stats['verdict_ja']}")
    draw_line(f"・カイ二乗 p 値: {ab_stats['chi2_p_value']} / 厳密二項 p 値: {ab_stats['binom_p_value']}", step=22)
    draw_line("3. 上位エンゲージメントコメント（Top 5）", size=12, step=18)
    for idx, (_, row) in enumerate(df.sort_values("like_count", ascending=False).head(5).iterrows(), start=1):
        label = str(row.get("cluster_label", f"クラスター{int(row.get('cluster', 0)) + 1}"))
        snippet = str(row["text"]).replace("\n", " ")[:44]
        draw_line(f"{idx}. [{label}] (いいね:{int(row['like_count'])}) {snippet}", size=9, step=15)

    c.save()
    return buf.getvalue()


def answer_guide_bot(query: str) -> str:
    q = query.lower()
    if "島" in q or "umap" in q or "クラスター" in q or "散布図" in q or "軸" in q:
        return "メイン画面では『話題の近さマップ』と『反応マップ』を切替できます。上位コメント表の行をクリックすると返信上位3件とクラスター内容のAI要約全文が表示されます。"
    if "pulp" in q or "遺伝" in q or "最適" in q or "代表" in q or "記憶" in q or "推薦" in q:
        return "パネル2で代表コメントの選出条件（PuLP/GA）とコメント推薦機能の学習をまとめて調整できます。好みを記憶すると次回以降もデフォルト適用されます。"
    if "a/b" in q or "ab" in q or "ベイズ" in q or "要約" in q or "p値" in q or "料金" in q:
        return "パネル1で採用回数が多いモデルが自動でメイン表の『クラスター内容のAI要約モデル』列へ反映されます。無料枠・ローカル処理のため課金は発生しません。"
    if "ペルソナ" in q or "多言語" in q or "海外" in q:
        return "左サイドバーの「ファンペルソナ AI」と「多言語・文化文脈ナビ」から、仮想インタビューや海外スラング解説を無料で利用できます。"
    if "レポート" in q or "pdf" in q or "png" in q or "保存" in q or "プレビュー" in q:
        return "左サイドバーの「分析結果の出力・保存」から、画面中央のプレビューで中身を確認したうえで Markdown・PDF・300DPI PNG を保存できます。"
    return "知りたい機能名（例: `2軸の意味` / `料金` / `p値とは` / `プレビュー`）を入力してください（無料）。"


def _set_sidebar_panel(name: str) -> None:
    st.session_state["active_sidebar_panel"] = name


def _set_main_panel_ab() -> None:
    st.session_state["active_main_panel"] = "ab"


@st.dialog("📋 分析結果の出力プレビュー", width="large")
def _open_export_preview_dialog(report_md: str, png_bytes: bytes | None, df: pd.DataFrame, stats: dict[str, Any]) -> None:
    pt1, pt2, pt3 = st.tabs(["📄 Markdown プレビュー", "🖼️ 300DPI PNG 画像プレビュー", "📕 PDF 収録構成"])
    with pt1:
        st.markdown(report_md)
    with pt2:
        if png_bytes:
            st.image(png_bytes, caption="出力される高解像度 PNG（300 DPI）", width="stretch")
        else:
            st.info("まだ PNG が生成されていません。サイドバーの「🔄 PDF / PNG を生成」ボタンを押してから再度プレビューを開くと確認できます。")
    with pt3:
        st.markdown(
            f"**PDF に出力される内容サマリー**\n"
            f"- 対象コメント総数: `{len(df):,} 件` / クラスター数: `{df['cluster'].nunique() if len(df) else 0}`\n"
            f"- A/B テスト結果: `QLoRA {stats['qlora_wins']}回` vs `Gemini {stats['gemini_wins']}回`（判定: `{stats['verdict_ja']}`）\n"
            f"- 上位エンゲージメントコメント Top 5（日本語フォント対応 A4 レポート）"
        )


def render_sidebar_export_and_guide(df: pd.DataFrame) -> None:
    _init_ab_state()
    stats = compute_ab_statistics(st.session_state["ab_logs"])

    st.sidebar.divider()
    st.sidebar.markdown("**③ 出力・ヘルプ**")
    render_hover_tip(
        "出力・保存の概要（ホバー）",
        "現在の分析結果を Markdown・日本語PDF・300DPI高画質PNG として保存でき、保存前にプレビュー確認も可能です。",
        target=st.sidebar,
    )
    with st.sidebar.expander(
        "📥 分析結果の出力・保存 (MD / PDF / PNG)",
        expanded=(st.session_state.get("active_sidebar_panel") == "export"),
    ):
        selected_sections = st.multiselect(
            "Markdown に含める項目",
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

        if st.button(
            "👁️ 出力内容をプレビュー確認",
            key="btn_preview_exports",
            width="stretch",
            on_click=_set_sidebar_panel,
            args=("export",),
            help="ダウンロードする前に、Markdownや生成済みPNG画像の中身を画面中央の大きなウィンドウで確認します。",
        ):
            _open_export_preview_dialog(report_md, st.session_state.get("cached_png_bytes"), df, stats)

        st.download_button(
            label="📄 Markdown をすぐ保存",
            data=report_md.encode("utf-8"),
            file_name="c109_analytics_report.md",
            mime="text/markdown",
            width="stretch",
            key="sb_dl_md",
        )

        if st.button(
            "🔄 現在の分析結果で PDF / PNG を生成",
            key="btn_generate_exports",
            type="primary",
            width="stretch",
            on_click=_set_sidebar_panel,
            args=("export",),
        ):
            with st.spinner("PDF ＆ 高解像度 PNG (300DPI) を生成中..."):
                st.session_state["cached_pdf_bytes"] = generate_pdf_report(df, stats)
                st.session_state["cached_png_bytes"] = generate_highres_png(df, stats)
                st.session_state["cached_export_time"] = datetime.datetime.now().strftime("%H:%M:%S")

        if "cached_pdf_bytes" in st.session_state and "cached_png_bytes" in st.session_state:
            st.caption(f"✅ 生成済み（{st.session_state.get('cached_export_time', '')} 時点）")
            st.download_button(
                label="📕 日本語 PDF を保存",
                data=st.session_state["cached_pdf_bytes"],
                file_name="c109_analytics_report.pdf",
                mime="application/pdf",
                width="stretch",
                key="sb_dl_pdf",
            )
            st.download_button(
                label="🖼️ 高解像度 PNG を保存 (300DPI)",
                data=st.session_state["cached_png_bytes"],
                file_name="c109_analytics_300dpi.png",
                mime="image/png",
                width="stretch",
                key="sb_dl_png",
            )

    if "sb_guide_input" not in st.session_state:
        st.session_state["sb_guide_input"] = ""

    render_hover_tip(
        "操作ガイドの概要（ホバー）",
        "画面の用語や使い方が分からないとき、日本語で質問すると完全無料で即座に解説を返します。",
        target=st.sidebar,
    )
    with st.sidebar.expander(
        "❓ 操作ガイド Q&A ボット (無料)",
        expanded=(st.session_state.get("active_sidebar_panel") == "qa"),
    ):
        guide_q = st.text_input(
            "知りたい用語や使い方を入力",
            placeholder="例: 2軸の意味 / 料金 / p値とは",
            key="sb_guide_input",
            on_change=_set_sidebar_panel,
            args=("qa",),
        )
        if guide_q.strip():
            st.info(answer_guide_bot(guide_q))


def render_ab_inline_section(df: pd.DataFrame) -> None:
    """パネル①：AI要約モデルの選考"""
    _init_ab_state()
    service_url = st.session_state.get("cloud_run_url", "")
    id_token = st.session_state.get("cloud_run_token", "")

    _, active_name, _ = get_active_summary_model_and_map(df)
    st.info(f"✨ **下記で採用回数が多い方が自動でメイン表の『クラスター内容のAI要約モデル』列へ切り替わります**（現在適用中: `{active_name}`）")
    st.caption("💰 **料金について：** QLoRA（独自軽量AI）は無料・ローカル処理、Gemini も無料枠／ローカル代替で動作するため、この画面を使っても**利用者に課金は一切発生しません**。")

    blind_mode = st.toggle(
        "🕶️ ブラインドモード（モデル名を隠してモデル X / Y として公平比較する）",
        value=False,
        key="ab_blind_mode",
        on_change=_set_main_panel_ab,
        help="オンにするとAIの名前を隠して先入観なしで比較できます（統計評価のブラインドA/Bテスト用）。",
    )

    pairs = build_dynamic_blind_pairs(df)
    swapped = st.session_state["ab_order_swapped"] if blind_mode else False
    arm_left = "gemini_api" if swapped else "qlora_local"
    arm_right = "qlora_local" if swapped else "gemini_api"

    topic_names = [p["topic"] for p in pairs]
    sel_col, rst_col = st.columns([4, 1])
    with sel_col:
        default_idx = st.session_state["ab_pair_idx"] % len(pairs)
        chosen_topic = st.selectbox(
            "要約比較したいクラスターを選択",
            topic_names,
            index=default_idx,
            key="ab_topic_select",
            on_change=_set_main_panel_ab,
        )
    with rst_col:
        st.write("")
        if st.button("🔄 採用履歴リセット", key="btn_reset_ab", width="stretch", on_click=_set_main_panel_ab):
            st.session_state["ab_logs"] = []
            st.rerun()

    pair = next((p for p in pairs if p["topic"] == chosen_topic), pairs[0])

    left_title = "モデル X の要約" if blind_mode else "QLoRA の要約（独自軽量AI・無料）"
    right_title = "モデル Y の要約" if blind_mode else "Gemini の要約（商用AI・無料枠対応）"
    left_btn_lbl = "モデル X の要約を採用" if blind_mode else "QLoRAの要約を採用"
    right_btn_lbl = "モデル Y の要約を採用" if blind_mode else "Geminiの要約を採用"

    c_left, c_right = st.columns(2)
    with c_left:
        st.info(f"**{left_title}**\n\n{pair[arm_left]}")
        vote_left = st.button(left_btn_lbl, key="vote_left", type="primary", width="stretch", on_click=_set_main_panel_ab)
    with c_right:
        st.info(f"**{right_title}**\n\n{pair[arm_right]}")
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
        st.session_state["ab_last_msg"] = f"採用を記録しました！ 勝者: `{winner}`（対抗: `{loser}`）｜{sync_msg}｜CT保存: `{ct_res['bigquery']['status']}`"
        st.session_state["ab_pair_idx"] += 1
        st.session_state["ab_order_swapped"] = random.choice([True, False])

    if st.session_state.get("ab_last_msg") and st.session_state["ab_logs"]:
        st.success(st.session_state["ab_last_msg"])

    stats = compute_ab_statistics(st.session_state["ab_logs"])
    m1, m2, m3 = st.columns([1, 1, 2])
    m1.metric("QLoRA採用回数", f"{stats['qlora_wins']} 回")
    m2.metric("Gemini採用回数", f"{stats['gemini_wins']} 回")
    m3.metric("実力差の判定", stats["verdict_ja"])

    with st.container(border=True):
        st.markdown("**🚦 モデル切替サイン（リード率 ＆ 統計的確証度）**")
        st.info(f"**運用おすすめアクション:** {stats['action_guide']}")

        s1, s2 = st.columns(2)
        with s1:
            st.metric(
                "現時点のリード率（ベイズ優勢度）",
                f"QLoRA {stats['prob_qlora_better']}% vs Gemini {stats['prob_gemini_better']}%",
                help="今の採用結果だけを見たときに『どちらのAIの方が優秀そうか』をパーセントで示した勢いメーターです。",
            )
            st.caption(
                "💬 **例えるなら：** 「今のところ 7 対 3 で A 案の方が人気だね！」という**現時点の勝ち負けの勢い**です。"
            )
        with s2:
            if stats["small_sample_warning"]:
                st.metric(
                    "現時点のリード率の信用度",
                    f"p = {stats['binom_p_value']}（厳密二項検定）",
                    help="採用10回未満のため厳密二項検定で算出しています。0.05未満になると偶然ではない確証になります。",
                )
                st.caption(f"（参考：カイ二乗適合度 p値 = {stats['chi2_p_value']}）")
            else:
                st.metric(
                    "現時点のリード率の信用度",
                    f"p = {stats['chi2_p_value']}（カイ二乗適合度）",
                    help="採用10回以上のためカイ二乗適合度検定で算出しています。0.05未満になると偶然ではない確証になります。",
                )
                st.caption(f"（参考：厳密二項検定 p値 = {stats['binom_p_value']}）")
            st.caption(
                "💬 **例えるなら：** 「3回じゃんけんして2回勝っただけなら偶然かも？ でも10回やって8回勝ったら実力だね！」を見極める誤判定ブレーキです。"
                "**0.05 未満**になったら『もうまぐれじゃないから現時点のリード率を信用して良い』サインになります。"
            )

        top_label = df["cluster_label"].mode().iloc[0] if "cluster_label" in df.columns and len(df) else "ライブ演出"
        sdxl_prompt = (
            f"anime key visual concept art inspired by '{top_label}', "
            "cinematic stage lighting, elegant Japanese traditional motif accents, "
            "high detail, vibrant crowd energy, masterpiece, 8k"
        )
        st.text_area(
            "🎨 Colab SDXL コンセプトビジュアル用プロンプト（Phase 5 将来拡張）",
            value=sdxl_prompt,
            height=70,
        )
        st.caption(
            "※ **これは何？** 一番盛り上がっている話題をもとに、画像生成AI（Google Colab の Stable Diffusion XL）で企画書の表紙やイメージ画を作りたいときにコピペして使える英語の指示文です。使わなくても通常の分析には影響しません。"
        )


def render_ab_report_tab(df: pd.DataFrame) -> None:
    render_ab_inline_section(df)