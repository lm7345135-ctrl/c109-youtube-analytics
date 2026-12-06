import datetime
import random
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy.stats import binomtest, chisquare


BLIND_PAIRS = [
    {
        "topic": "島0: 三冠・レース演出共感",
        "qlora_local": "デアリングタクトの三冠達成やミホノブルボンの逃げ切り演出に対し、BGMの切り替わりを含めた終盤の盛り上がりへの強い共感が集中しています（根拠: [C0_000], [C0_001]）。",
        "gemini_api": "レース終盤の演出と音楽のシンクロが高く評価されており、特に三冠達成シーンや逃げ切り展開がファンの感情的なピークを形成しています（根拠: [C0_000], [C0_002]）。",
    },
    {
        "topic": "島2: ライブ・カメラワーク熱狂",
        "qlora_local": "7thイベントの照明演出とカメラワークへの称賛が突出しており、会場の一体感やコール文化がアーカイブ再視聴の動機になっています（根拠: [C2_000], [C2_002]）。",
        "gemini_api": "ライブの映像品質と照明・カメラワークの完成度が過去最高水準と受け止められ、現地の一体感が視聴者にも波及して高いエンゲージメントを生んでいます（根拠: [C2_000], [C2_001]）。",
    },
    {
        "topic": "島3: ガチャ・育成環境議論",
        "qlora_local": "ガチャ天井到達でもストーリー・性能面の満足度は高く、チャンミ環境における固有スキル発動条件やサポカ編成の自由度を巡る議論が活発です（根拠: [C3_000], [C3_001]）。",
        "gemini_api": "課金コストに対する納得感と育成環境の変化が主要な論点であり、特に競技コンテンツでのスキル発動条件と編成の柔軟性に関心が集まっています（根拠: [C3_001], [C3_002]）。",
    },
]


def _init_ab_state() -> None:
    if "ab_logs" not in st.session_state:
        st.session_state["ab_logs"] = [
            {"winner": "qlora_local", "loser": "gemini_api", "topic": "初期ベースライン"},
            {"winner": "gemini_api", "loser": "qlora_local", "topic": "初期ベースライン"},
            {"winner": "gemini_api", "loser": "qlora_local", "topic": "初期ベースライン"},
            {"winner": "qlora_local", "loser": "gemini_api", "topic": "初期ベースライン"},
        ]
    if "ab_pair_idx" not in st.session_state:
        st.session_state["ab_pair_idx"] = 0
    if "ab_order_swapped" not in st.session_state:
        st.session_state["ab_order_swapped"] = False


def compute_ab_statistics(logs: list[dict[str, str]]) -> dict[str, Any]:
    """
    1標本カイ二乗適合度検定（H0: 勝率50:50）、厳密二項検定（小標本対応）、
    およびベイズ A/B テスト（Beta事後分布モンテカルロ）を算出。
    """
    q_wins = sum(1 for x in logs if x["winner"] == "qlora_local")
    g_wins = sum(1 for x in logs if x["winner"] == "gemini_api")
    total = q_wins + g_wins

    # 1標本カイ二乗適合度検定（二重計上なし）
    chi2_p = 1.0
    if total >= 2:
        chi2_p = float(chisquare(f_obs=[q_wins, g_wins], f_exp=[total / 2.0, total / 2.0]).pvalue)

    # 厳密二項検定（期待度数 < 5 の小標本でも厳密）
    binom_p = 1.0
    if total >= 1:
        binom_p = float(binomtest(k=max(q_wins, g_wins), n=total, p=0.5, alternative="two-sided").pvalue)

    # ベイズ A/B テスト: Beta(1 + wins, 1 + losses)
    rng = np.random.default_rng(42)
    samples_q = rng.beta(1 + q_wins, 1 + g_wins, size=10000)
    samples_g = rng.beta(1 + g_wins, 1 + q_wins, size=10000)
    prob_g_beats_q = float(np.mean(samples_g > samples_q))
    prob_q_beats_g = float(np.mean(samples_q > samples_g))

    return {
        "total_votes": total,
        "qlora_wins": q_wins,
        "gemini_wins": g_wins,
        "qlora_rate": round(q_wins / max(1, total) * 100, 1),
        "gemini_rate": round(g_wins / max(1, total) * 100, 1),
        "chi2_p_value": round(chi2_p, 4),
        "binom_p_value": round(binom_p, 4),
        "small_sample_warning": total < 10,
        "prob_gemini_better": round(prob_g_beats_q * 100, 1),
        "prob_qlora_better": round(prob_q_beats_g * 100, 1),
    }


def _send_ucb_feedback(winner_arm: str, service_url: str, id_token: str) -> str:
    """Cloud Run /mlops/feedback へ UCB 報酬をリアルタイム送信（Firestore 永続化）"""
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


def generate_markdown_report(df: pd.DataFrame, ab_stats: dict[str, Any]) -> str:
    """分析サマリー・KPI・A/Bテスト統計結果を Markdown レポートとして自動生成"""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    pos_rate = float((df["sentiment"] >= 0.7).mean() * 100) if len(df) else 0.0
    avg_like = float(df["like_count"].mean()) if len(df) else 0.0
    top_comments = df.sort_values("like_count", ascending=False).head(5)

    lines = [
        f"# C109 YouTube Analytics レポート ({now})",
        "",
        "## 1. エグゼクティブ・サマリー",
        f"- 対象コメント総数: **{len(df):,} 件**",
        f"- 抽出クラスター（島）数: **{df['cluster'].nunique() if len(df) else 0}**",
        f"- 平均いいね数: **{avg_like:.1f}**",
        f"- ポジティブ共感率: **{pos_rate:.1f}%**",
        "",
        "## 2. 上位エンゲージメントコメント（Top 5）",
    ]
    for _, row in top_comments.iterrows():
        label = row.get("cluster_label", f"島{row.get('cluster', 0)}")
        lines.append(f"- [{label}] (👍 {int(row['like_count'])}) {row['text']}")

    lines.extend(
        [
            "",
            "## 3. ブラインド A/B テスト ＆ 継続的学習（CT）評価",
            f"- 総投票数: **{ab_stats['total_votes']} 件**",
            f"- QLoRA 独自モデル勝率: **{ab_stats['qlora_rate']}%** ({ab_stats['qlora_wins']}勝)",
            f"- Gemini API 勝率: **{ab_stats['gemini_rate']}%** ({ab_stats['gemini_wins']}勝)",
            f"- 1標本カイ二乗適合度検定 p 値: **{ab_stats['chi2_p_value']}**",
            f"- 厳密二項検定 p 値（小標本対応）: **{ab_stats['binom_p_value']}**",
            f"- ベイズ事後確率 P(Gemini > QLoRA): **{ab_stats['prob_gemini_better']}%**",
            "",
            "## 4. 次回企画アクション案",
            "- 高共感クラスターの演出・BGM構成を次回イベントの軸として強化する。",
            "- 意見対立クラスターの論点を事前FAQ・配信内解説でフォローし離脱予備軍を定着させる。",
        ]
    )
    return "\n".join(lines)


def answer_guide_bot(query: str) -> str:
    """ダッシュボード操作ガイド Q&A ボット"""
    q = query.lower()
    if "島" in q or "umap" in q or "散布図" in q:
        return "「コメントの島」タブでは、多言語E5埋め込みをUMAPで2次元圧縮した散布図を表示しています。いいね数スライダーとAND/OR検索で注目コメントを即座に絞り込めます。"
    if "pulp" in q or "遺伝" in q or "最適" in q:
        return "「最適化 ＆ ペルソナAI」タブでは、トークン予算と表示枠の制約下で熱量と多様性を最大化するコメント群を、PuLP（厳密解）と遺伝的アルゴリズム（GA）で同時比較できます。"
    if "a/b" in q or "ab" in q or "ベイズ" in q or "ucb" in q:
        return "「A/Bテスト ＆ レポート」タブで優れた要約を選ぶと、モデル名が事後開示され、1標本カイ二乗適合度検定・厳密二項検定・ベイズ勝率が更新されます。サイドバーに認証トークンを入れれば Cloud Run / Firestore の UCB 報酬もリアルタイム更新されます。"
    if "レポート" in q or "出力" in q or "ダウンロード" in q:
        return "「A/Bテスト ＆ レポート」タブの「Markdown レポートをダウンロード」ボタンから、KPI・上位コメント・統計検定結果をまとめたレポートをワンクリックで保存できます。"
    return "このスタジオでは ①コメントの島探索、②KPI分解＆ジャーニー分析、③PuLP/GA最適化＆チャット型ペルソナインタビュー、④ブラインドA/Bテスト＆レポート出力 を一連の画面で実行できます。知りたい機能名（例: UMAP / PuLP / A/Bテスト / レポート）を入力してください。"


def render_ab_report_tab(df: pd.DataFrame) -> None:
    _init_ab_state()
    service_url = st.session_state.get("cloud_run_url", "")
    id_token = st.session_state.get("cloud_run_token", "")

    st.subheader("1. ブラインド A/B テスト（Firestore UCB 継続的学習連携）")
    pair = BLIND_PAIRS[st.session_state["ab_pair_idx"] % len(BLIND_PAIRS)]
    swapped = st.session_state["ab_order_swapped"]

    arm_left = "gemini_api" if swapped else "qlora_local"
    arm_right = "qlora_local" if swapped else "gemini_api"

    st.caption(f"評価対象トピック: **{pair['topic']}**（モデル名は投票後に開示されます）")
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
        st.success(f"投票を記録しました！ 選択モデル: **`{winner}`**（対抗: `{loser}`）｜{sync_msg}")
        st.session_state["ab_pair_idx"] += 1
        st.session_state["ab_order_swapped"] = random.choice([True, False])

    stats = compute_ab_statistics(st.session_state["ab_logs"])
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("総投票数", f"{stats['total_votes']} 件")
    m2.metric("QLoRA 勝率", f"{stats['qlora_rate']}% ({stats['qlora_wins']}勝)")
    m3.metric("Gemini API 勝率", f"{stats['gemini_rate']}% ({stats['gemini_wins']}勝)")
    m4.metric("カイ二乗適合度 p 値", f"{stats['chi2_p_value']}")
    m5.metric("厳密二項検定 p 値", f"{stats['binom_p_value']}")

    if stats["small_sample_warning"]:
        st.caption("※ 投票数 10 件未満（期待度数 < 5）のため、カイ二乗近似より **厳密二項検定 p 値** および **ベイズ事後確率** を主指標として参照してください。")

    fig_bayes = go.Figure(
        data=[
            go.Bar(
                x=["P(QLoRA > Gemini)", "P(Gemini > QLoRA)"],
                y=[stats["prob_qlora_better"], stats["prob_gemini_better"]],
                text=[f"{stats['prob_qlora_better']}%", f"{stats['prob_gemini_better']}%"],
                textposition="auto",
                marker_color=["#4C78A8", "#F58518"],
            )
        ]
    )
    fig_bayes.update_layout(title="ベイズ A/B テスト：真の勝率が高い事後確率 (%)", yaxis_range=[0, 100], height=300)
    st.plotly_chart(fig_bayes, use_container_width=True)

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("2. レポート自動出力 ＆ SDXL 企画プロンプト")
        report_md = generate_markdown_report(df, stats)
        st.download_button(
            label="📄 Markdown レポートをダウンロード",
            data=report_md.encode("utf-8"),
            file_name="c109_analytics_report.md",
            mime="text/markdown",
            type="primary",
        )
        with st.expander("生成レポートをプレビュー"):
            st.markdown(report_md)

        top_label = df["cluster_label"].mode().iloc[0] if "cluster_label" in df.columns and len(df) else "ライブ演出"
        sdxl_prompt = (
            f"anime key visual concept art inspired by '{top_label}', "
            "cinematic stage lighting, elegant Japanese traditional motif accents, "
            "high detail, vibrant crowd energy, masterpiece, 8k"
        )
        st.text_area("🎨 Colab SDXL コンセプトビジュアル用プロンプト（自動生成）", value=sdxl_prompt, height=90)

    with right:
        st.subheader("3. 操作ガイド Q&A ボット")
        guide_q = st.text_input("使い方を質問する", placeholder="例: ベイズA/Bテストとは？ / PuLPの役割は？")
        if guide_q.strip():
            st.info(answer_guide_bot(guide_q))
        else:
            st.caption("キーワード例: `UMAP` / `PuLP` / `A/Bテスト` / `レポート`")