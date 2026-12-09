import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = ROOT_DIR / "streamlit_app"
APP_FILE = APP_DIR / "app.py"


def test_streamlit_app_files_exist():
    """Step 4 の構成ファイルと独立 requirements.txt が存在すること"""
    assert APP_FILE.exists()
    assert (APP_DIR / "requirements.txt").exists()
    assert (APP_DIR / "optimizers.py").exists()
    assert (APP_DIR / "persona_ai.py").exists()
    assert (APP_DIR / "ab_testing_report.py").exists()
    assert (APP_DIR / "nlp_analysis.py").exists()
    assert (APP_DIR / "data_sources.py").exists()


def test_ab_statistics_no_double_counting():
    """1標本カイ二乗適合度検定と厳密二項検定が二重計上なく正しく計算されること"""
    pytest.importorskip("scipy")
    pytest.importorskip("streamlit")
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from ab_testing_report import compute_ab_statistics

    logs = [{"winner": "gemini_api", "loser": "qlora_local"}] * 8 + [
        {"winner": "qlora_local", "loser": "gemini_api"}
    ] * 2
    stats = compute_ab_statistics(logs)
    assert stats["total_votes"] == 10
    assert stats["small_sample_warning"] is False
    assert 0.05 <= stats["chi2_p_value"] <= 0.07
    assert 0.10 <= stats["binom_p_value"] <= 0.12


def test_pdf_and_highres_png_export():
    """日本語 PDF および高解像度 PNG（300 DPI）が有効なバイナリとして生成されること"""
    pytest.importorskip("reportlab")
    pytest.importorskip("matplotlib")
    pytest.importorskip("streamlit")
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from ab_testing_report import compute_ab_statistics, generate_highres_png, generate_pdf_report
    import app

    df, _, _ = app.load_cluster_dataset()
    stats = compute_ab_statistics([{"winner": "qlora_local", "loser": "gemini_api"}] * 3)

    pdf_bytes = generate_pdf_report(df, stats)
    png_bytes = generate_highres_png(df, stats)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 10000


def test_multilingual_langdetect_and_cultural_context():
    """langdetect で英語・韓国語・繁体字を正しく判定し文化解説を返せること"""
    pytest.importorskip("langdetect")
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from persona_ai import analyze_multilingual_comment

    en = analyze_multilingual_comment("The stage lighting gave me chills, next level!")
    ko = analyze_multilingual_comment("이번 라이브 연출 진짜 미쳤다 소름 돋아서 눈물 ㅠㅠ")
    tw = analyze_multilingual_comment("這次的舞台演出跟服裝設計真的太神了！起雞皮疙瘩！")

    assert en["lang_code"] == "en"
    assert ko["lang_code"] == "ko"
    assert tw["lang_code"].startswith("zh")
    assert len(en["cultural_note"]) > 10
    assert len(ko["cultural_note"]) > 10
    assert len(tw["cultural_note"]) > 10


def test_qa_player_bot_full_journey():
    """Streamlit AppTest による QA 自動巡回プレイヤーボット（記憶学習・UCB・A/B投票）"""
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    pytest.importorskip("scipy")
    from streamlit.testing.v1 import AppTest

    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))

    at = AppTest.from_file(str(APP_FILE), default_timeout=60)
    at.run()
    assert not at.exception, f"初期起動で例外発生: {at.exception}"

    # 選出バランス記憶学習ボタンのテスト
    before_saved = int(at.session_state["portfolio_pref"]["saved_count"])
    pref_btns = [b for b in at.button if b.key == "btn_save_portfolio_pref"]
    assert len(pref_btns) == 1
    pref_btns[0].click().run()
    assert not at.exception
    assert at.session_state["portfolio_pref"]["saved_count"] == before_saved + 1

    # UCB クリック学習ボタンのテスト
    fb_btns = [b for b in at.button if b.key == "btn_island_feedback"]
    assert len(fb_btns) == 1
    fb_btns[0].click().run()
    assert not at.exception
    assert sum(v["clicks"] for v in at.session_state["island_feedback"].values()) == 1

    # A/B テスト投票のテスト
    initial_votes = len(at.session_state["ab_logs"])
    vote_btns = [b for b in at.button if b.key == "vote_left"]
    assert len(vote_btns) == 1
    vote_btns[0].click().run()
    assert not at.exception
    assert len(at.session_state["ab_logs"]) == initial_votes + 1


def test_context_sentiment_negation_and_adversative():
    """否定反転・逆接・スラングを文脈精査してポジネガ分離できること"""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from nlp_analysis import score_context_sentiment

    pos = score_context_sentiment("今回のライブ演出は本当に神回で鳥肌が立った！")
    neg = score_context_sentiment("期待してたけど、課金圧がきつくて正直改悪で最悪だった")
    flipped = score_context_sentiment("全然最高じゃないし、良くない")

    assert pos["polarity"] == "positive"
    assert neg["polarity"] == "negative"
    assert flipped["neg_score"] > flipped["pos_score"]


def test_dynamic_recluster_and_similarity_threshold():
    """クラスター数と文脈類似度閾値で動的に再クラスタリングできること"""
    pytest.importorskip("sklearn")
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import pandas as pd
    from nlp_analysis import recluster_with_constraints

    df = pd.DataFrame(
        {
            "comment_id": [f"T{i}" for i in range(12)],
            "text": [
                "ライブ演出と照明が最高", "ライブのカメラワーク神", "ライブ音響が鳥肌",
                "ガチャ天井で爆死した", "ガチャ確率と課金圧きつい", "ガチャ更新が気になる",
                "勝負服のデザインが雅", "衣装の和風モチーフ美しい", "勝負服の色使い好き",
                "abcdefg12345", "zzzzz99999", "全く無関係な文字列テスト",
            ],
            "like_count": [100] * 12,
            "reply_count": [1] * 12,
        }
    )
    res = recluster_with_constraints(df, n_clusters=3, min_similarity=0.75)
    assert "context_similarity" in res.columns
    assert {"umap_x", "umap_y", "cluster_label"}.issubset(res.columns)
    assert -1 in set(res["cluster"].tolist())


def test_x_dom_json_upload_and_top3_replies():
    """X 拡張機能の DOM 抽出 JSON と返信上位3件のパースが正常動作すること"""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from data_sources import parse_x_dom_upload
    from nlp_analysis import parse_top_replies

    sample = [
        {
            "tweet_id": "X001",
            "text": "新イベントの演出が最高すぎる！",
            "like_count": 320,
            "reply_count": 4,
            "top_replies": [
                {"text": "返信A", "like_count": 5},
                {"text": "返信B（1位）", "like_count": 50},
                {"text": "返信C（2位）", "like_count": 30},
                {"text": "返信D（3位）", "like_count": 15},
            ],
        }
    ]
    df_x, msg = parse_x_dom_upload(json.dumps(sample).encode("utf-8"), "x_dom.json", "X検索")
    assert len(df_x) == 1
    assert "読込成功" in msg

    top3 = parse_top_replies(df_x.iloc[0]["top_replies"], max_n=3)
    assert len(top3) == 3
    assert [r["like_count"] for r in top3] == [50, 30, 15]


def test_posting_style_multifaceted_classification():
    """投稿スタイル多面定量分類がタイムスタンプ・長文・議論・批判を正しく分類すること"""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import pandas as pd
    from nlp_analysis import classify_posting_styles, enrich_sentiment_columns

    df = pd.DataFrame(
        {
            "text": [
                "1:23:45 ここ鳥肌立った",
                "次回イベントの開催日程っていつ発表されますか？",
                "今回の演出は照明とカメラワークの連動が緻密で、特にサビ前の静寂から一気に光が広がる構成が過去最高に完成度が高いと感じました。",
                "課金圧がきつくて改悪で最悪だった",
            ],
            "like_count": [50, 10, 80, 5],
            "reply_count": [0, 3, 0, 0],
        }
    )
    out = classify_posting_styles(enrich_sentiment_columns(df))
    styles = out["posting_style"].tolist()
    assert "タイムスタンプ" in styles[0]
    assert "議論" in styles[1]
    assert "長文" in styles[2]
    assert "批判" in styles[3]


def test_three_slot_keyword_filter_and_or():
    """キーワード3枠の AND / OR 検索が正しく絞り込めること"""
    pytest.importorskip("streamlit")
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import pandas as pd
    import app

    df = pd.DataFrame(
        {
            "text": ["ライブ演出が神", "ライブの声優が最高", "ガチャ天井きつい"],
            "like_count": [100, 50, 20],
            "reply_count": [1, 0, 2],
        }
    )
    res_and = app.filter_comments_three_slots(df, 0, 0, ["ライブ", "演出", ""], "AND")
    res_or = app.filter_comments_three_slots(df, 0, 0, ["演出", "ガチャ", ""], "OR")
    assert len(res_and) == 1
    assert len(res_or) == 2

def test_top_comments_balanced_guarantees_all_clusters():
    """上位エンゲージメントコメントが各クラスターから最低1件以上を必ず含むこと"""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import pandas as pd
    from nlp_analysis import select_top_comments_balanced

    df = pd.DataFrame(
        {
            "cluster": [0] * 10 + [1, 2],
            "like_count": [500, 450, 400, 350, 300, 250, 200, 150, 100, 50, 5, 2],
            "text": [f"コメント{i}" for i in range(12)],
        }
    )
    top = select_top_comments_balanced(df, top_n=5)
    assert len(top) == 5
    assert {0, 1, 2}.issubset(set(top["cluster"].tolist()))


def test_ab_action_guide_go_and_wait_signs():
    """採用履歴に応じて GO サインと待機サインが正しく出し分けられること"""
    pytest.importorskip("scipy")
    pytest.importorskip("streamlit")
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from ab_testing_report import compute_ab_statistics

    wait_stats = compute_ab_statistics([{"winner": "qlora_local", "loser": "gemini_api"}] * 2)
    go_stats = compute_ab_statistics([{"winner": "gemini_api", "loser": "qlora_local"}] * 8)

    assert "待機" in wait_stats["action_guide"]
    assert "GOサイン" in go_stats["action_guide"]

def test_umap_axis_topic_labels_and_keyword_island_names():
    """UMAP の横軸・縦軸に具体的な話題名が生成され、入力キーワードが島ラベルへ反映されること"""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import pandas as pd
    from nlp_analysis import apply_keyword_island_labels, describe_umap_axes

    df = pd.DataFrame(
        {
            "cluster": [0, 0, 1, 1],
            "umap_x": [-2.0, -1.5, 2.0, 2.5],
            "umap_y": [-1.0, 2.0, -1.5, 1.8],
            "text": [
                "ライブ演出と照明が最高",
                "ライブ演出のカメラワーク神",
                "ガチャ天井と課金圧がきつい",
                "ガチャ確率の議論が熱い",
            ],
        }
    )
    x_lbl, y_lbl = describe_umap_axes(df)
    assert "左：" in x_lbl and "右：" in x_lbl
    assert "下：" in y_lbl and "上：" in y_lbl

    labeled = apply_keyword_island_labels(df, per_cluster_keywords={0: ["ライブ", "演出", "照明"]})
    c0_label = labeled[labeled["cluster"] == 0]["cluster_label"].iloc[0]
    assert "ライブ・演出・照明" in c0_label

def test_reply_sample_dataset_and_hover_wrap():
    """返信付き体験サンプルにいいね上位3件の返信が含まれ、ホバー折り返しが機能すること"""
    pytest.importorskip("streamlit")
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import app
    from nlp_analysis import parse_top_replies

    sample_df = app.build_sample_dataset_with_replies()
    assert len(sample_df) >= 10
    top3 = parse_top_replies(sample_df.iloc[0]["top_replies"], max_n=3)
    assert len(top3) == 3
    assert top3[0]["like_count"] >= top3[1]["like_count"] >= top3[2]["like_count"]

    wrapped = app._wrap_hover_text("あ" * 70, width=30)
    assert "<br>" in wrapped

def test_hover_popup_html_and_stage_top3():
    """ホバー返信ポップアップHTMLとAI要約列、傾向ワード象徴×上位3件抽出が正常動作すること"""
    pytest.importorskip("streamlit")
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import app

    sample_df = app.build_sample_dataset_with_replies()
    html_out = app.build_hover_popup_ranking_html(sample_df.head(2), {"島0": "テスト要約文"})
    assert "c109-popup" in html_out
    assert "返信上位 3 件" in html_out

    top3 = app.select_stage_representative_top3(sample_df, ["演出", "ライブ"], top_n=3)
    assert len(top3) == 3

def test_ucb_learning_similarity_boost_and_toggles():
    """学習した島と似た特徴の島に類似ブーストが波及し、全体OFF・個別除外で無効化できること"""
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import pandas as pd
    from optimizers import compute_learning_comment_boost, recommend_islands_bayesian

    df = pd.DataFrame(
        {
            "cluster": [0, 0, 1, 1, 2, 2],
            "cluster_label": ["島0: ライブ演出", "島0: ライブ演出", "島1: ライブ照明", "島1: ライブ照明", "島2: ガチャ課金", "島2: ガチャ課金"],
            "like_count": [100, 90, 100, 90, 100, 90],
            "reply_count": [1, 1, 1, 1, 1, 1],
            "sentiment": [0.8, 0.8, 0.8, 0.8, 0.3, 0.3],
            "text": [
                "ライブ演出とカメラワークが最高",
                "ライブ演出で鳥肌が立った",
                "ライブ照明とカメラワークが最高",
                "ライブ照明の演出がすごい",
                "ガチャ課金圧がきつい",
                "天井まで回して爆死した",
            ],
        }
    )
    fb = {0: {"clicks": 2, "reward_sum": 3.0}}

    on_df = recommend_islands_bayesian(df, island_feedback=fb, apply_learning=True, active_feedback_clusters=[0])
    off_df = recommend_islands_bayesian(df, island_feedback=fb, apply_learning=False, active_feedback_clusters=[0])
    excl_df = recommend_islands_bayesian(df, island_feedback=fb, apply_learning=True, active_feedback_clusters=[])

    sim_c1 = float(on_df[on_df["cluster"] == 1]["類似ブースト"].iloc[0])
    sim_c2 = float(on_df[on_df["cluster"] == 2]["類似ブースト"].iloc[0])
    assert sim_c1 > sim_c2
    assert float(off_df["類似ブースト"].max()) == 0.0
    assert float(excl_df["類似ブースト"].max()) == 0.0

    boost_s = compute_learning_comment_boost(df, island_feedback=fb, apply_learning=True, active_feedback_clusters=[0])
    assert float(boost_s.iloc[2]) > float(boost_s.iloc[4])

def test_phase_j_sentence_axes_timeseries_and_pref_persistence(tmp_path):
    """文章調UMAP軸・時系列トレンド予測・ユーザー好み設定のJSON永続化が正常動作すること"""
    pytest.importorskip("streamlit")
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import app
    from nlp_analysis import build_timeseries_summary, describe_umap_axes

    sample_df = app.build_sample_dataset_with_replies()
    ts = build_timeseries_summary(sample_df, forecast_days=3)
    assert len(ts) >= 4
    assert "トレンド予測" in set(ts["区分"].tolist())

    # 20字前後の文章調になっていること
    sample_df["umap_x"] = list(range(len(sample_df)))
    sample_df["umap_y"] = list(range(len(sample_df)))
    x_lbl, y_lbl = describe_umap_axes(sample_df)
    assert "声" in x_lbl or "議論" in x_lbl
    assert "⇔" in y_lbl

    # 好み設定の保存・読込
    pref_file = tmp_path / "user_prefs.json"
    saved = {"max_items": 8, "max_tokens": 480, "div_bonus": 6.5, "min_one": True, "solver": "GA", "saved_count": 2}
    assert app.save_user_portfolio_pref(saved, path=pref_file) is True
    loaded = app.load_user_portfolio_pref(path=pref_file)
    assert loaded["solver"] == "GA"
    assert loaded["max_tokens"] == 480
    assert loaded["saved_count"] == 2