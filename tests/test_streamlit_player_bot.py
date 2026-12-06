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
    """Streamlit AppTest による QA 自動巡回プレイヤーボット"""
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    pytest.importorskip("scipy")
    from streamlit.testing.v1 import AppTest

    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))

    at = AppTest.from_file(str(APP_FILE), default_timeout=25)
    at.run()
    assert not at.exception, f"初期起動で例外発生: {at.exception}"

    if len(at.slider) > 0:
        at.slider[0].set_value(10).run()
        assert not at.exception

    fb_btns = [b for b in at.button if b.key == "btn_island_feedback"]
    assert len(fb_btns) == 1
    fb_btns[0].click().run()
    assert not at.exception
    assert sum(v["clicks"] for v in at.session_state["island_feedback"].values()) == 1

    initial_votes = len(at.session_state["ab_logs"])
    vote_btns = [b for b in at.button if b.key == "vote_left"]
    assert len(vote_btns) == 1
    vote_btns[0].click().run()
    assert not at.exception
    assert len(at.session_state["ab_logs"]) == initial_votes + 1