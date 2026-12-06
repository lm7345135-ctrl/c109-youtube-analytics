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
    # 8勝2敗（n=10）の1標本カイ二乗適合度検定は chi2=3.6 -> p≈0.0578（二重計上なら0.02台になる）
    assert 0.05 <= stats["chi2_p_value"] <= 0.07
    assert 0.10 <= stats["binom_p_value"] <= 0.12


def test_qa_player_bot_full_journey():
    """
    Streamlit AppTest による QA 自動巡回プレイヤーボット:
    1. アプリ起動・例外ゼロ確認
    2. いいね数スライダー操作
    3. 島クリック学習ボタンによる UCB フィードバック更新検証
    4. ブラインド A/B テスト投票ボタン押下と状態更新検証
    """
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    pytest.importorskip("scipy")
    from streamlit.testing.v1 import AppTest

    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))

    at = AppTest.from_file(str(APP_FILE), default_timeout=25)
    at.run()
    assert not at.exception, f"初期起動で例外発生: {at.exception}"

    # 1. いいね数スライダーを操作
    if len(at.slider) > 0:
        at.slider[0].set_value(10).run()
        assert not at.exception

    # 2. 島クリック学習ボタンでフィードバック回数が増えること
    fb_btns = [b for b in at.button if b.key == "btn_island_feedback"]
    assert len(fb_btns) == 1
    fb_btns[0].click().run()
    assert not at.exception
    assert sum(v["clicks"] for v in at.session_state["island_feedback"].values()) == 1

    # 3. ブラインド A/B テストの投票ボタン（vote_left）を押下してカウント増加を検証
    initial_votes = len(at.session_state["ab_logs"])
    vote_btns = [b for b in at.button if b.key == "vote_left"]
    assert len(vote_btns) == 1
    vote_btns[0].click().run()
    assert not at.exception
    assert len(at.session_state["ab_logs"]) == initial_votes + 1