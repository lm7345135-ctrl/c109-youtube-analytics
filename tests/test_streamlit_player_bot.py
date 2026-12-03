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


def test_qa_player_bot_full_journey():
    """
    Streamlit AppTest による QA 自動巡回プレイヤーボット:
    1. アプリ起動・例外ゼロ確認
    2. いいね数スライダー・キーワード検索の操作
    3. ブラインド A/B テスト投票ボタン押下と状態更新の検証
    """
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    pytest.importorskip("scipy")
    from streamlit.testing.v1 import AppTest

    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))

    at = AppTest.from_file(str(APP_FILE), default_timeout=20)
    at.run()
    assert not at.exception, f"初期起動で例外発生: {at.exception}"

    # 1. いいね数スライダーを操作して再実行
    if len(at.slider) > 0:
        at.slider[0].set_value(10).run()
        assert not at.exception

    # 2. ブラインド A/B テストの投票ボタン（vote_left）を押下してカウント増加を検証
    initial_votes = len(at.session_state["ab_logs"])
    vote_btns = [b for b in at.button if b.key == "vote_left"]
    assert len(vote_btns) == 1
    vote_btns[0].click().run()
    assert not at.exception
    assert len(at.session_state["ab_logs"]) == initial_votes + 1

    # 3. ペルソナインタビュー実行ボタンを押下して例外ゼロを確認
    interview_btns = [b for b in at.button if b.label == "インタビューを実行"]
    assert len(interview_btns) == 1
    interview_btns[0].click().run()
    assert not at.exception