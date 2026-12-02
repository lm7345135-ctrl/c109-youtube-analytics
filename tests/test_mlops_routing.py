from mlops.routing import ucb_router
from mlops.routing.pulp_optimizer import solve_traffic_allocation
import youtube_firestore


def test_pulp_allocation_optimal():
    result = solve_traffic_allocation(
        max_avg_latency_sec=4.0,
        max_gemini_share=0.60,
        max_cost_per_1k=0.70,
        min_exploration_share=0.05,
    )
    assert result["solver_status"] == "Optimal"
    total_share = sum(result["optimal_allocation"].values())
    assert abs(total_share - 1.0) < 1e-3
    assert result["expected_metrics"]["avg_latency_sec"] <= 4.0001
    assert result["expected_metrics"]["cost_per_1k"] <= 0.7001


def test_mlops_flask_endpoints(tmp_path, monkeypatch):
    # テスト時は一時ファイルを使い、本番 Firestore / ローカル状態を汚さない
    monkeypatch.setattr(ucb_router, "ROUTING_DIR", tmp_path)
    monkeypatch.setattr(ucb_router, "LOCAL_STATE_PATH", tmp_path / "bandit_state.json")
    monkeypatch.setattr(ucb_router.UCBBanditRouter, "_init_firestore", lambda self: None)

    client = youtube_firestore.app.test_client()

    # 1. ステータス確認
    res_status = client.get("/mlops/status")
    assert res_status.status_code == 200
    assert res_status.get_json()["status"] == "ok"

    # 2. 動的ルーティング選択
    res_route = client.post("/mlops/route", json={})
    assert res_route.status_code == 200
    selected_arm = res_route.get_json()["decision"]["selected_arm"]
    assert selected_arm in {"base_local", "qlora_local", "gemini_api"}

    # 3. 報酬フィードバック更新
    res_fb = client.post(
        "/mlops/feedback",
        json={"arm": selected_arm, "reward": 0.95, "latency_sec": 0.9},
    )
    assert res_fb.status_code == 200
    assert res_fb.get_json()["updated"]["updated_arm"] == selected_arm

    # 4. PuLP 最適化 API
    res_opt = client.post("/mlops/optimize", json={"max_avg_latency_sec": 4.0})
    assert res_opt.status_code == 200
    assert res_opt.get_json()["optimization"]["solver_status"] == "Optimal"

def test_constrained_ucb_respects_pulp_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(ucb_router, "ROUTING_DIR", tmp_path)
    monkeypatch.setattr(ucb_router, "LOCAL_STATE_PATH", tmp_path / "bandit_state.json")
    monkeypatch.setattr(ucb_router.UCBBanditRouter, "_init_firestore", lambda self: None)

    router = ucb_router.UCBBanditRouter()
    # gemini_api のシェアを意図的に 60% 超（20 / 30 = 66.7%）にする
    router.state["arms"]["gemini_api"]["pulls"] = 20
    router.state["arms"]["gemini_api"]["total_reward"] = 20 * 0.95
    router.state["total_pulls"] = 30

    decision = router.select_arm(enforce_pulp_constraints=True, max_gemini_share=0.60)
    assert "gemini_api" in decision["pulp_excluded_arms"]
    assert decision["selected_arm"] == "qlora_local"