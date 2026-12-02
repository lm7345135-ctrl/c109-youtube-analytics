from pathlib import Path
import pytest

from mlops.routing.pulp_optimizer import solve_traffic_allocation

CONFIG_DIR = Path(__file__).resolve().parents[1] / "mlops" / "configs"


def test_hydra_config_yaml_exists():
    config_file = CONFIG_DIR / "config.yaml"
    assert config_file.exists()
    content = config_file.read_text(encoding="utf-8")
    assert "seed: 42" in content
    assert "max_avg_latency_sec" in content


def test_hydra_compose_and_override():
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = hydra.compose(
            config_name="config",
            overrides=["routing.pulp.max_gemini_share=0.50", "routing.pulp.max_avg_latency_sec=5.0"],
        )
        assert int(cfg.project.seed) == 42
        assert float(cfg.routing.pulp.max_gemini_share) == 0.50

        res = solve_traffic_allocation(
            max_avg_latency_sec=float(cfg.routing.pulp.max_avg_latency_sec),
            max_gemini_share=float(cfg.routing.pulp.max_gemini_share),
            max_cost_per_1k=float(cfg.routing.pulp.max_cost_per_1k),
            min_exploration_share=float(cfg.routing.pulp.min_exploration_share),
        )
        assert res["solver_status"] == "Optimal"
        assert res["optimal_allocation"]["gemini_api"] <= 0.5001