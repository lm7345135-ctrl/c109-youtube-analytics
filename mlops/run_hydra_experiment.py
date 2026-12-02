import json
import os
import random
import sys
from pathlib import Path

from dotenv import load_dotenv
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mlops.routing.pulp_optimizer import solve_traffic_allocation

CONFIG_DIR = ROOT_DIR / "mlops" / "configs"
OUT_DIR = ROOT_DIR / "data" / "outputs" / "hydra"


def log_to_mlflow_if_configured(cfg: DictConfig, result: dict, config_file: Path) -> bool:
    """DagsHub MLflow の認証情報が .env にある場合のみパラメータと確定 YAML を記録"""
    load_dotenv(ROOT_DIR / ".env")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return False
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        with mlflow.start_run(run_name="phase3-6b_hydra_pulp_config"):
            mlflow.log_params(
                {
                    "seed": int(cfg.project.seed),
                    "llm_base_model": str(cfg.llm.base_model),
                    "qlora_r": int(cfg.llm.qlora.lora_r),
                    "max_avg_latency_sec": float(cfg.routing.pulp.max_avg_latency_sec),
                    "max_gemini_share": float(cfg.routing.pulp.max_gemini_share),
                    "max_cost_per_1k": float(cfg.routing.pulp.max_cost_per_1k),
                }
            )
            mlflow.log_metrics(
                {
                    "pulp_expected_quality": float(result["expected_metrics"]["quality_score"]),
                    "pulp_expected_latency": float(result["expected_metrics"]["avg_latency_sec"]),
                    "pulp_expected_cost": float(result["expected_metrics"]["cost_per_1k"]),
                }
            )
            mlflow.log_artifact(str(config_file), artifact_path="hydra_config")
        return True
    except Exception as e:
        print(f"[WARN] MLflow logging skipped: {e}")
        return False


def run_experiment(overrides: list[str] | None = None) -> dict:
    clean_overrides = [o for o in (overrides or []) if not o.startswith("hydra.")]
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config", overrides=clean_overrides)

    random.seed(int(cfg.project.seed))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    resolved_yaml_path = OUT_DIR / "resolved_config.yaml"
    resolved_yaml_path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")

    pulp_cfg = cfg.routing.pulp
    result = solve_traffic_allocation(
        max_avg_latency_sec=float(pulp_cfg.max_avg_latency_sec),
        max_gemini_share=float(pulp_cfg.max_gemini_share),
        max_cost_per_1k=float(pulp_cfg.max_cost_per_1k),
        min_exploration_share=float(pulp_cfg.min_exploration_share),
    )

    out_json = OUT_DIR / "hydra_pulp_result.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    logged = log_to_mlflow_if_configured(cfg, result, resolved_yaml_path)
    print(f"[OK] Seed={cfg.project.seed}, Overrides={clean_overrides}, Solver={result['solver_status']}")
    print("[OK] Optimal Allocation:", json.dumps(result["optimal_allocation"], ensure_ascii=False))
    print("[OK] Expected Metrics:", json.dumps(result["expected_metrics"], ensure_ascii=False))
    print(f"[OK] Saved resolved YAML: {resolved_yaml_path}")
    print(f"[OK] MLflow artifact logged: {logged}")
    return result


if __name__ == "__main__":
    run_experiment(sys.argv[1:])