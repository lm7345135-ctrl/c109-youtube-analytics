import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from mlops.routing.pulp_optimizer import solve_traffic_allocation

ROOT_DIR = Path(__file__).resolve().parents[2]
ROUTING_DIR = ROOT_DIR / "data" / "outputs" / "routing"
LOCAL_STATE_PATH = ROUTING_DIR / "bandit_state.json"

# Phase 3-4 ベンチマーク（n=5）に基づく初期事前分布
INITIAL_ARMS = {
    "base_local": {"pulls": 5, "total_reward": 5 * 0.5523, "avg_latency_sec": 8.2633},
    "qlora_local": {"pulls": 5, "total_reward": 5 * 0.7057, "avg_latency_sec": 7.1398},
    "gemini_api": {"pulls": 5, "total_reward": 5 * 0.9103, "avg_latency_sec": 0.8077},
}


class UCBBanditRouter:
    def __init__(
        self,
        exploration_c: float = 0.5,
        collection_name: str = "mlops_bandit_state",
        doc_id: str = "llm_router_v1",
    ) -> None:
        self.exploration_c = exploration_c
        self.collection_name = collection_name
        self.doc_id = doc_id
        self.backend = "local_json"
        self.backend_error: str | None = None
        self.db = self._init_firestore()
        self.state = self._load_state()

    def _init_firestore(self):
        """GCP 認証情報が利用可能な場合のみ Firestore へ接続"""
        try:
            from google.cloud import firestore

            cred_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
            if cred_path and not Path(cred_path).exists():
                # Cloud Run 上にローカル用の無効な鍵パスが残っている場合は解除して ADC を使う
                os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
                cred_path = None

            if cred_path or os.environ.get("K_SERVICE"):
                client = firestore.Client(database="(default)")
                self.backend = "firestore"
                return client
        except Exception as e:
            self.backend_error = f"init: {type(e).__name__}: {e}"
        return None

    def _default_state(self) -> dict:
        return {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total_pulls": sum(v["pulls"] for v in INITIAL_ARMS.values()),
            "arms": {k: dict(v) for k, v in INITIAL_ARMS.items()},
        }

    def _load_state(self) -> dict:
        if self.db is not None:
            try:
                doc = self.db.collection(self.collection_name).document(self.doc_id).get()
                if doc.exists:
                    return doc.to_dict()
                return self._default_state()
            except Exception as e:
                self.backend = "local_json"
                self.backend_error = f"load: {type(e).__name__}: {e}"

        if LOCAL_STATE_PATH.exists():
            return json.loads(LOCAL_STATE_PATH.read_text(encoding="utf-8"))
        return self._default_state()

    def _save_state(self) -> None:
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        if self.db is not None and self.backend == "firestore":
            try:
                self.db.collection(self.collection_name).document(self.doc_id).set(self.state)
                return
            except Exception as e:
                self.backend = "local_json"
                self.backend_error = f"save: {type(e).__name__}: {e}"

        ROUTING_DIR.mkdir(parents=True, exist_ok=True)
        LOCAL_STATE_PATH.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def compute_ucb_scores(self, exclude_arms: list[str] | None = None) -> dict[str, float]:
        exclude = set(exclude_arms or [])
        total = max(1, int(self.state["total_pulls"]))
        scores: dict[str, float] = {}
        for arm, stats in self.state["arms"].items():
            if arm in exclude:
                continue
            pulls = int(stats["pulls"])
            if pulls == 0:
                scores[arm] = float("inf")
            else:
                mean_reward = float(stats["total_reward"]) / pulls
                bonus = self.exploration_c * math.sqrt(math.log(total) / pulls)
                scores[arm] = round(mean_reward + bonus, 4)
        return scores

    def select_arm(
        self,
        exclude_arms: list[str] | None = None,
        enforce_pulp_constraints: bool = True,
        max_avg_latency_sec: float = 4.0,
        max_gemini_share: float = 0.60,
        max_cost_per_1k: float = 0.70,
    ) -> dict:
        excluded = set(exclude_arms or [])
        pulp_excluded: list[str] = []
        target_allocation: dict[str, float] = {}

        if enforce_pulp_constraints:
            opt = solve_traffic_allocation(
                max_avg_latency_sec=max_avg_latency_sec,
                max_gemini_share=max_gemini_share,
                max_cost_per_1k=max_cost_per_1k,
            )
            if opt.get("solver_status") == "Optimal":
                target_allocation = opt["optimal_allocation"]
                total = max(1, int(self.state["total_pulls"]))
                for arm, stats in self.state["arms"].items():
                    if arm in excluded:
                        continue
                    current_share = int(stats["pulls"]) / total
                    cap = float(target_allocation.get(arm, 1.0))
                    if current_share > cap + 1e-6:
                        pulp_excluded.append(arm)

                # 全アームが除外される場合のみ安全のため制約除外を解除
                remaining = [a for a in self.state["arms"] if a not in excluded and a not in pulp_excluded]
                if remaining:
                    excluded.update(pulp_excluded)
                else:
                    pulp_excluded = []

        scores = self.compute_ucb_scores(exclude_arms=list(excluded))
        selected = max(scores, key=scores.get)
        return {
            "selected_arm": selected,
            "ucb_scores": scores,
            "pulp_constrained": enforce_pulp_constraints,
            "pulp_excluded_arms": pulp_excluded,
            "target_allocation": target_allocation,
            "backend": self.backend,
            "backend_error": self.backend_error,
            "total_pulls": self.state["total_pulls"],
        }

    def update_reward(
        self,
        arm: str,
        reward: float,
        latency_sec: float | None = None,
    ) -> dict:
        if arm not in self.state["arms"]:
            raise ValueError(f"Unknown arm: {arm}")
        clipped = max(0.0, min(1.0, float(reward)))
        stats = self.state["arms"][arm]
        prev_pulls = int(stats["pulls"])
        stats["pulls"] = prev_pulls + 1
        stats["total_reward"] = round(float(stats["total_reward"]) + clipped, 6)
        if latency_sec is not None:
            prev_lat = float(stats.get("avg_latency_sec", latency_sec))
            stats["avg_latency_sec"] = round(
                (prev_lat * prev_pulls + float(latency_sec)) / (prev_pulls + 1), 4
            )
        self.state["total_pulls"] = int(self.state["total_pulls"]) + 1
        self._save_state()
        return {
            "updated_arm": arm,
            "applied_reward": clipped,
            "new_mean_reward": round(stats["total_reward"] / stats["pulls"], 4),
            "pulls": stats["pulls"],
            "backend": self.backend,
            "backend_error": self.backend_error,
        }

    def get_status(self) -> dict:
        summary = {}
        total = max(1, int(self.state["total_pulls"]))
        for arm, stats in self.state["arms"].items():
            pulls = max(1, int(stats["pulls"]))
            summary[arm] = {
                "pulls": stats["pulls"],
                "traffic_share": round(int(stats["pulls"]) / total, 4),
                "mean_reward": round(float(stats["total_reward"]) / pulls, 4),
                "avg_latency_sec": stats.get("avg_latency_sec", 0.0),
            }
        return {
            "backend": self.backend,
            "backend_error": self.backend_error,
            "total_pulls": self.state["total_pulls"],
            "updated_at": self.state["updated_at"],
            "ucb_scores": self.compute_ucb_scores(),
            "arms": summary,
        }