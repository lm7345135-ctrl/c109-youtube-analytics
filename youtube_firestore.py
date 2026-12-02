import os
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from google.cloud import firestore
from googleapiclient.discovery import build

from mlops.routing.pulp_optimizer import solve_traffic_allocation
from mlops.routing.ucb_router import UCBBanditRouter

load_dotenv()

_cred_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
if _cred_path and not os.path.exists(_cred_path):
    os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS", None)

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def fetch_youtube_data():
    try:
        api_key = os.getenv("YOUTUBE_API_KEY")
        youtube = build("youtube", "v3", developerKey=api_key)

        req = youtube.search().list(
            part="snippet",
            q="ウマ娘",
            maxResults=5,
        )
        response = req.execute()

        db = firestore.Client(database="(default)")

        for item in response.get("items", []):
            video_id = item["id"].get("videoId")
            if video_id:
                title = item["snippet"]["title"]
                doc_ref = db.collection("youtube_videos").document(video_id)
                doc_ref.set({"title": title, "videoId": video_id})

        return jsonify({"status": "success", "message": "Data saved to Firestore"}), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/mlops/status", methods=["GET"])
def mlops_router_status():
    try:
        router = UCBBanditRouter()
        return jsonify({"status": "ok", "router": router.get_status()}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/mlops/route", methods=["POST"])
def mlops_select_model():
    try:
        payload = request.get_json(silent=True) or {}
        router = UCBBanditRouter()
        decision = router.select_arm(
            exclude_arms=payload.get("exclude_arms", []),
            enforce_pulp_constraints=bool(payload.get("enforce_pulp_constraints", True)),
            max_avg_latency_sec=float(payload.get("max_avg_latency_sec", 4.0)),
            max_gemini_share=float(payload.get("max_gemini_share", 0.60)),
            max_cost_per_1k=float(payload.get("max_cost_per_1k", 0.70)),
        )
        return jsonify({"status": "ok", "decision": decision}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/mlops/feedback", methods=["POST"])
def mlops_update_feedback():
    try:
        payload = request.get_json(silent=True) or {}
        arm = payload.get("arm")
        reward = payload.get("reward")
        latency_sec = payload.get("latency_sec")
        if not arm or reward is None:
            return jsonify({"status": "error", "message": "'arm' and 'reward' are required"}), 400

        router = UCBBanditRouter()
        updated = router.update_reward(arm=arm, reward=float(reward), latency_sec=latency_sec)
        return jsonify({"status": "ok", "updated": updated}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/mlops/optimize", methods=["GET", "POST"])
def mlops_optimize_allocation():
    try:
        payload = request.get_json(silent=True) or {}
        result = solve_traffic_allocation(
            max_avg_latency_sec=float(payload.get("max_avg_latency_sec", 4.0)),
            max_gemini_share=float(payload.get("max_gemini_share", 0.60)),
            max_cost_per_1k=float(payload.get("max_cost_per_1k", 0.70)),
            min_exploration_share=float(payload.get("min_exploration_share", 0.05)),
        )
        return jsonify({"status": "ok", "optimization": result}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(debug=True, host="0.0.0.0", port=port)