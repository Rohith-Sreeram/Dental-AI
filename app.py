import json
import os
import socket
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.exceptions import RequestEntityTooLarge

from config import Config
from services.yolo_service import YoloService
from services.llm_service import LLMService
from services.dental_agent import DentalAgent
from services.dental_mapping import normalize_tooth_analysis
from services.recommendation_service import RecommendationService
from utils.image_processing import validate_image


def create_app(config=None):
    app = Flask(__name__)
    app.config.from_object(config or Config)

    ConfigClass = app.config
    upload_folder = Path(app.config["UPLOAD_FOLDER"])
    results_folder = Path(app.config["RESULTS_FOLDER"])
    upload_folder.mkdir(parents=True, exist_ok=True)
    results_folder.mkdir(parents=True, exist_ok=True)

    CORS(app, origins=app.config["CORS_ORIGINS"])
    Limiter(get_remote_address, app=app, default_limits=["60 per minute"])

    with ThreadPoolExecutor(max_workers=2) as executor:
        yolo_future = executor.submit(
            YoloService,
            app.config["MODEL_PATH"],
            conf=app.config["YOLO_CONF"],
            iou=app.config["YOLO_IOU"],
            imgsz=app.config["YOLO_IMGSZ"],
        )
        llm_future = executor.submit(LLMService, app.config)
        yolo = yolo_future.result()
        llm = llm_future.result()
    agent = DentalAgent(llm)
    recommendation = RecommendationService(app.config["LOW_CONFIDENCE_THRESHOLD"])
    app.extensions["analysis_store"] = {}

    def save_result(analysis_id, result):
        result_path = results_folder / f"{analysis_id}.json"
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        app.extensions["analysis_store"][analysis_id] = result

    def load_result(analysis_id):
        if analysis_id in app.extensions["analysis_store"]:
            return app.extensions["analysis_store"][analysis_id]
        result_path = results_folder / f"{analysis_id}.json"
        if result_path.exists():
            return json.loads(result_path.read_text(encoding="utf-8"))
        return None

    @app.get("/")
    def index():
        frontend_dist = Path(__file__).resolve().parent / "frontend" / "dist"
        if (frontend_dist / "index.html").exists():
            return send_from_directory(frontend_dist, "index.html")
        return """
        <!doctype html>
        <html lang="en">
          <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>Dental AI API</title>
            <style>
              body { font: 16px system-ui, sans-serif; max-width: 680px; margin: 12vh auto; padding: 0 24px; color: #17383a; }
              h1 { margin-bottom: 8px; }
              p { color: #536866; line-height: 1.6; }
              a { color: #267c72; }
              .links { display: flex; gap: 20px; flex-wrap: wrap; margin-top: 24px; }
            </style>
          </head>
          <body>
            <h1>Dental AI backend is running</h1>
            <p>Dashboard build not found at frontend/dist. Run npm run build in frontend/ or start the Vite dev server.</p>
            <div class="links">
              <a href="http://localhost:5173/">Open Dental AI dashboard</a>
              <a href="/api/health">Check API health</a>
            </div>
          </body>
        </html>
        """

    @app.get("/<path:asset_path>")
    def serve_dashboard_assets(asset_path):
        if asset_path.startswith("api/"):
            return jsonify({"error": "Endpoint not found."}), 404
        frontend_dist = Path(__file__).resolve().parent / "frontend" / "dist"
        candidate = (frontend_dist / asset_path).resolve()
        if (
            frontend_dist.exists()
            and str(candidate).startswith(str(frontend_dist.resolve()))
            and candidate.is_file()
        ):
            return send_from_directory(frontend_dist, asset_path)
        if (frontend_dist / "index.html").exists():
            return send_from_directory(frontend_dist, "index.html")
        return jsonify({"error": "Dashboard assets not found."}), 404

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "backend": "running",
            "yolo_model": "ready" if yolo.ready else "missing",
            "llm_provider": llm.provider_status,
            "llm_provider_name": llm.provider_name,
            "llm_error": llm.provider_error,
            "llm_providers": llm.status_details()
        })

    @app.post("/api/analyze")
    def analyze():
        started = time.time()
        image = request.files.get("image")
        try:
            validate_image(
                image,
                app.config["ALLOWED_IMAGE_EXTENSIONS"],
                app.config["MAX_CONTENT_LENGTH"]
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        if not yolo.ready:
            return jsonify({
                "error": "YOLO model is not configured.",
                "details": "Place trained weights at models/best.pt."
            }), 503

        analysis_id = uuid.uuid4().hex
        original_name = Path(image.filename).name
        original_path = upload_folder / f"{analysis_id}_{original_name}"
        image.save(original_path)
        annotated_path = results_folder / f"{analysis_id}_annotated.jpg"

        try:
            detection_data = yolo.predict(original_path, annotated_path)
            symptoms = request.form.get("symptoms", "").strip()[:2000]
            llm_assessment = None
            llm_assessment_error = None
            providers = llm.available_providers() if hasattr(llm, "available_providers") else (
                [llm.provider] if llm.provider is not None else []
            )

            if providers:
                errors = []
                for provider in providers:
                    try:
                        llm_assessment = agent.assess(
                            detection_data,
                            symptoms,
                            chat_model=provider.chat_model
                        )
                        llm_assessment["llm_status"] = "generated"
                        llm_assessment["llm_provider"] = provider.provider_name
                        break
                    except Exception as exc:
                        errors.append(f"{provider.provider_name}: {exc}")
                        app.logger.warning(
                            "LLM assessment fallback (%s): %s",
                            provider.provider_name,
                            exc
                        )
                if llm_assessment is None:
                    llm_assessment_error = "LLM returned an invalid or unavailable response."
                    if errors:
                        app.logger.warning("All LLM providers failed: %s", "; ".join(errors))
            else:
                llm_assessment_error = llm.provider_error or "LLM providers unavailable."

            rule_recommendation = recommendation.recommend(
                detection_data["detections"], symptoms
            )
            if llm_assessment:
                llm_assessment["dentist_recommendation"] = rule_recommendation
                final_assessment = llm_assessment
            else:
                final_assessment = {
                    "overall_assessment": (
                        "Potential dental abnormalities detected"
                        if detection_data["abnormal_detections"] else
                        "No abnormal model detection identified"
                    ),
                    "summary": {
                        "total_detections": detection_data["total_detections"],
                        "healthy_teeth": detection_data["healthy_teeth"],
                        "abnormal_detections": detection_data["abnormal_detections"]
                    },
                    "tooth_analysis": normalize_tooth_analysis(detection_data["detections"]),
                    "dental_care_plan": [
                        "Maintain regular brushing twice daily.",
                        "Use appropriate interdental cleaning.",
                        "Attend routine dental examinations."
                    ],
                    "dentist_recommendation": rule_recommendation,
                    "limitations": [
                        "This is an AI-assisted screening result, not a confirmed diagnosis.",
                        "Undetected teeth are not assessed as healthy.",
                        "Anatomical tooth numbers indicate detected-region order only."
                    ],
                    "llm_status": "rule_based_fallback"
                }

            if llm_assessment_error:
                final_assessment["llm_error"] = llm_assessment_error

            result = {
                "analysis_id": analysis_id,
                "analysis_date": datetime.now(timezone.utc).isoformat(),
                "processing_seconds": round(time.time() - started, 3),
                "original_image": f"/api/results/{analysis_id}/image?kind=original",
                "annotated_image": f"/api/results/{analysis_id}/image",
                "symptoms": symptoms,
                "detections": detection_data["detections"],
                "detection_summary": {
                    "total_detections": detection_data["total_detections"],
                    "healthy_teeth": detection_data["healthy_teeth"],
                    "abnormal_detections": detection_data["abnormal_detections"]
                },
                "assessment": final_assessment
            }
            save_result(analysis_id, result)
            return jsonify(result), 200
        except Exception as exc:
            app.logger.exception("Analysis failed")
            return jsonify({"error": "Image analysis failed.", "details": str(exc)}), 500

    @app.post("/api/chat")
    def chat_with_dentist():
        payload = request.get_json(silent=True) or {}
        analysis_id = str(payload.get("analysis_id") or "").strip()
        message = str(payload.get("message") or "").strip()[:1500]
        history = payload.get("history") if isinstance(payload.get("history"), list) else []

        if not analysis_id:
            return jsonify({"error": "analysis_id is required."}), 400
        if not message:
            return jsonify({"error": "Please enter a question for the AI dentist."}), 400

        analysis_result = load_result(analysis_id)
        if analysis_result is None:
            return jsonify({"error": "Analysis result not found."}), 404

        providers = llm.available_providers() if hasattr(llm, "available_providers") else (
            [llm.provider] if llm.provider is not None else []
        )
        for provider in providers:
            try:
                reply = agent.chat(
                    analysis_result,
                    message,
                    history=history,
                    chat_model=provider.chat_model,
                )
                return jsonify({
                    "reply": reply,
                    "llm_status": "generated",
                    "llm_provider": provider.provider_name,
                }), 200
            except Exception as exc:
                app.logger.warning("LLM chat fallback (%s): %s", provider.provider_name, exc)

        return jsonify({
            "reply": agent.rule_based_chat(analysis_result, message),
            "llm_status": "rule_based_fallback",
            "llm_provider": "Rule-based dental assistant",
        }), 200

    @app.get("/api/results/<analysis_id>")
    def get_result(analysis_id):
        result = load_result(analysis_id)
        if result is None:
            return jsonify({"error": "Analysis result not found."}), 404
        return jsonify(result)

    @app.get("/api/results/<analysis_id>/image")
    def get_image(analysis_id):
        kind = request.args.get("kind", "annotated")
        if kind == "original":
            matches = list(upload_folder.glob(f"{analysis_id}_*"))
            if not matches:
                return jsonify({"error": "Original image not found."}), 404
            return send_file(matches[0], mimetype="image/jpeg")
        image_path = results_folder / f"{analysis_id}_annotated.jpg"
        if not image_path.exists():
            return jsonify({"error": "Annotated image not found."}), 404
        return send_file(image_path, mimetype="image/jpeg")

    @app.errorhandler(RequestEntityTooLarge)
    def image_too_large(error):
        return jsonify({"error": "The uploaded image exceeds the allowed size."}), 413

    return app


def open_dashboard_when_ready(port: int, url: str):
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.2)


app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))

    if app.config.get("AUTO_OPEN_BROWSER", True):
        threading.Thread(
            target=open_dashboard_when_ready,
            args=(port, f"http://localhost:{port}/"),
            daemon=True
        ).start()

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )