import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from services.dental_agent import DentalAgent
from services.gemini_service import GeminiChatModel, GeminiService
from services.llm_service import LLMService
from services.recommendation_service import RecommendationService
from services.dental_mapping import DentalMapping, normalize_tooth_analysis
from utils.response_formatter import safe_json_text


class DentalServiceTests(unittest.TestCase):
    def test_class_zero_is_healthy(self):
        result = DentalMapping().map_dental_condition(0, "tooth_0")
        self.assertEqual(result["condition"], "Healthy")
        self.assertEqual(result["category"], "Healthy")

    def test_class_above_31_requires_assessment(self):
        result = DentalMapping().map_dental_condition(34, "Model class 34")
        self.assertEqual(result["condition"], "Model class 34")
        self.assertEqual(result["category"], "Requires_Assessment")

    def test_emergency_symptom(self):
        result = RecommendationService().recommend([], "difficulty breathing")
        self.assertEqual(result["urgency"], "Emergency")

    def test_no_detection_is_routine_not_healthy_claim(self):
        result = RecommendationService().recommend([], "")
        self.assertEqual(result["urgency"], "Routine")

    def test_langchain_agent_parses_structured_assessment(self):
        response = {
            "overall_assessment": "Model findings need review.",
            "summary": {
                "total_detections": 1,
                "healthy_teeth": 1,
                "abnormal_detections": 0
            },
            "tooth_analysis": [{
                "tooth_id": 1,
                "condition": "Healthy",
                "explanation": "No abnormality identified in this detected region.",
                "confidence": 0.9,
                "recommended_action": "Continue regular oral hygiene."
            }],
            "dental_care_plan": ["Attend routine dental examinations."],
            "dentist_recommendation": {
                "visit_required": False,
                "urgency": "Routine",
                "reason": "No concerning detection was identified."
            },
            "limitations": ["This is not a confirmed diagnosis."]
        }
        agent = DentalAgent(SimpleNamespace(
            chat_model=FakeListChatModel(responses=[json.dumps(response)])
        ))

        result = agent.assess({
            "total_detections": 1,
            "healthy_teeth": 1,
            "abnormal_detections": 0,
            "detections": [{
                "tooth_id": 1,
                "class_id": 0,
                "class_name": "11",
                "condition": "Healthy",
                "confidence": 0.9
            }]
        })

        self.assertEqual(result["summary"]["total_detections"], 1)
        self.assertEqual(len(result["tooth_analysis"]), 1)
        self.assertEqual(result["tooth_analysis"][0]["condition"], "Healthy")

    def test_normalize_tooth_analysis_preserves_prediction_numbers(self):
        detections = [
            {"tooth_id": 1, "class_id": 21, "class_name": "36", "condition": "Healthy", "confidence": 0.94},
            {"tooth_id": 2, "class_id": 21, "class_name": "36", "condition": "Healthy", "confidence": 0.93},
            {"tooth_id": 3, "class_id": 42, "class_name": "visible changes with cavitation", "condition": "visible changes with cavitation", "confidence": 0.77},
            {"tooth_id": 4, "class_id": 43, "class_name": "visible changes with microcavitation", "condition": "visible changes with microcavitation", "confidence": 0.56},
        ]
        result = normalize_tooth_analysis(detections)
        self.assertEqual(
            [item["condition"] for item in result],
            ["visible changes with cavitation", "visible changes with microcavitation"],
        )
        self.assertEqual([item["tooth_id"] for item in result], [3, 4])

    def test_normalize_tooth_analysis_returns_healthy_when_none_found(self):
        detections = [
            {"tooth_id": 1, "class_id": 0, "class_name": "11", "condition": "Healthy", "confidence": 0.91},
        ]
        result = normalize_tooth_analysis(detections)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["condition"], "Healthy")

    def test_safe_json_text_extracts_embedded_json(self):
        parsed = safe_json_text('Here is the result:\n```json\n{"ok": true}\n```')
        self.assertEqual(parsed, {"ok": True})

    def test_safe_json_text_strips_think_tags_with_braces(self):
        raw = '<think>Consider {draft} reasoning</think>\n{"overall_assessment": "OK", "count": 2}'
        parsed = safe_json_text(raw)
        self.assertEqual(parsed["overall_assessment"], "OK")
        self.assertEqual(parsed["count"], 2)

    def test_rule_based_chat_answers_specific_prediction_number(self):
        analysis = {
            "assessment": {
                "tooth_analysis": [
                    {
                        "tooth_id": 3,
                        "condition": "visible changes with cavitation",
                        "explanation": "Cavitation finding requires assessment.",
                        "confidence": 0.77,
                        "recommended_action": "Arrange a dental examination.",
                    }
                ],
                "dentist_recommendation": {"urgency": "Dental consultation recommended", "reason": "Review needed."},
                "dental_care_plan": ["Brush twice daily."],
            }
        }
        reply = DentalAgent.rule_based_chat(analysis, "Tell me about prediction #3")
        self.assertIn("Prediction #3", reply)
        self.assertIn("visible changes with cavitation", reply)

    @patch("services.gemini_service.genai.Client")
    def test_gemini_chat_model_calls_interactions_create(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(output_text="OK")
        mock_client_cls.return_value = mock_client

        model = GeminiChatModel(model="gemini-3.5-flash-lite", api_key="test-key")
        res = model.invoke([SystemMessage(content="Be concise."), HumanMessage(content="Explain caries.")])
        self.assertEqual(res.content, "OK")
        mock_client.interactions.create.assert_called_once()
        call_kwargs = mock_client.interactions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(call_kwargs["system_instruction"], "Be concise.")
        self.assertEqual(call_kwargs["input"], "Explain caries.")

    @patch("services.llm_service.GeminiService.initialize")
    def test_llm_service_uses_gemini_or_rule_based_only(self, mock_gemini_init):
        mock_gemini_init.side_effect = RuntimeError("No key")
        service = LLMService({
            "GEMINI_MODEL": "gemini-3.5-flash-lite",
            "GEMINI_API_KEY": "",
        })
        self.assertEqual(service.provider_status, "unavailable")
        self.assertEqual(service.available_providers(), [])
        self.assertEqual(list(service.status_details().keys()), ["gemini"])

        gemini_instance = SimpleNamespace(
            provider_name="Gemini (Google GenAI)",
            model="gemini-3.5-flash-lite",
            chat_model="gemini-chat",
        )
        mock_gemini_init.side_effect = None
        mock_gemini_init.return_value = gemini_instance
        service_ok = LLMService({
            "GEMINI_MODEL": "gemini-3.5-flash-lite",
            "GEMINI_API_KEY": "test-key",
        })
        self.assertEqual(service_ok.provider_status, "available")
        self.assertEqual(service_ok.provider_name, "Gemini (Google GenAI)")

    @patch("app.YoloService")
    @patch("app.LLMService")
    def test_app_serves_dashboard_health_and_chat(self, mock_llm_cls, mock_yolo_cls):
        from app import create_app

        mock_yolo_cls.return_value = SimpleNamespace(ready=True)
        mock_llm_cls.return_value = SimpleNamespace(
            provider_status="unavailable",
            provider_name=None,
            provider_error="No GEMINI_API_KEY configured.",
            provider=None,
            available_providers=lambda: [],
            status_details=lambda: {"gemini": {"status": "unavailable"}},
        )
        flask_app = create_app()
        flask_app.extensions["analysis_store"]["demo123"] = {
            "analysis_id": "demo123",
            "detection_summary": {"total_detections": 3, "healthy_teeth": 2, "abnormal_detections": 1},
            "assessment": {
                "overall_assessment": "Potential finding.",
                "tooth_analysis": [{"tooth_id": 3, "condition": "calculus", "confidence": 0.85, "explanation": "Tartar noted.", "recommended_action": "Schedule cleaning."}],
                "dentist_recommendation": {"visit_required": True, "urgency": "Dental consultation recommended", "reason": "Checkup needed."},
                "dental_care_plan": ["Brush twice daily."],
            },
        }
        client = flask_app.test_client()

        root_res = client.get("/")
        self.assertEqual(root_res.status_code, 200)
        self.assertIn(b"Dental AI Assessment", root_res.data)

        health_res = client.get("/api/health")
        self.assertEqual(health_res.status_code, 200)
        health_json = health_res.get_json()
        self.assertIn("gemini", health_json["llm_providers"])
        self.assertNotIn("huggingface", health_json["llm_providers"])
        self.assertNotIn("ollama", health_json["llm_providers"])

        chat_res = client.post("/api/chat", json={"analysis_id": "demo123", "message": "What is #3?"})
        self.assertEqual(chat_res.status_code, 200)
        chat_json = chat_res.get_json()
        self.assertEqual(chat_json["llm_status"], "rule_based_fallback")
        self.assertIn("Prediction #3", chat_json["reply"])
        self.assertIn("calculus", chat_json["reply"])


if __name__ == "__main__":
    unittest.main()
