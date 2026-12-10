import json
import re

from jsonschema import Draft7Validator
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from schemas.assessment_schema import ASSESSMENT_SCHEMA
from services.dental_mapping import filter_condition_detections, normalize_tooth_analysis
from services.recommendation_service import EMERGENCY_SYMPTOMS, PROMPT_SYMPTOMS
from utils.response_formatter import safe_json_text


SYSTEM_PROMPT = """You are an AI dental screening assistant.
Analyze only the supplied detections and symptoms. Never invent conditions or claim a confirmed diagnosis.
Never prescribe medications or delay professional care. Keep every explanation and care item to one concise sentence.
Return valid JSON only matching the requested schema."""


class DentalAgent:
    def __init__(self, llm_service):
        self.llm_service = llm_service
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", """Return valid JSON with this exact shape:
{{
  "overall_assessment": "string",
  "summary": {{
    "total_detections": integer,
    "healthy_teeth": integer,
    "abnormal_detections": integer
  }},
  "tooth_analysis": [
    {{
      "tooth_id": integer,
      "condition": "string",
      "explanation": "string",
      "confidence": number,
      "recommended_action": "string"
    }}
  ],
  "dental_care_plan": ["string"],
  "dentist_recommendation": {{
    "visit_required": boolean,
    "urgency": "string",
    "reason": "string"
  }},
  "limitations": ["string"]
}}

Detections: {detections}
Symptoms: {symptoms}""")
        ])

    def assess(self, detection_data: dict, symptoms: str = "", chat_model=None) -> dict:
        chat_model = chat_model or self.llm_service.chat_model
        if chat_model is None:
            raise RuntimeError("No LangChain chat model is available.")

        all_detections = detection_data.get("detections", [])
        condition_detections = filter_condition_detections(all_detections)
        compact_detections = [
            {
                "tooth_id": item.get("tooth_id"),
                "condition": item.get("condition"),
                "confidence": item.get("confidence"),
            }
            for item in condition_detections
        ]
        compact_payload = {
            "total_detections": detection_data.get("total_detections", len(all_detections)),
            "healthy_teeth": detection_data.get("healthy_teeth", 0),
            "abnormal_detections": len(condition_detections),
            "detections": compact_detections,
        }
        chain = self.prompt | chat_model | StrOutputParser()
        text = chain.invoke({
            "detections": json.dumps(compact_payload, ensure_ascii=True),
            "symptoms": symptoms or "None reported"
        })
        assessment = safe_json_text(text)
        if not isinstance(assessment, dict):
            raise ValueError("LLM returned non-object JSON.")

        assessment.setdefault(
            "overall_assessment",
            "Potential dental findings require clinical review."
            if condition_detections else
            "No target dental condition detected."
        )
        assessment["summary"] = {
            "total_detections": int(compact_payload["total_detections"]),
            "healthy_teeth": int(compact_payload["healthy_teeth"]),
            "abnormal_detections": int(compact_payload["abnormal_detections"]),
        }
        assessment["tooth_analysis"] = normalize_tooth_analysis(
            all_detections, assessment.get("tooth_analysis")
        )
        if not isinstance(assessment.get("dental_care_plan"), list) or not assessment["dental_care_plan"]:
            assessment["dental_care_plan"] = [
                "Maintain regular brushing twice daily and routine dental checkups."
            ]
        if not isinstance(assessment.get("dentist_recommendation"), dict):
            assessment["dentist_recommendation"] = {
                "visit_required": bool(condition_detections),
                "urgency": "Dental consultation recommended" if condition_detections else "Routine",
                "reason": "AI screening results should be reviewed by a dental professional."
            }
        if not isinstance(assessment.get("limitations"), list) or not assessment["limitations"]:
            assessment["limitations"] = [
                "This is an AI-assisted screening result, not a confirmed diagnosis."
            ]

        errors = sorted(Draft7Validator(ASSESSMENT_SCHEMA).iter_errors(assessment),
                        key=lambda error: list(error.path))
        if errors:
            raise ValueError("LLM returned invalid assessment JSON.")
        return assessment

    def chat(self, analysis_result: dict, question: str, history=None, chat_model=None) -> str:
        chat_model = chat_model or self.llm_service.chat_model
        if chat_model is None:
            raise RuntimeError("No LangChain chat model is available.")

        assessment = analysis_result.get("assessment") or {}
        context_payload = {
            "overall_assessment": assessment.get("overall_assessment"),
            "detection_summary": analysis_result.get("detection_summary"),
            "tooth_analysis": assessment.get("tooth_analysis", []),
            "dentist_recommendation": assessment.get("dentist_recommendation"),
            "dental_care_plan": assessment.get("dental_care_plan", []),
            "symptoms": analysis_result.get("symptoms") or "None reported",
        }
        chat_prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an AI dental screening assistant answering a patient's follow-up questions "
                "about their dental image analysis. Ground every answer in the provided analysis JSON, "
                "using the exact prediction numbers (tooth_id) shown on the annotated image. "
                "Never claim a confirmed diagnosis, never prescribe medications or dosages, and advise "
                "urgent care immediately if emergency warning symptoms are described. Keep answers clear and concise."
            )),
            MessagesPlaceholder("history"),
            ("human", "Analysis context:\n{context}\n\nPatient question: {question}"),
        ])
        history_messages = []
        for item in (history or [])[-6:]:
            role = (item.get("role") or "").lower()
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            if role == "assistant":
                history_messages.append(AIMessage(content=content))
            elif role == "user":
                history_messages.append(HumanMessage(content=content))

        chain = chat_prompt | chat_model | StrOutputParser()
        reply = chain.invoke({
            "context": json.dumps(context_payload, ensure_ascii=True),
            "history": history_messages,
            "question": question,
        })
        cleaned = (reply or "").strip()
        if not cleaned:
            raise ValueError("Empty chat response from LLM.")
        return cleaned

    @staticmethod
    def rule_based_chat(analysis_result: dict, question: str) -> str:
        normalized_q = (question or "").strip().lower()
        if any(term in normalized_q for term in EMERGENCY_SYMPTOMS):
            return (
                "Emergency warning symptoms were mentioned. Please seek immediate in-person "
                "medical or emergency dental care right away rather than waiting."
            )

        assessment = analysis_result.get("assessment") or {}
        tooth_items = assessment.get("tooth_analysis") or []
        recommendation = assessment.get("dentist_recommendation") or {}
        care_plan = assessment.get("dental_care_plan") or []

        requested_ids = {int(num) for num in re.findall(r"(?:#|prediction\s*|tooth\s*)(\d+)", normalized_q)}
        if not requested_ids and normalized_q.isdigit():
            requested_ids = {int(normalized_q)}
        matched_items = [item for item in tooth_items if item.get("tooth_id") in requested_ids]

        if matched_items:
            lines = [
                f"Prediction #{item['tooth_id']}: {item['condition']} "
                f"({round(float(item.get('confidence', 0)) * 100)}% confidence). "
                f"{item.get('explanation', '')} {item.get('recommended_action', '')}".strip()
                for item in matched_items
            ]
            return (
                " ".join(lines)
                + " Note: This is an AI-assisted screening summary, not a confirmed diagnosis."
            )

        if any(word in normalized_q for word in ("urgent", "emergency", "dentist", "visit", "appointment", "doctor")):
            urgency = recommendation.get("urgency", "Routine")
            reason = recommendation.get("reason", "Consult a licensed dentist for an examination.")
            return f"Consultation guidance ({urgency}): {reason}"

        if any(word in normalized_q for word in ("care", "brush", "floss", "prevent", "plan", "clean", "hygiene")):
            steps = "; ".join(care_plan) if care_plan else "Maintain regular brushing twice daily and routine checkups."
            return f"Recommended dental care plan: {steps}"

        if any(term in normalized_q for term in PROMPT_SYMPTOMS):
            return (
                "Because you mentioned symptoms such as pain, swelling, or bleeding, prompt evaluation "
                "by a licensed dentist is recommended. "
                + (recommendation.get("reason") or "")
            ).strip()

        if len(tooth_items) == 1 and tooth_items[0].get("condition") == "Healthy":
            return (
                "None of the targeted dental conditions were detected in this image (Tooth analysis: Healthy). "
                f"Recommendation ({recommendation.get('urgency', 'Routine')}): "
                f"{recommendation.get('reason', 'Continue regular oral hygiene and routine dental checkups.')}"
            )

        findings_summary = "; ".join(
            f"#{item['tooth_id']} {item['condition']} ({round(float(item.get('confidence', 0)) * 100)}%)"
            for item in tooth_items
        )
        return (
            f"Detected findings under Tooth analysis: {findings_summary}. "
            f"Recommendation ({recommendation.get('urgency', 'Dental consultation recommended')}): "
            f"{recommendation.get('reason', 'Arrange a dental examination.')} "
            "You can ask about a specific prediction number (for example, #3) or care steps."
        )
