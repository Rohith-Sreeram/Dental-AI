from typing import Dict, List


EMERGENCY_SYMPTOMS = (
    "difficulty breathing", "cannot breathe", "difficulty swallowing",
    "trouble swallowing", "uncontrolled bleeding", "facial swelling",
    "severe swelling", "swelling spreading", "high fever"
)
PROMPT_SYMPTOMS = (
    "severe pain", "swelling", "pus", "fever", "trauma", "broken tooth",
    "knocked out", "bleeding", "jaw pain"
)


class RecommendationService:
    def __init__(self, low_confidence_threshold: float = 0.60):
        self.low_confidence_threshold = low_confidence_threshold

    def recommend(self, detections: List[Dict], symptoms: str = "") -> Dict:
        normalized = (symptoms or "").lower()
        emergency = [term for term in EMERGENCY_SYMPTOMS if term in normalized]
        prompt = [term for term in PROMPT_SYMPTOMS if term in normalized]

        abnormal = [item for item in detections
                    if item["category"] != "Healthy"]
        concerning = [
            item for item in abnormal
            if item["confidence"] >= self.low_confidence_threshold
        ]

        if emergency:
            return {
                "visit_required": True,
                "urgency": "Emergency",
                "reason": "Emergency warning symptoms were reported. Seek urgent medical or dental care now."
            }
        if prompt or concerning:
            return {
                "visit_required": True,
                "urgency": "Prompt consultation" if prompt else "Dental consultation recommended",
                "reason": "Reported symptoms or model detections may require professional assessment."
            }
        if abnormal:
            return {
                "visit_required": True,
                "urgency": "Dental consultation recommended",
                "reason": "A non-healthy model finding was detected, but confidence and clinical significance require confirmation."
            }
        return {
            "visit_required": False,
            "urgency": "Routine",
            "reason": "No concerning detection or emergency symptom was identified. Continue routine dental checkups."
        }
