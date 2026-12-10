from dataclasses import dataclass
from typing import Dict, Any, List, Optional


TARGET_CONDITIONS = (
    "amalgam filling",
    "calculus",
    "fixed prosthesis",
    "incisive papilla",
    "non-carious lesion",
    "palatine raphe",
    "staining or visible changes without cavitation",
    "temporary restoration",
    "tongue",
    "tooth coloured filling",
    "visible changes with cavitation",
    "visible changes with microcavitation",
)
TARGET_CONDITION_SET = {name.lower() for name in TARGET_CONDITIONS}
TARGET_CONDITION_IDS = set(range(32, 44))


def is_target_condition(condition_name: str, class_id: Optional[int] = None) -> bool:
    if class_id is not None and class_id in TARGET_CONDITION_IDS:
        return True
    return (condition_name or "").strip().lower() in TARGET_CONDITION_SET


def filter_condition_detections(detections: List[Dict]) -> List[Dict]:
    return [
        item for item in detections
        if is_target_condition(item.get("condition") or item.get("class_name", ""), item.get("class_id"))
    ]


def normalize_tooth_analysis(
    detections: List[Dict],
    tooth_analysis: Optional[List[Dict]] = None,
) -> List[Dict]:
    target_detections = filter_condition_detections(detections)
    if not target_detections:
        return [{
            "tooth_id": 1,
            "condition": "Healthy",
            "explanation": "None of the listed dental conditions were detected.",
            "confidence": 1.0,
            "recommended_action": "Continue regular oral hygiene and routine dental checkups.",
        }]

    source_items = tooth_analysis or []
    by_id = {
        item.get("tooth_id"): item
        for item in source_items
        if is_target_condition(item.get("condition", ""))
    }

    normalized = []
    for index, det in enumerate(target_detections, start=1):
        prediction_id = det.get("tooth_id") or index
        matched = by_id.get(prediction_id)
        if matched:
            normalized.append({
                "tooth_id": prediction_id,
                "condition": det["condition"],
                "explanation": matched.get("explanation") or "A model-detected finding requires clinical assessment.",
                "confidence": det["confidence"],
                "recommended_action": matched.get("recommended_action") or "Arrange a dental examination.",
            })
        else:
            normalized.append({
                "tooth_id": prediction_id,
                "condition": det["condition"],
                "explanation": "A model-detected finding requires clinical assessment.",
                "confidence": det["confidence"],
                "recommended_action": "Arrange a dental examination.",
            })
    return normalized


@dataclass(frozen=True)
class DentalMapping:
    healthy_class_ids: range = range(0, 32)
    severity_overrides: Dict[int, str] = None
    descriptions: Dict[int, str] = None

    def map_dental_condition(self, class_id: int, class_name: str) -> Dict[str, Any]:
        severity_overrides = self.severity_overrides or {}
        descriptions = self.descriptions or {}
        if class_id in self.healthy_class_ids:
            return {
                "condition": "Healthy",
                "category": "Healthy",
                "severity": "Routine",
                "description": "No abnormality identified for this detected region."
            }
        return {
            "condition": class_name,
            "category": "Requires_Assessment",
            "severity": severity_overrides.get(class_id, "Dental consultation recommended"),
            "description": descriptions.get(class_id, "A model-detected finding requiring clinical assessment.")
        }
