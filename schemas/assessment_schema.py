ASSESSMENT_SCHEMA = {
    "type": "object",
    "required": [
        "overall_assessment", "summary", "tooth_analysis",
        "dental_care_plan", "dentist_recommendation", "limitations"
    ],
    "properties": {
        "overall_assessment": {"type": "string"},
        "summary": {
            "type": "object",
            "required": ["total_detections", "healthy_teeth", "abnormal_detections"],
            "properties": {
                "total_detections": {"type": "integer", "minimum": 0},
                "healthy_teeth": {"type": "integer", "minimum": 0},
                "abnormal_detections": {"type": "integer", "minimum": 0}
            }
        },
        "tooth_analysis": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["tooth_id", "condition", "explanation", "confidence", "recommended_action"],
                "properties": {
                    "tooth_id": {"type": "integer", "minimum": 1},
                    "condition": {"type": "string"},
                    "explanation": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "recommended_action": {"type": "string"}
                }
            }
        },
        "dental_care_plan": {"type": "array", "items": {"type": "string"}},
        "dentist_recommendation": {
            "type": "object",
            "required": ["visit_required", "urgency", "reason"],
            "properties": {
                "visit_required": {"type": "boolean"},
                "urgency": {"type": "string"},
                "reason": {"type": "string"}
            }
        },
        "limitations": {"type": "array", "items": {"type": "string"}}
    }
}
