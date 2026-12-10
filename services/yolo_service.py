from pathlib import Path
from typing import Dict, List
import cv2
from ultralytics import YOLO

from services.dental_mapping import DentalMapping


class YoloService:
    def __init__(self, model_path: Path, conf: float = 0.25, iou: float = 0.45,
                 imgsz: int = 640):
        self.model_path = Path(model_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.model = None
        self.class_mapping = {}
        if self.model_path.exists():
            self.model = YOLO(str(self.model_path))
            self.class_mapping = dict(self.model.names)
            print("YOLO class mapping:")
            for class_id, class_name in self.class_mapping.items():
                print(f"{class_id}: {class_name}")

    @property
    def ready(self) -> bool:
        return self.model is not None

    def predict(self, image_path: Path, annotated_path: Path) -> Dict:
        if not self.ready:
            raise RuntimeError("YOLO model is not configured. Place best.pt in models/best.pt.")

        results = self.model.predict(
            source=str(image_path),
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            save=False,
            show=False,
            verbose=False
        )
        result = results[0]
        mapped = DentalMapping()
        detections: List[Dict] = []
        image = cv2.imread(str(image_path))

        boxes = result.boxes
        if boxes is not None:
            for index, box in enumerate(boxes):
                class_id = int(box.cls[0].item())
                class_name = str(self.class_mapping.get(class_id, f"class_{class_id}"))
                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                mapping = mapped.map_dental_condition(class_id, class_name)
                detection = {
                    "tooth_id": index + 1,
                    "class_id": class_id,
                    "class_name": class_name,
                    "condition": mapping["condition"],
                    "category": mapping["category"],
                    "confidence": round(confidence, 4),
                    "bounding_box": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2)
                    }
                }
                detections.append(detection)

                if image is not None:
                    color = (46, 204, 113) if mapping["category"] == "Healthy" else (245, 166, 35)
                    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    label = f"{index + 1}: {class_name} {confidence:.2f}"
                    cv2.putText(image, label, (int(x1), max(20, int(y1) - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        if image is not None:
            cv2.imwrite(str(annotated_path), image)
        return {
            "total_detections": len(detections),
            "healthy_teeth": sum(d["category"] == "Healthy" for d in detections),
            "abnormal_detections": sum(d["category"] != "Healthy" for d in detections),
            "detections": detections,
            "class_mapping": self.class_mapping
        }
