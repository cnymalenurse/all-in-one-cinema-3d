import os
import cv2
import json
import numpy as np


DEFAULT_PALETTES = {
    "Stone / masonry": (125, 143, 158),
    "Damp stone / vegetation": (87, 119, 98),
    "Wood": (60, 94, 135),
    "Skin": (142, 171, 192),
    "Clothing": (141, 145, 151),
    "Accent red fabric": (60, 75, 210),
    "Other object": (123, 138, 143),
}


def category_for_label(label):
    normalized = str(label).strip().lower().replace("_", " ")
    if normalized in ("person face", "face"):
        return "Skin"
    if normalized in ("person", "tie", "backpack", "handbag", "suitcase", "umbrella"):
        return "Clothing"
    if normalized in ("bench", "chair", "couch", "dining table", "wood"):
        return "Wood"
    if normalized in ("potted plant", "tree", "grass", "plant", "vegetation"):
        return "Damp stone / vegetation"
    if normalized in ("accent red fabric", "red fabric", "fabric accent"):
        return "Accent red fabric"
    if normalized in ("wall", "stone", "brick", "building", "masonry"):
        return "Stone / masonry"
    return "Other object"


class ObjectRecognizer:
    def __init__(self, learned_dir):
        self.learned_dir = learned_dir
        self.labels_path = os.path.join(learned_dir, "recognized_objects.json")
        self.labels = {}
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        try:
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
        except AttributeError:
            self.face_cascade = None
        self.yolo = None
        self.yolo_model_path = os.path.join(learned_dir, "models", "yolov8n.pt")
        self.yolo_initialized = False
        self.yolo_warning = None

    def _load_yolo(self):
        if self.yolo_initialized:
            return
        self.yolo_initialized = True
        if not os.path.isfile(self.yolo_model_path):
            return
        try:
            from ultralytics import YOLO
            self.yolo = YOLO(self.yolo_model_path)
        except Exception as exc:
            self.yolo_warning = (
                "The optional local YOLO object detector could not be loaded: "
                + str(exc)
            )

    def recognize(self, frame_bgr):
        self._load_yolo()
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        detections = []
        faces = ()
        if self.face_cascade is not None:
            try:
                faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(24, 24))
            except Exception:
                faces = ()
        for x, y, w, h in faces:
            detections.append({"label": "person_face", "box": [
                                   int(x), int(y), int(x + w), int(y + h)
                               ],
                               "confidence": 1.0})
        if self.yolo is not None:
            try:
                results = self.yolo.predict(frame_bgr, verbose=False, conf=0.25)
            except Exception as exc:
                self.yolo_warning = (
                    "The optional local YOLO object detector failed during "
                    "inference: " + str(exc)
                )
                self.yolo = None
                results = ()
            for result in results:
                names = result.names
                for box, conf, cls in zip(result.boxes.xyxy.cpu().numpy(),
                                           result.boxes.conf.cpu().numpy(),
                                           result.boxes.cls.cpu().numpy()):
                    detections.append({
                        "label": str(names[int(cls)]),
                        "box": [int(v) for v in box],
                        "confidence": float(conf),
                        "category": category_for_label(names[int(cls)]),
                    })
        for detection in detections:
            detection.setdefault("category", category_for_label(detection["label"]))
        self.labels["latest"] = detections
        os.makedirs(os.path.dirname(self.labels_path), exist_ok=True)
        with open(self.labels_path, "w", encoding="utf-8") as f:
            json.dump(self.labels, f, indent=2)
        return detections

    @staticmethod
    def segment(frame_bgr, detection):
        """Return a conservative GrabCut mask for a local detector box."""
        height, width = frame_bgr.shape[:2]
        x1, y1, x2, y2 = map(int, detection["box"])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if (x2 - x1 < 8 or y2 - y1 < 8
                or float(detection.get("confidence", 0.0)) < 0.40):
            return None

        rect = (x1, y1, x2 - x1, y2 - y1)
        labels = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
        try:
            cv2.grabCut(
                frame_bgr, labels, rect, None, None, 5, cv2.GC_INIT_WITH_RECT
            )
        except cv2.error:
            return None
        mask = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
        box_area = (x2 - x1) * (y2 - y1)
        area = int(mask.sum())
        if area < max(16, int(box_area * 0.015)) or area > int(box_area * 0.98):
            return None
        return mask
