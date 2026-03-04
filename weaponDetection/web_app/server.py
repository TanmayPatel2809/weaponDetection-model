import base64
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from ultralytics import YOLO

app = FastAPI(title="Weapon Detection API")

MODEL_PATH = Path("artifacts/yolo_tuned.pt")


def _load_model() -> YOLO:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


model = _load_model()


def _to_status(detected_classes: set[str]) -> str:
    has_gun = "gun" in detected_classes
    has_knife = "knife" in detected_classes
    if has_gun and has_knife:
        return "both"
    if has_gun:
        return "gun"
    if has_knife:
        return "knife"
    return "none"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": str(MODEL_PATH)}


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image_array = np.array(image)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to read image: {exc}") from exc

    try:
        results = model.predict(source=image_array, verbose=False)
        result = results[0]
        names = result.names

        detected_classes: list[str] = []
        detections: list[dict[str, Any]] = []

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                class_name = str(names[class_id])
                confidence = float(box.conf[0].item())
                xyxy = [float(v) for v in box.xyxy[0].tolist()]

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": round(confidence, 6),
                        "bbox_xyxy": xyxy,
                    }
                )
                detected_classes.append(class_name)

        unique_classes = set(detected_classes)
        classification = _to_status(unique_classes)

        plotted = result.plot()
        plotted_rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(plotted_rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Failed to encode prediction image.")

        encoded_image = base64.b64encode(encoded.tobytes()).decode("utf-8")

        return {
            "status": "success",
            "classification": classification,
            "detected_classes": sorted(list(unique_classes)),
            "total_detections": len(detections),
            "detections": detections,
            "annotated_image_base64": encoded_image,
            "annotated_image_mime_type": "image/jpeg",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    