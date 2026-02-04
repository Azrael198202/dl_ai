from fastapi import FastAPI, UploadFile, File, HTTPException
from typing import List
from PIL import Image
import io

from app.config import settings
from app.schemas import PredictResponse, PredictItem
from src.utils import pick_device
from src.infer import InferenceService

app = FastAPI(title="AI Inference Service", version="1.0.0")

device = pick_device(settings.device, settings.force_cpu)
svc = InferenceService(model_path=settings.model_path, device=device)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "cuda_available": __import__("torch").cuda.is_available(),
        "model_path": settings.model_path,
    }

def _validate_files(files: List[UploadFile]):
    if not files:
        raise HTTPException(400, "No files uploaded.")
    if len(files) > settings.max_files:
        raise HTTPException(400, f"Too many files. max={settings.max_files}")

@app.post("/predict", response_model=PredictResponse)
async def predict(files: List[UploadFile] = File(...)):
    _validate_files(files)

    pil_images = []
    filenames = []

    for f in files:
        content = await f.read()
        if len(content) > settings.max_image_mb * 1024 * 1024:
            raise HTTPException(413, f"File too large: {f.filename}")

        try:
            img = Image.open(io.BytesIO(content)).convert("RGB")
        except Exception:
            raise HTTPException(400, f"Invalid image: {f.filename}")

        pil_images.append(img)
        filenames.append(f.filename)

    results = svc.predict_batch(pil_images, filenames)
    return PredictResponse(
        device=str(device),
        count=len(results),
        items=[PredictItem(**r.__dict__) for r in results],
    )
