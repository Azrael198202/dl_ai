import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    model_path: str = os.getenv("MODEL_PATH", "weights/best.pt")
    device: str = os.getenv("DEVICE", "auto")  # auto|cpu|cuda
    force_cpu: bool = os.getenv("FORCE_CPU", "0") == "1"
    max_files: int = int(os.getenv("MAX_FILES", "16"))
    max_image_mb: int = int(os.getenv("MAX_IMAGE_MB", "8"))

settings = Settings()
