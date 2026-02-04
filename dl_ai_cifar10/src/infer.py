from dataclasses import dataclass
from typing import List, Dict, Any
import torch
from torch import Tensor
from .model import SmallCNN
from .preprocess import preprocess_pil

# picture's classes
CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

@dataclass
class InferResult:
    index: int
    filename: str
    pred_class: str
    confidence: float

class InferenceService:
    def __init__(self, model_path: str, device: torch.device):
        self.device = device
        self.model = SmallCNN(num_classes=len(CLASSES))
        self._load_weights(model_path)
        self.model.to(self.device).eval()

    def _load_weights(self, model_path: str):
        ckpt = torch.load(model_path, map_location="cpu")
        # two types
        # 1) {"model": state_dict, ...}
        # 2) state_dict
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.model.load_state_dict(state)

    @torch.no_grad()
    def predict_batch(self, pil_images: List, filenames: List[str]) -> List[InferResult]:
        tensors: List[Tensor] = [preprocess_pil(im) for im in pil_images]
        x = torch.stack(tensors, dim=0).to(self.device)  # [B,3,32,32]

        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)
        conf, idx = probs.max(dim=1)

        results: List[InferResult] = []
        for i in range(len(filenames)):
            results.append(
                InferResult(
                    index=i,
                    filename=filenames[i],
                    pred_class=CLASSES[int(idx[i].item())],
                    confidence=float(conf[i].item()),
                )
            )
        return results
