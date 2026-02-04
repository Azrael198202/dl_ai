from pydantic import BaseModel
from typing import List

class PredictItem(BaseModel):
    index: int
    filename: str
    pred_class: str
    confidence: float

class PredictResponse(BaseModel):
    device: str
    count: int
    items: List[PredictItem]
