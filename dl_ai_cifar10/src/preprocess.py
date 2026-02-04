# PIL -> Tensor

from PIL import Image
from torch import Tensor
from torchvision import transforms
from typing import cast

_tf = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])

def preprocess_pil(img: Image.Image) -> Tensor:
    t = cast(Tensor, _tf(img))
    return t
