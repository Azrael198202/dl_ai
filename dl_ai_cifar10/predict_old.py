# SmallCNN + 32×32 + TTA

import sys
import yaml
import torch
from PIL import Image
from torchvision import transforms

from src.utils import get_device
from src.model import SmallCNN

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def build_base_tf():
    return transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616),
        ),
    ])


@torch.no_grad()
def tta_predict(model, img, device, base_tf):
    """
    TTA: run multiple deterministic transforms and average probabilities.
    """
    tta_tfs = [
        base_tf,  # original
        transforms.Compose([
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616)),
        ]),
        transforms.Compose([
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616)),
        ]),
    ]

    probs = []
    for t in tta_tfs:
        x = t(img).unsqueeze(0).to(device)
        logits = model(x)
        probs.append(torch.softmax(logits, dim=1)[0])

    mean_prob = torch.stack(probs, dim=0).mean(dim=0)
    conf, idx = mean_prob.max(dim=0)
    return int(idx.item()), float(conf.item()), mean_prob


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py path/to/image.png")
        return

    cfg = yaml.safe_load(open("config.yaml", "r", encoding="utf-8"))
    device = get_device(cfg["device"])

    ckpt = torch.load(f"{cfg['output_dir']}/best.pt", map_location="cpu")

    model = SmallCNN(num_classes=cfg["model"]["num_classes"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    img = Image.open(sys.argv[1]).convert("RGB")
    base_tf = build_base_tf()

    idx, conf, mean_prob = tta_predict(model, img, device, base_tf)

    topk = 3
    vals, inds = mean_prob.topk(topk)

    print({
        "class": CLASSES[idx],
        "confidence": conf,
        "topk": [
            {"class": CLASSES[int(inds[i])], "confidence": float(vals[i])}
            for i in range(topk)
        ],
        "uncertain": conf < 0.75
    })


if __name__ == "__main__":
    main()
