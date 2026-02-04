import sys
import torch
from PIL import Image
from torchvision import transforms, models
import torch.nn as nn


def build_model_from_ckpt(arch: str, num_classes: int) -> nn.Module:
    arch = arch.lower()

    if arch == "resnet18":
        m = models.resnet18(weights=None)
        in_features = m.fc.in_features
        m.fc = nn.Linear(in_features, num_classes)
        return m

    if arch in ("mobilenet_v3_small", "mobilenet_v3_large"):
        if arch == "mobilenet_v3_small":
            m = models.mobilenet_v3_small(weights=None)
        else:
            m = models.mobilenet_v3_large(weights=None)

        last_linear = m.classifier[-1]
        if not isinstance(last_linear, nn.Linear):
            raise RuntimeError("Unexpected MobileNetV3 classifier structure")
        in_features = last_linear.in_features
        m.classifier[-1] = nn.Linear(in_features, num_classes)
        return m

    raise ValueError(f"Unsupported arch: {arch}")


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_base_tf(mean, std):
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


@torch.no_grad()
def tta_predict(model, img, device, mean, std):
    """
    Deterministic-ish TTA:
    - original
    - hflip
    - mild color jitter (still deterministic per run; for totally deterministic remove it)
    """
    base = build_base_tf(mean, std)

    tta_tfs = [
        base,
        transforms.Compose([
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]),
        transforms.Compose([
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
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
    if len(sys.argv) < 3:
        print("Usage: python predict_224.py outputs_ft/best.pt path/to/image.jpg")
        return

    ckpt_path = sys.argv[1]
    img_path = sys.argv[2]

    device = pick_device()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    arch = ckpt["arch"]
    idx_to_class = ckpt["idx_to_class"]  # {0:"cat",1:"dog"} ...
    num_classes = len(idx_to_class)

    mean = ckpt["normalize"]["mean"]
    std = ckpt["normalize"]["std"]

    model = build_model_from_ckpt(arch, num_classes=num_classes)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    img = Image.open(img_path).convert("RGB")
    idx, conf, mean_prob = tta_predict(model, img, device, mean, std)

    topk = min(3, num_classes)
    vals, inds = mean_prob.topk(topk)

    print({
        "arch": arch,
        "device": str(device),
        "class": idx_to_class[idx],
        "confidence": conf,
        "topk": [
            {"class": idx_to_class[int(inds[i])], "confidence": float(vals[i])}
            for i in range(topk)
        ],
        "uncertain": conf < 0.75
    })


if __name__ == "__main__":
    main()
