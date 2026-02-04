import os
import copy
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm


# =========================
# Config
# =========================
@dataclass
class CFG:
    data_dir: str = "data_my"          # expects data_my/train and data_my/val
    out_dir: str = "outputs_ft"
    epochs: int = 10
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    device: str = "auto"              # auto|cpu|cuda
    tune: str = "head"                # head|all
    arch: str = "resnet18"            # resnet18|mobilenet_v3_small|mobilenet_v3_large


CFG_ = CFG()

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def pick_device(cfg_device: str) -> torch.device:
    if cfg_device == "cpu":
        return torch.device("cpu")
    if cfg_device == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_loaders(data_dir: str, batch_size: int, num_workers: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_set = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_set = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tf)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    idx_to_class = {v: k for k, v in train_set.class_to_idx.items()}
    return train_loader, val_loader, idx_to_class


def build_model(arch: str, num_classes: int, tune: str) -> nn.Module:
    arch = arch.lower()

    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = m.fc.in_features
        m.fc = nn.Linear(in_features, num_classes)

        if tune == "head":
            for p in m.parameters():
                p.requires_grad = False
            for p in m.fc.parameters():
                p.requires_grad = True
        return m

    if arch in ("mobilenet_v3_small", "mobilenet_v3_large"):
        if arch == "mobilenet_v3_small":
            m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        else:
            m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)

        # classifier last layer replacement
        # MobileNetV3 classifier is Sequential([... , Linear(in_features, 1000)])
        last_linear = m.classifier[-1]
        if not isinstance(last_linear, nn.Linear):
            raise RuntimeError("Unexpected MobileNetV3 classifier structure")

        in_features = last_linear.in_features
        m.classifier[-1] = nn.Linear(in_features, num_classes)

        if tune == "head":
            for p in m.parameters():
                p.requires_grad = False
            for p in m.classifier.parameters():
                p.requires_grad = True
        return m

    raise ValueError(f"Unsupported arch: {arch}")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total, correct, loss_sum = 0, 0, 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)

        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return loss_sum / total, correct / total


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer, device: torch.device) -> Tuple[float, float]:
    model.train()
    criterion = nn.CrossEntropyLoss()
    total, correct, loss_sum = 0, 0, 0.0

    for x, y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return loss_sum / total, correct / total


def main():
    cfg = CFG_
    os.makedirs(cfg.out_dir, exist_ok=True)

    device = pick_device(cfg.device)
    train_loader, val_loader, idx_to_class = build_loaders(cfg.data_dir, cfg.batch_size, cfg.num_workers)
    num_classes = len(idx_to_class)

    print("Device:", device)
    print("Arch:", cfg.arch, "| Tune:", cfg.tune)
    print("Classes:", idx_to_class)

    model = build_model(cfg.arch, num_classes=num_classes, tune=cfg.tune).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_acc = -1.0
    best_state = None

    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, device)

        print({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
        })

        # save last
        torch.save({
            "model": model.state_dict(),
            "arch": cfg.arch,
            "idx_to_class": idx_to_class,
            "image_size": 224,
            "normalize": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            "epoch": epoch,
            "val_acc": va_acc,
        }, os.path.join(cfg.out_dir, "last.pt"))

        # save best
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = copy.deepcopy(model.state_dict())
            torch.save({
                "model": best_state,
                "arch": cfg.arch,
                "idx_to_class": idx_to_class,
                "image_size": 224,
                "normalize": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
                "epoch": epoch,
                "val_acc": best_acc,
            }, os.path.join(cfg.out_dir, "best.pt"))

    print(f"Done. best_val_acc={best_acc:.4f} -> {cfg.out_dir}/best.pt")


if __name__ == "__main__":
    main()
