import os
import copy
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm

# -----------------------------
# Config
# -----------------------------
@dataclass
class CFG:
    data_dir: str = "data_my"   # expects data_my/train and data_my/val
    out_dir: str = "outputs_ft"
    epochs: int = 10
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2

    # auto|cpu|cuda
    device: str = "auto"

    # Transfer learning mode:
    # - "head": freeze backbone, train only classifier (fast, small data friendly)
    # - "all": fine-tune whole network (better with more data)
    tune: str = "head"


CFG_ = CFG()

# -----------------------------
# Utils
# -----------------------------
def pick_device(cfg_device: str) -> torch.device:
    if cfg_device == "cpu":
        return torch.device("cpu")
    if cfg_device == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

def build_loaders(data_dir: str, batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader, Dict[int, str]]:
    # ✅ ResNet/MobileNet typical size
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_set = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_set = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tf)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # class_to_idx: {"cat":0,"dog":1} maybe reversed depending on folder name
    idx_to_class = {v: k for k, v in train_set.class_to_idx.items()}
    return train_loader, val_loader, idx_to_class

def build_model(num_classes: int, tune: str) -> nn.Module:
    # ✅ pre-trained on ImageNet
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # replace final classifier
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if tune == "head":
        # freeze everything except fc
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True

    return model

def main():
    cfg = CFG_
    device = pick_device(cfg.device)
    os.makedirs(cfg.out_dir, exist_ok=True)

    train_loader, val_loader, idx_to_class = build_loaders(cfg.data_dir, cfg.batch_size, cfg.num_workers)
    num_classes = len(idx_to_class)

    print("Device:", device)
    print("Classes:", idx_to_class)

    model = build_model(num_classes=num_classes, tune=cfg.tune).to(device)

    # only optimize params that require grad
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_acc = -1.0
    best_state = None

    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, device)

        print({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": va_loss,
            "val_acc": va_acc,
        })

        if va_acc > best_acc:
            best_acc = va_acc
            best_state = copy.deepcopy(model.state_dict())

            ckpt = {
                "model": best_state,
                "idx_to_class": idx_to_class,
                "arch": "resnet18",
                "image_size": 224,
                "normalize": {"mean":[0.485,0.456,0.406], "std":[0.229,0.224,0.225]},
                "best_val_acc": best_acc,
            }
            torch.save(ckpt, os.path.join(cfg.out_dir, "best.pt"))

    # save last as well
    ckpt_last = {
        "model": model.state_dict(),
        "idx_to_class": idx_to_class,
        "arch": "resnet18",
        "image_size": 224,
        "normalize": {"mean":[0.485,0.456,0.406], "std":[0.229,0.224,0.225]},
        "best_val_acc": best_acc,
    }
    torch.save(ckpt_last, os.path.join(cfg.out_dir, "last.pt"))

    print(f"Done. best_val_acc={best_acc:.4f}. Saved to {cfg.out_dir}/best.pt")

if __name__ == "__main__":
    main()
