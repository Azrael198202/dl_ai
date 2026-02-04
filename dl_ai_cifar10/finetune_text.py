import os
from dataclasses import dataclass
from typing import Dict, List

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm


# ======================
# Config
# ======================
@dataclass
class CFG:
    data_dir: str = "data_text"
    out_dir: str = "outputs_text"
    model_name: str = "distilbert-base-uncased"
    max_length: int = 128
    epochs: int = 4
    batch_size: int = 16
    lr: float = 2e-5
    device: str = "auto"


CFG_ = CFG()


# ======================
# Utils
# ======================
def pick_device(cfg_device: str):
    if cfg_device == "cpu":
        return torch.device("cpu")
    if cfg_device == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_split(base_dir, split):
    data = []
    labels = []
    label_map = {}

    classes = sorted(os.listdir(os.path.join(base_dir, split)))
    for idx, cls in enumerate(classes):
        label_map[idx] = cls
        cls_dir = os.path.join(base_dir, split, cls)

        for fn in os.listdir(cls_dir):
            if fn.lower().endswith(".txt"):
                path = os.path.join(cls_dir, fn)
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                data.append(text)
                labels.append(idx)

    return data, labels, label_map


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        preds = out.logits.argmax(dim=1)

        correct += (preds == batch["labels"]).sum().item()
        total += batch["labels"].size(0)

    return correct / total


def main():
    cfg = CFG_
    os.makedirs(cfg.out_dir, exist_ok=True)

    device = pick_device(cfg.device)

    print("Loading tokenizer & model:", cfg.model_name)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    train_texts, train_labels, label_map = read_split(cfg.data_dir, "train")
    val_texts, val_labels, _ = read_split(cfg.data_dir, "val")

    train_ds = TextDataset(train_texts, train_labels, tokenizer, cfg.max_length)
    val_ds = TextDataset(val_texts, val_labels, tokenizer, cfg.max_length)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size)

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=len(label_map)
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    best_acc = 0.0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)

            loss = out.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch} | val_acc = {acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            model.save_pretrained(cfg.out_dir)
            tokenizer.save_pretrained(cfg.out_dir)

            with open(os.path.join(cfg.out_dir, "labels.txt"), "w", encoding="utf-8") as f:
                for k, v in label_map.items():
                    f.write(f"{k}\t{v}\n")

    print("Done. Best val_acc:", best_acc)


if __name__ == "__main__":
    main()
