import json, os, yaml, torch
from src.utils import set_seed, get_device, ensure_dir
from src.data import build_dataloaders
from src.model import SmallCNN
from src.engine import train_one_epoch, evaluate

def main():
    cfg = yaml.safe_load(open("config.yaml", "r", encoding="utf-8"))
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    out_dir = cfg["output_dir"]
    ensure_dir(out_dir)

    train_loader, test_loader = build_dataloaders(
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
    )

    model = SmallCNN(num_classes=cfg["model"]["num_classes"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    best_acc = -1.0
    log_path = os.path.join(out_dir, "logs.jsonl")

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device)
        te_loss, te_acc = evaluate(model, test_loader, device)

        record = {
            "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc,
            "test_loss": te_loss, "test_acc": te_acc,
            "device": str(device),
        }
        print(record)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # save last
        torch.save({"model": model.state_dict(), "epoch": epoch, "acc": te_acc},
                   os.path.join(out_dir, "last.pt"))

        # save best
        if te_acc > best_acc:
            best_acc = te_acc
            torch.save({"model": model.state_dict(), "epoch": epoch, "acc": te_acc},
                       os.path.join(out_dir, "best.pt"))

    print(f"Done. Best acc={best_acc:.4f}")

if __name__ == "__main__":
    main()
