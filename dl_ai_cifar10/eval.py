import yaml, torch
from src.utils import get_device
from src.data import build_dataloaders
from src.model import SmallCNN
from src.engine import evaluate

def main():
    cfg = yaml.safe_load(open("config.yaml", "r", encoding="utf-8"))
    device = get_device(cfg["device"])
    _, test_loader = build_dataloaders(cfg["data"]["batch_size"], cfg["data"]["num_workers"])

    ckpt = torch.load(f"{cfg['output_dir']}/best.pt", map_location="cpu")
    model = SmallCNN(num_classes=cfg["model"]["num_classes"])
    model.load_state_dict(ckpt["model"])
    model.to(device)

    loss, acc = evaluate(model, test_loader, device)
    print({"loss": loss, "acc": acc, "epoch": ckpt.get("epoch"), "ckpt_acc": ckpt.get("acc")})

if __name__ == "__main__":
    main()
