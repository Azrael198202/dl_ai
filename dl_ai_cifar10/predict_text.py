import sys
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "outputs_text"

def load_labels():
    labels = {}
    with open(f"{MODEL_DIR}/labels.txt", "r", encoding="utf-8") as f:
        for line in f:
            k, v = line.strip().split("\t")
            labels[int(k)] = v
    return labels


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict_text.py \"your text here\"")
        return

    text = sys.argv[1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    labels = load_labels()

    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        out = model(**enc)
        probs = torch.softmax(out.logits, dim=1)[0]
        idx = int(probs.argmax().item())

    print({
        "class": labels[idx],
        "confidence": float(probs[idx])
    })


if __name__ == "__main__":
    main()
