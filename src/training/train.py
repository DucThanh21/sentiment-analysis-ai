"""Training entrypoint for DistilBERT sentiment analysis on IMDB."""

from pathlib import Path
from typing import Dict

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    DataCollatorWithPadding,
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
)

from src.dataset.dataset import load_imdb_dataset

MODEL_NAME = "distilbert-base-uncased"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "distilbert-imdb"
PTH_FILE = MODEL_DIR / "model.pth"


def _tokenize_dataset(tokenizer: DistilBertTokenizer, max_length: int = 256):
    dataset = load_imdb_dataset()

    def tokenize_batch(batch: Dict[str, list]):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    tokenized = dataset.map(tokenize_batch, batched=True)
    tokenized = tokenized.remove_columns(["text"])
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    return tokenized


def _evaluate(model, dataloader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch.get("labels", batch.get("label"))
            if labels is None:
                raise KeyError("Batch does not contain 'labels' or 'label'.")
            labels = labels.to(device)
            inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
            }
            logits = model(**inputs).logits
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    return {
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1": f1_score(all_labels, all_preds),
    }


def train(epochs: int = 1, batch_size: int = 16, learning_rate: float = 2e-5) -> None:
    """Fine-tune DistilBERT on IMDB and save artifacts."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training but no GPU was detected.")

    device = torch.device("cuda")
    print(f"Using device: {device}")

    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(device)

    tokenized = _tokenize_dataset(tokenizer)
    train_dataset = tokenized["train"]
    test_dataset = tokenized["test"]

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=data_collator)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=data_collator)

    optimizer = AdamW(model.parameters(), lr=learning_rate)
    criterion = CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            labels = batch.get("labels", batch.get("label"))
            if labels is None:
                raise KeyError("Batch does not contain 'labels' or 'label'.")
            labels = labels.to(device)
            inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
            }

            logits = model(**inputs).logits
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            running_loss += loss.item()
            if step % 200 == 0:
                avg_loss = running_loss / 200
                print(f"Epoch {epoch + 1} | Step {step} | Loss: {avg_loss:.4f}")
                running_loss = 0.0

    metrics = _evaluate(model, test_loader, device)
    print(f"Evaluation - Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    torch.save(model.state_dict(), PTH_FILE)
    print(f"Saved model directory: {MODEL_DIR}")
    print(f"Saved weights (.pth): {PTH_FILE}")


if __name__ == "__main__":
    train()
