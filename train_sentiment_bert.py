# train_now.py
# Fine-tune DistilBERT on your cleaned_feedback.csv using a simple PyTorch loop.
# - Uses a sample (SAMPLE_SIZE) for speed; set SAMPLE_SIZE=None to use all rows.
# - By default this does a full fine-tune; to train only the head (faster) uncomment the freeze block.
# Run: python train_now.py

import os, pickle, random, time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -------- USER TUNABLES --------
MODEL_NAME = "distilbert-base-uncased"   # good balance: accurate + reasonably fast
OUT_DIR = "sentiment_model"              # saved model directory
META_PKL = "sentiment_model.pkl"         # metadata file
SAMPLE_SIZE = 10000                      # set None to use full dataset (may be slow)
EPOCHS = 2                               # 1-3 is fine for assignment; set 2 for better results
BATCH_SIZE = 16
LR = 3e-5
MAX_LEN = 100
SEED = 42
FREEZE_ENCODER = False   # set True to train only the classifier head (much faster)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# -------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Device:", DEVICE)
print("Model:", MODEL_NAME)
print("Freeze encoder (head-only)?:", FREEZE_ENCODER)
print("Sample size:", SAMPLE_SIZE)

# --- Load cleaned data ---
df = pd.read_csv("cleaned_feedback.csv")
text_col = "cleaned_text" if "cleaned_text" in df.columns else "text"
df = df[[text_col, "sentiment"]].dropna().rename(columns={text_col: "text", "sentiment": "label"})

# Normalize labels
df["label"] = df["label"].astype(str).str.lower().apply(
    lambda x: "positive" if "pos" in x else ("negative" if "neg" in x else "neutral")
)

if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
    df = df.sample(SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)

print("Using rows:", len(df))

# Prepare label mapping
labels = sorted(df["label"].unique())
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for l, i in label2id.items()}
df["label_id"] = df["label"].map(label2id)

# Split
train_df, val_df = train_test_split(df, test_size=0.12, random_state=SEED, stratify=df["label_id"])

# Dataset helper
class TxtDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(self.labels[idx]), dtype=torch.long)
        }

# Load tokenizer + model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(labels))
model.to(DEVICE)

# Optionally freeze encoder (train only head)
if FREEZE_ENCODER:
    base = getattr(model, model.base_model_prefix)  # distilbert
    for p in base.parameters():
        p.requires_grad = False
    print("Encoder frozen — training classifier head only.")

# Create dataloaders
train_ds = TxtDataset(train_df["text"].tolist(), train_df["label_id"].tolist(), tokenizer, MAX_LEN)
val_ds = TxtDataset(val_df["text"].tolist(), val_df["label_id"].tolist(), tokenizer, MAX_LEN)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

# Optimizer: only parameters with requires_grad True will be updated
optimizer = Adam([p for p in model.parameters() if p.requires_grad], lr=LR)

# Evaluation helper
def evaluate():
    model.eval()
    preds, trues = [], []
    loss_sum = 0.0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attn = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss
            logits = out.logits
            loss_sum += loss.item() * input_ids.size(0)
            preds.extend(logits.argmax(-1).cpu().tolist())
            trues.extend(labels.cpu().tolist())
    avg_loss = loss_sum / len(val_ds)
    acc = accuracy_score(trues, preds)
    p, r, f1, _ = precision_recall_fscore_support(trues, preds, average="weighted", zero_division=0)
    return {"loss": avg_loss, "accuracy": acc, "precision": p, "recall": r, "f1": f1}

# Training loop
best_f1 = 0.0
start_time = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    t0 = time.time()
    for step, batch in enumerate(train_loader, 1):
        input_ids = batch["input_ids"].to(DEVICE)
        attn = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)
        outputs = model(input_ids=input_ids, attention_mask=attn, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        running_loss += loss.item() * input_ids.size(0)

        if step % 50 == 0:
            elapsed = time.time() - t0
            print(f"Epoch {epoch} Step {step}/{len(train_loader)} — loss: {loss.item():.4f} — elapsed: {int(elapsed)}s")

    avg_train_loss = running_loss / len(train_loader.dataset)
    val_metrics = evaluate()
    print(f"\nEpoch {epoch} summary — train_loss: {avg_train_loss:.4f} val_loss: {val_metrics['loss']:.4f} val_f1: {val_metrics['f1']:.4f} val_acc: {val_metrics['accuracy']:.4f}\n")

    # save best
    if val_metrics["f1"] > best_f1:
        best_f1 = val_metrics["f1"]
        os.makedirs(OUT_DIR, exist_ok=True)
        model.save_pretrained(OUT_DIR)
        tokenizer.save_pretrained(OUT_DIR)
        pickle.dump({"model_dir": OUT_DIR, "label2id": label2id, "id2label": id2label}, open(META_PKL, "wb"))
        print(f"Saved best model (f1: {best_f1:.4f}) to {OUT_DIR}")

total_time = time.time() - start_time
print("Training finished in %.0f seconds (%.2f minutes)" % (total_time, total_time / 60.0))
print("Best val f1:", best_f1)
print("Artifacts:", OUT_DIR, META_PKL)
