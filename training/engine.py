from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from lexonet.models.lexnet import LEXNet

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, ys, preds, scores = 0.0, [], [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        probs = torch.softmax(logits, dim=1)[:, 1]
        total_loss += loss.item() * images.size(0)
        ys.extend(labels.detach().cpu().tolist())
        preds.extend(logits.argmax(1).detach().cpu().tolist())
        scores.extend(probs.detach().cpu().tolist())
    return total_loss / max(1, len(loader.dataset)), np.asarray(ys), np.asarray(preds), np.asarray(scores)

def classification_metrics(y, pred, score):
    matrix = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "sensitivity_recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1_score": float(f1_score(y, pred, zero_division=0)),
        "auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
        "confusion_matrix": matrix.tolist()
    }

def train_model(train_loader, val_loader, output_dir, device, epochs=30,
                learning_rate=0.001, weight_decay=1e-4, model_kwargs=None):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    model = LEXNet(**(model_kwargs or {})).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best_loss, history = float("inf"), []
    best_path = out / "best_model_state.pt"
    for epoch in range(1, epochs + 1):
        tr_loss, *_ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, *_ = run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "training_loss": tr_loss, "validation_loss": val_loss})
        print(f"Epoch {epoch:03d}/{epochs} | train={tr_loss:.5f} | val={val_loss:.5f}")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), best_path)
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    model.load_state_dict(torch.load(best_path, map_location=device))
    torch.save(model.state_dict(), out / "final_model_state.pt")
    return model

def test_model(model, test_loader, device, output_dir):
    loss, y, pred, score = run_epoch(model, test_loader, nn.CrossEntropyLoss(), device)
    metrics = classification_metrics(y, pred, score)
    metrics.update({"test_loss": float(loss), "evaluation_unit": "manifest row/image/patch", "historical_result": False})
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / "new_run_test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
