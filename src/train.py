from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from .models import SentimentRNN
from .utils import set_seed, get_device, SimpleTimer, accuracy, f1_macro

def _get_optimizer(name, params, lr = 1e-3):
    n = name.lower()
    if n == "sgd":
        return torch.optim.SGD(params, lr=lr)
    if n == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    return torch.optim.Adam(params, lr=lr)

def make_loaders(Xtr, ytr, Xte, yte, batch_size = 32):
    train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    test_ds  = TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte))
    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    te_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    return tr_loader, te_loader

def train_one(config, data, epochs = 5):
    set_seed(config.get("seed", 42))
    device = get_device()
    Xtr, ytr, Xte, yte = data
    tr_loader, te_loader = make_loaders(Xtr, ytr, Xte, yte, batch_size=int(config.get("batch_size", 32)))

    model = SentimentRNN(
        vocab_size=int(config["vocab_size"]),
        embed_dim=int(config.get("embed_dim", 100)),
        hidden_size=int(config.get("hidden_size", 64)),
        num_layers=int(config.get("num_layers", 2)),
        dropout=float(config.get("dropout", 0.5)),
        architecture=config.get("architecture", "rnn"),
        activation=config.get("activation", "relu"),
        bidirectional=(config.get("architecture", "rnn").lower() == "bilstm")
    ).to(device)

    opt = _get_optimizer(config.get("optimizer", "adam"), model.parameters(), lr=float(config.get("lr", 1e-3)))
    criterion = nn.BCELoss()

    clip_norm = float(config.get("clip_norm", 0.0))

    epoch_times = []
    train_losses = []

    for _ in range(epochs):
        model.train()
        with SimpleTimer() as t:
            running_loss = 0.0
            n_batches = 0
            for xb, yb in tr_loader:
                xb = xb.to(device)
                yb = yb.float().to(device)

                opt.zero_grad()
                probs = model(xb)
                loss = criterion(probs, yb)
                loss.backward()
                if clip_norm and clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
                opt.step()

                running_loss += float(loss.item())
                n_batches += 1
        epoch_times.append(t.dt)
        train_losses.append(running_loss / max(n_batches, 1))

    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            xb = xb.to(device)
            probs = model(xb).detach().cpu().numpy()
            all_probs.append(probs)
            all_labels.append(yb.numpy())
    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    preds = (probs >= 0.5).astype("int64").ravel()
    acc = accuracy(preds, labels)
    f1 = f1_macro(preds, labels)

    out = {
        "accuracy": acc,
        "f1_macro": f1,
        "epoch_times_sec": epoch_times,
        "avg_epoch_time_sec": float(np.mean(epoch_times)) if len(epoch_times) > 0 else 0.0,
        "train_losses": train_losses,
        "final_loss": float(train_losses[-1]) if len(train_losses) else None,
        "probs_shape": list(probs.shape)
    }
    return out