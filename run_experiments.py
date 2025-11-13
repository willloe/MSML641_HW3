import itertools
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import set_seed
from src.preprocess import train_test_load
from src.train import train_one
from src.evaluate import append_metrics_csv

SEED = 42
EMBED_DIM = 100
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.5
BATCH_SIZE = 32
LR = 1e-3
EPOCHS = 5

ARCH_LEVELS = ["rnn", "lstm", "bilstm"]
ACT_LEVELS = ["sigmoid", "relu", "tanh"]
OPT_LEVELS = ["adam", "sgd", "rmsprop"]
SEQLEN_LEVELS = [25, 50, 100]
CLIP_LEVELS = [0.0, 1.0]

DATA_ROOT   = Path("data")
RESULTS_DIR = Path("results")
PLOTS_DIR   = RESULTS_DIR / "plots"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def run_and_log(tag, cfg, Xtr, ytr, Xte, yte, metrics_csv):
    res = train_one(cfg, (Xtr, ytr, Xte, yte), epochs=EPOCHS)
    row = {
        "tag": tag,
        "architecture": cfg["architecture"],
        "activation": cfg["activation"],
        "optimizer": cfg["optimizer"],
        "seq_len": cfg["seq_len"],
        "grad_clipping": "Yes" if cfg["clip_norm"] > 0 else "No",
        "accuracy": round(res["accuracy"], 4),
        "f1_macro": round(res["f1_macro"], 4),
        "avg_epoch_time_s": round(res["avg_epoch_time_sec"], 3),
    }
    append_metrics_csv(metrics_csv, row)

    print(
        f"Model={row['architecture']} "
        f"Activation={row['activation']} "
        f"Optimizer={row['optimizer']} "
        f"SeqLen={row['seq_len']} "
        f"GradClipping={row['grad_clipping']} "
        f"Acc={row['accuracy']:.4f} "
        f"F1={row['f1_macro']:.4f} "
        f"EpochTime(s)={row['avg_epoch_time_s']:.3f}",
        flush=True,
    )
    return res, row


def plot_acc_f1_vs_seq(metrics_rows):
    if not metrics_rows:
        return

    rows_by_arch = {}
    for r in metrics_rows:
        arch = r["architecture"]
        rows_by_arch.setdefault(arch, []).append(r)

    for arch, rows in rows_by_arch.items():
        combos = {}
        for r in rows:
            key = (r.get("activation", "act?"), r.get("optimizer", "opt?"))
            combos.setdefault(key, []).append(r)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
        ax_acc, ax_f1 = axes

        for (act, opt), combo_rows in combos.items():
            seqs = sorted({int(r["seq_len"]) for r in combo_rows})
            acc_vals, f1_vals = [], []
            for L in seqs:
                accs = [float(r["accuracy"]) for r in combo_rows if int(r["seq_len"]) == L]
                f1s = [float(r["f1_macro"]) for r in combo_rows if int(r["seq_len"]) == L]
                acc_vals.append(np.mean(accs))
                f1_vals.append(np.mean(f1s))

            label = f"{act}-{opt}"
            ax_acc.plot(seqs, acc_vals, marker="o", label=label)
            ax_f1.plot(seqs, f1_vals, marker="s", label=label)

        ax_acc.set_title(f"{arch} — Accuracy")
        ax_f1.set_title(f"{arch} — F1-macro")
        for ax in (ax_acc, ax_f1):
            ax.set_xlabel("Sequence Length")
            ax.set_ylabel("Score")
            ax.grid(True, alpha=0.3)

        handles, labels = ax_acc.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05))

        fig.suptitle(f"Accuracy / F1 vs Seq Len — {arch}", y=1.02)
        plt.tight_layout()

        out_path = PLOTS_DIR / f"acc_f1_vs_seq__{arch}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_loss_best_worst(metrics_rows, losses):
    if not metrics_rows:
        return

    rows = sorted(metrics_rows, key=lambda r: r["accuracy"])
    worst_tag = rows[0]["tag"]
    best_tag  = rows[-1]["tag"]
    best_loss = losses.get(best_tag, [])
    worst_loss = losses.get(worst_tag, [])

    if best_loss:
        plt.figure()
        plt.plot(range(1, len(best_loss)+1), best_loss, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Training Loss")
        plt.title(f"Training Loss vs Epochs (Best: {best_tag})")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "loss_best.png", dpi=150)
        plt.close()

    if worst_loss:
        plt.figure()
        plt.plot(range(1, len(worst_loss)+1), worst_loss, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Training Loss")
        plt.title(f"Training Loss vs Epochs (Worst: {worst_tag})")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "loss_worst.png", dpi=150)
        plt.close()


def main():
    set_seed(SEED)

    metrics_csv = RESULTS_DIR / "metrics.csv"
    if metrics_csv.exists():
        metrics_csv.unlink()

    (Xtr50, ytr50), (Xte50, yte50), vocab, stats = train_test_load(DATA_ROOT, seq_len=50, seed=SEED)
    with open(RESULTS_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    vocab_size = len(vocab)
    print("Vocab built at seq_len=50 | stats:", stats, "| vocab_size:", vocab_size)

    print(
        f"SEED={SEED} "
        f"EMBED_DIM={EMBED_DIM} "
        f"HIDDEN_SIZE={HIDDEN_SIZE} "
        f"NUM_LAYERS={NUM_LAYERS} "
        f"DROPOUT={DROPOUT} "
        f"BATCH_SIZE={BATCH_SIZE} "
        f"LR={LR} "
        f"EPOCHS={EPOCHS}",
        flush=True,
    )

    results = []
    losses = {}

    for arch, act, opt, L, clip in itertools.product(
        ARCH_LEVELS, ACT_LEVELS, OPT_LEVELS, SEQLEN_LEVELS, CLIP_LEVELS
    ):
        (XtrL, ytrL), (XteL, yteL), _, _ = train_test_load(DATA_ROOT, seq_len=L, seed=SEED)

        cfg = {
            "seed": SEED,
            "embed_dim": EMBED_DIM,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "architecture": arch,
            "activation": act,
            "optimizer": opt,
            "clip_norm": clip,
            "seq_len": L,
            "vocab_size": vocab_size,
        }
        tag = f"{arch}_{act}_{opt}_L{L}_{'clip' if clip>0 else 'noclip'}"

        res, row = run_and_log(tag, cfg, XtrL, ytrL, XteL, yteL, metrics_csv)
        results.append(row)
        losses[tag] = res["train_losses"]

    plot_acc_f1_vs_seq(results)
    plot_loss_best_worst(results, losses)

    print("Done. Metrics at:", metrics_csv.resolve())


if __name__ == "__main__":
    main()