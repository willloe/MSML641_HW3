# Homework 3 — Comparative Analysis of RNN Architectures for Sentiment Classification

This repository contains a minimal, reproducible PyTorch implementation aligned with the assignment requirements.

## Setup

- **Python**: 3.10+ recommended
- **Install dependencies** (local / non-Colab):

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt')"
```

> The code uses NLTK for tokenization; the download line makes sure `punkt` is available.

## Data

Place the IMDB CSV in the `data/` folder:

- File: `data/IMDB Dataset.csv`
- Source: Kaggle IMDB dataset
- Expected columns: `review,sentiment` where `sentiment` is `positive` or `negative`.

If the original Stanford IMDB split isn’t present, the code will do a **deterministic 50/50 split by row index** on this CSV, so you still get a train/test split.

**Preprocessing (built-in):**
- lowercase
- strip HTML tags
- remove punctuation / special characters
- tokenize (NLTK if available, otherwise `.split()`)
- build vocab from training set (top 10,000 tokens)
- map to IDs
- pad/truncate to sequence length (25 / 50 / 100)

## How to Run

You have **two ways** to run the experiments.

### 1) Local / CLI: `run_experiments.py`

This is the simplest if you have the repo and the CSV on your machine.

```bash
python run_experiments.py
```

What it does:

- loads `data/IMDB Dataset.csv`
- runs the full grid of models (RNN/LSTM/BiLSTM × activations × optimizers × seq lens × clipping)
- writes results to `results/metrics.csv`
- saves plots to `results/plots/`

You can then open the images from `results/plots/` or read the CSV.

### 2) Colab Notebook: `HW3_William_Loe.ipynb`

If you prefer to run in Google Colab (what I used):

1. Open the notebook in Colab.
2. **Mount Google Drive** in the first cell.
3. Upload / copy the entire homework folder (this repository) into your Drive, and set the notebook’s path to that folder.
4. Make sure `data/IMDB Dataset.csv` is also in that folder (or in the mounted Drive path you point to).
5. Run the cells top to bottom.

Notes:

- I ran this on **Colab GPU (T4)** runtime.
- The notebook assumes the files are available in Drive under the path you configure (so it won’t download the dataset for you).
- The notebook version runs the same pipeline as `run_experiments.py`: preprocessing, training multiple configs, saving to `results/metrics.csv`, and generating plots.

## Outputs

- `results/metrics.csv` (Accuracy, F1-macro, Avg epoch time)
- `results/dataset_stats.json`
- `results/plots/acc_f1_vs_seq_bilstm.png`
- `results/plots/acc_f1_vs_seq_lstm.png`
- `results/plots/acc_f1_vs_seq_rnn.png`
- `results/plots/loss_best.png` and `results/plots/loss_worst.png`

## Notes

- Embedding size = 100, hidden size = 64, num layers = 2, dropout = 0.5, batch size = 32, loss = BCE.
- Random seeds fixed for reproducibility.
- Trains for 5 epochs per run (adjust in `run_experiments.py` if needed).
- CPU-only is fine. CUDA is used automatically if available.