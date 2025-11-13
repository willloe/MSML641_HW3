from typing import Optional
import torch
import torch.nn as nn

class SentimentRNN(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim = 100,
        hidden_size = 64,
        num_layers = 2,
        dropout = 0.3,
        architecture = "rnn",
        activation = "relu",
        bidirectional = False
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.architecture = architecture.lower()
        self.bidirectional = bidirectional

        rnn_cls = nn.RNN
        if self.architecture in ["lstm", "bilstm"]:
            rnn_cls = nn.LSTM

        if self.architecture == "bilstm":
            bidirectional = True

        self.rnn = rnn_cls(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )

        act = activation.lower()
        if act == "relu":
            self.act = nn.ReLU()
        elif act == "tanh":
            self.act = nn.Tanh()
        elif act == "sigmoid":
            self.act = nn.Sigmoid()
        else:
            self.act = nn.ReLU()

        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1), 1)
        self.out_act = nn.Sigmoid()

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.rnn(emb)
        last = out[:, -1, :]
        last = self.act(last)
        logits = self.fc(last).squeeze(1)
        probs = self.out_act(logits)
        return probs