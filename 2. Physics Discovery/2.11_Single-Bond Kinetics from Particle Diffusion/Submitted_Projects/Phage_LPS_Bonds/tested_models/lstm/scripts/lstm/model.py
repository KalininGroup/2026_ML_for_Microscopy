"""BondSeqModel: sequence network parameterized by ModelConfig.

Cell (lstm/gru) + head (k = softmax over 1..N; delta_k = {-1,0,+1}). The
prediction is read at the labelled position of the window: the last frame for
align="end", the centre frame (index W//2) for align="center". At the centre a
bidirectional net has seen the past (forward) and the future (backward); at the
last frame the backward direction has seen a single frame, so bidirectional
adds little with align="end". Bidirectional is allowed: movies are offline.
"""

from torch import nn

from .config import ModelConfig


class BondSeqModel(nn.Module):
    def __init__(self, cfg: ModelConfig, n_features: int, n_classes: int) -> None:
        super().__init__()
        self.cfg = cfg
        rnn_kwargs = {
            "input_size": n_features,
            "hidden_size": cfg.hidden,
            "num_layers": cfg.layers,
            "batch_first": True,
            "bidirectional": cfg.bidirectional,
            "dropout": cfg.dropout if cfg.layers > 1 else 0.0,
        }
        if cfg.cell == "lstm":
            self.rnn = nn.LSTM(**rnn_kwargs)
        elif cfg.cell == "gru":
            self.rnn = nn.GRU(**rnn_kwargs)
        else:
            raise ValueError(f"cell not supported yet: {cfg.cell}")
        feat_dim = cfg.hidden * (2 if cfg.bidirectional else 1)
        self.head = nn.Linear(feat_dim, n_classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        t = x.shape[1] // 2 if self.cfg.align == "center" else -1
        return self.head(out[:, t, :])
