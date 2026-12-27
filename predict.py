"""Offline CSV inference for the Task 2 character CNN and Task 4 block GRU.

Examples from the project root:
    python predict.py results/task3/redteam_urls.csv url_predictions.csv
    python predict.py examples/hdfs_20.csv hdfs_predictions.csv
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import tempfile

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class CharCNN(nn.Module):
    """Layer names match the state dictionary saved in 02_char_cnn.ipynb."""

    def __init__(self, cfg):
        super().__init__()
        self.embed = nn.Embedding(cfg["vocab_size"], cfg["embedding"], padding_idx=0)
        self.conv = nn.Conv1d(cfg["embedding"], cfg["filters"], cfg["kernel"])
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(cfg["dropout"])
        self.out = nn.Linear(cfg["filters"], 1)

    def forward(self, ids, lengths):
        # Embeddings are [batch, time, channels]. Conv1d expects channels first.
        z = self.relu(self.conv(self.embed(ids).transpose(1, 2)))
        # A biased filter may respond to padding. Mask invalid windows before pooling.
        windows = (lengths - self.conv.kernel_size[0] + 1).clamp_min(1)
        valid = torch.arange(z.size(2))[None, :] < windows[:, None]
        pooled = z.masked_fill(~valid[:, None, :], -torch.inf).amax(dim=2)
        return self.out(self.drop(pooled)).squeeze(1)


class BlockGRU(nn.Module):
    """The final hidden state summarises the real events, excluding right padding."""

    def __init__(self, cfg):
        super().__init__()
        self.embed = nn.Embedding(cfg["vocab_size"], cfg["embedding"], padding_idx=0)
        self.gru = nn.GRU(cfg["embedding"], cfg["hidden"], cfg["num_layers"], batch_first=True)
        self.head = nn.Linear(cfg["hidden"], 1)

    def forward(self, ids, lengths):
        # The packed batch handles short and long blocks in their original CSV order.
        packed = pack_padded_sequence(self.embed(ids), lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.head(hidden[-1]).squeeze(1)


def restore(kind, directory):
    """Read only the selected neural checkpoint and its original validation settings."""
    stem, model_type = ("cnn", CharCNN) if kind == "url" else ("gru", BlockGRU)
    cfg = json.loads((directory / (stem + "_config.json")).read_text(encoding="utf-8"))
    if (cfg["model"] != model_type.__name__ or cfg["pad"] != 0 or cfg["unk"] != 1
            or cfg["padding"] != "right" or cfg["threshold_rule"] != "score >= threshold"
            or not 0 < cfg["threshold"] < 1 or cfg["max_length"] <= 0
            or sorted(cfg["vocab"].values()) != list(range(2, cfg["vocab_size"]))):
        raise ValueError(f"Inconsistent {stem} configuration.")
    net = model_type(cfg)
    weights = torch.load(directory / (stem + ".pt"), map_location="cpu", weights_only=True)
    net.load_state_dict(weights, strict=True)
    net.eval()  # Disable dropout. No optimiser, training or threshold tuning is needed.
    return net, cfg


def event_tokens(value, row_number):
    # Accept the handover format (E5 E22) and the original list format ([E5,E22]).
    # Preserve repetitions, which carry information about the order of operations.
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1].strip()
    tokens = [token.strip("'\"") for token in re.split(r"[,\s]+", value)]
    if not all(re.fullmatch(r"E[0-9]+", token) for token in tokens):
        raise ValueError(f"Record {row_number}: expected event IDs such as E5 E22.")
    return tokens


@torch.inference_mode()
def infer(net, cfg, sequences):
    # Reuse training IDs and keep the same prefix length. Never learn from new inputs.
    limit, vocab = cfg["max_length"], cfg["vocab"]
    lengths = torch.tensor([min(len(s), limit) for s in sequences], dtype=torch.long)
    width = limit if cfg["model"] == "CharCNN" else int(lengths.max())
    ids = torch.full((len(sequences), width), cfg["pad"], dtype=torch.long)
    for i, seq in enumerate(sequences):
        encoded = [vocab.get(token, cfg["unk"]) for token in seq[:limit]]
        ids[i, :len(encoded)] = torch.tensor(encoded, dtype=torch.long)
    scores = net(ids, lengths).sigmoid()
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite prediction.")
    return scores.tolist()


def score_csv(source, destination, directory):
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a different output path to preserve the original input.")
    if destination.suffix.lower() != ".csv":
        raise ValueError("The output file must end in .csv.")
    # Reading strings preserves leading zeroes, duplicate rows, quoted commas and literal NA.
    with source.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        names = [s.strip().lower() for s in header]
        possible = set(names) & {"url", "events"}
        if len(possible) != 1 or len(set(names)) != len(names) or {"score", "alert"} & set(names):
            raise ValueError("Use unique columns with either url or events and no score or alert.")
        kind = possible.pop()
        col = names.index(kind)
        net, cfg = restore(kind, directory)
        threshold = float(cfg["threshold"])
        total = alerts = 0
        # Commit the output only after the entire input passes validation.
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False,
                                             encoding="utf-8", newline="") as out:
                tmp = Path(out.name)
                writer = csv.writer(out)
                writer.writerow(header + ["score", "alert"])
                # Bound memory use for larger case files. Never visit or resolve URL text.
                from itertools import islice
                while batch := list(islice(reader, 256)):
                    seqs = []
                    for number, row in enumerate(batch, total + 1):
                        if len(row) != len(header) or not row[col].strip():
                            raise ValueError(f"Record {number}: missing {kind} or incorrect field count.")
                        seqs.append(row[col] if kind == "url" else event_tokens(row[col], number))
                    scores = infer(net, cfg, seqs)
                    for row, score in zip(batch, scores, strict=True):
                        # Use full precision and the inclusive cutoff from validation.
                        alert = int(score >= threshold)
                        writer.writerow(row + [score, alert])
                        alerts += alert
                        total += 1
            os.replace(tmp, destination)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    print(f"{cfg['model']} | cutoff {threshold:.10f} | {total} rows | {alerts} alerts | {destination.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent / "models")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    try:
        score_csv(args.input_csv, args.output_csv, args.models)
    except (OSError, ValueError, KeyError, RuntimeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
