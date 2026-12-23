from pathlib import Path

import torch


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


def load_tokens(path):
    data = Path(path).read_bytes()
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).long()


def split_tokens(tokens, val_fraction=0.1):
    n_val = int(len(tokens) * val_fraction)
    return tokens[:-n_val], tokens[-n_val:]


def get_batch(tokens, batch_size, seq_len, generator=None):
    max_start = len(tokens) - seq_len - 1
    starts = torch.randint(max_start, (batch_size,), generator=generator)
    x = torch.stack([tokens[i : i + seq_len] for i in starts])
    y = torch.stack([tokens[i + 1 : i + 1 + seq_len] for i in starts])
    return x, y
