"""
dataset.py  –  PyTorch Dataset for the Dates Generator task.
"""
from pathlib import Path
import torch
from torch.utils.data import Dataset
from vocab import parse_line, cond_to_vec, date_to_seq


class DatesDataset(Dataset):
    def __init__(self, path: Path):
        self.samples: list[tuple[list[str], str]] = []
        with open(path) as f:
            for line in f:
                ct, ds = parse_line(line)
                if ds:
                    self.samples.append((ct, ds))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ct, ds = self.samples[idx]
        return cond_to_vec(ct), date_to_seq(ds)
