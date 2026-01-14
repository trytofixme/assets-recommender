import torch
from torch.utils.data import Dataset

from src.training.window_encoder import WindowEncoder


class PairDataset(Dataset):
    def __init__(self, encoder: WindowEncoder):
        self.enc = encoder

    def __len__(self):
        return len(self.enc)

    def __getitem__(self, idx):
        x = self.enc.window(idx)
        x1 = self.enc.augment(x)
        x2 = self.enc.augment(x)
        return torch.from_numpy(x1), torch.from_numpy(x2)