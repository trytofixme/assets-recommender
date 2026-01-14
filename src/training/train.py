import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F


def train_pair_model(model, dataset, config, device):
    dl = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
    )

    lr = float(config["lr"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    for ep in range(config["epochs"]):
        for x1, x2 in dl:
            x1 = x1.to(device)
            x2 = x2.to(device)

            z1 = model(x1)
            z2 = model(x2)

            loss = info_nce_loss(z1, z2, config["temperature"])

            loss.backward()
            opt.step()
            opt.zero_grad()

        print(f"ep {ep+1} loss={loss.item():.4f}")


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits12 = (z1 @ z2.T) / temperature
    logits21 = (z2 @ z1.T) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(logits12, labels) + F.cross_entropy(logits21, labels))


def collate_fn(batch):
    x1 = torch.stack([b[0] for b in batch])
    x2 = torch.stack([b[1] for b in batch])
    return x1, x2