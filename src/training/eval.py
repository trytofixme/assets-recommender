import torch


@torch.no_grad()
def eval_similarity(model, encoder, k=10, device="cpu"):
    model.eval()
    xs = []

    for i in range(k):
        x = torch.from_numpy(encoder.window(i)).unsqueeze(0)
        xs.append(x)

    X = torch.cat(xs, dim=0).to(device)
    Z = model(X)

    sim = (Z @ Z.T).cpu().numpy()
    return sim