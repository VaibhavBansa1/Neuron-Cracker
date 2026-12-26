"""Compare which neurons light up for two groups of prompts, and check the answer on prompts it was not chosen from."""
import base64

import torch


def auc(X, y):
    """For every neuron: chance that a random group A prompt scores above a random group B prompt."""
    r = X.argsort(0).argsort(0).float() + 1
    a, b = int(y.sum()), int((~y).sum())
    return (r[y].sum(0) - a * (a + 1) / 2) / (a * b)


def effect(X, y):
    a, b = X[y], X[~y]
    sd = ((a.var(0) + b.var(0)) / 2).sqrt()
    return (a.mean(0) - b.mean(0)) / (sd + 0.05 * X.std(0).mean() + 1e-9)


def held_out(X, y, k=10):
    """Pick the best k neurons per side on half the prompts, then let them vote on the other half."""
    half = torch.zeros_like(y)
    for g in (True, False):
        half[(y == g).nonzero()[::2, 0]] = True
    right = 0
    for train in (half, ~half):
        d = effect(X[train], y[train])
        pick = torch.cat([d.topk(k).indices, (-d).topk(k).indices])
        T, V = X[train][:, pick], X[~train][:, pick]
        ma, mb = T[y[train]].mean(0), T[~y[train]].mean(0)
        vote = ((V > (ma + mb) / 2) == (ma > mb)).float().mean(1) > 0.5
        right += int((vote == y[~train]).sum())
    return right / len(y)


@torch.inference_mode()
def analyse(X, y, L, FF, ffs):
    """X: prompts x (layers*neurons). y: True for group A."""
    A = auc(X, y)
    alive = X.abs().amax(0) > 0
    A = torch.where(alive, A, torch.full_like(A, 0.5))
    d = effect(X, y)
    cut = 0.95
    g = torch.Generator().manual_seed(0)
    mix = y[torch.randperm(len(y), generator=g).to(y.device)]
    S = auc(X, mix)
    lists = []
    for sign in (1, -1):
        score = torch.where(((A - 0.5) * sign > 0) & alive, d * sign, torch.full_like(d, -9.0))
        lists.append([dict(layer=i // FF, idx=i % FF, auc=round(float(A[i]) if sign > 0 else 1 - float(A[i]), 3),
                           values=[round(v, 4) for v in X[:, i].tolist()]) for i in score.topk(40).indices.tolist()])
    Z = X[:, alive]
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
    G = Z @ Z.T / Z.shape[1]
    w, V = torch.linalg.eigh(G)
    xy = V[:, [-1, -2]] * w[[-1, -2]].clamp_min(0).sqrt()
    colour = ((A - 0.5) * 2)
    colour = colour.sign() * ((colour.abs() - 0.5).clamp_min(0) * 2)  # dark unless clearly one-sided
    return dict(
        a=lists[0], b=lists[1], chance=dict(a=int((S > cut).sum()), b=int((S < 1 - cut).sum())), cut=cut,
        layers=[[int((A.view(L, FF)[l] > cut).sum()), int((A.view(L, FF)[l] < 1 - cut).sum()), ffs[l]] for l in range(L)],
        held=round(held_out(X, y), 3), xy=[[round(p, 3) for p in q] for q in xy.tolist()],
        neurons=base64.b64encode((colour * 127).round().to(torch.int8).cpu().numpy().tobytes()).decode())
