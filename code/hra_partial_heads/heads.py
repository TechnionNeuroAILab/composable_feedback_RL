"""K independent networks in one batch, each reading only its own part of a shared feature vector.

Used by bike_heads.py and halfcheetah_heads.py. (The fruit task keeps its own heads in agent.py, which follow the
released HRA code layer by layer.)
"""
import torch


class Heads(torch.nn.Module):
    """Head k is an MLP that reads only the features in inputs[k] (the others are masked out) and has n_out outputs.
    Nothing is shared between heads. forward(x): x (B, n_features) -> (B, K, n_out)."""

    def __init__(self, n_features, inputs, hidden=(32, 32), n_out=3, generator=None):
        super().__init__()
        k = len(inputs)
        mask = torch.zeros(k, n_features)
        for i, ix in enumerate(inputs):
            mask[i, ix] = 1.0
        self.register_buffer("mask", mask)
        sizes = [n_features] + list(hidden) + [n_out]
        self.w, self.b = torch.nn.ParameterList(), torch.nn.ParameterList()
        for layer, (n_in, n_o) in enumerate(zip(sizes[:-1], sizes[1:])):
            fan_in = mask.sum(1).view(k, 1, 1) if layer == 0 else torch.full((k, 1, 1), float(n_in))
            bound = 1.0 / torch.sqrt(fan_in)              # the default range of torch.nn.Linear
            self.w.append(torch.nn.Parameter((torch.rand(k, n_in, n_o, generator=generator) * 2 - 1) * bound))
            self.b.append(torch.nn.Parameter((torch.rand(k, n_o, generator=generator) * 2 - 1) * bound.view(k, 1)))

    def forward(self, x):
        h = torch.einsum("bd,kdh->bkh", x, self.w[0] * self.mask.unsqueeze(-1)) + self.b[0]
        for w, b in zip(list(self.w)[1:], list(self.b)[1:]):
            h = torch.einsum("bkh,khg->bkg", torch.relu(h), w) + b
        return h

    def used_parameters(self):
        """Parameters that can affect an output (first-layer weights of masked-out features do not count)."""
        first = int(self.mask.sum().item()) * self.w[0].shape[2]
        return first + sum(p.numel() for name, p in self.named_parameters() if name != "w.0")
