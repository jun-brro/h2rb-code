"""Portable geometry adapter and masked physical-coordinate supervision."""
import torch
from torch import nn
import torch.nn.functional as F


class ResidualCogAdapter(nn.Module):
    def __init__(self, dim, hid=256):
        super().__init__()
        self.fc1 = nn.Linear(dim, hid)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hid, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, tokens):
        return tokens + self.fc2(self.act(self.fc1(tokens)))


class GeometryReadout(nn.Module):
    def __init__(self, dim, geometry_dim=24):
        super().__init__()
        self.readout = nn.Linear(dim, geometry_dim)

    def forward(self, tokens):
        return self.readout(tokens.mean(dim=1))


def geometry_loss(prediction, target, sample_mask, coordinate_mask=None):
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError('Geometry predictions and targets must match [B,D].')
    mask = torch.ones_like(target) if coordinate_mask is None else coordinate_mask
    if mask.shape != target.shape or not torch.all((mask == 0) | (mask == 1)):
        raise ValueError('Geometry coordinate validity must be binary and match [B,D].')
    valid = sample_mask.reshape(-1).float() * (mask.sum(-1) > 0).float()
    if valid.shape != prediction.shape[:1] or not torch.all((valid == 0) | (valid == 1)):
        raise ValueError('Geometry sample validity must be binary and match [B].')
    usable = mask.bool() & valid[:, None].bool()
    if not torch.isfinite(target[usable]).all():
        raise ValueError('Valid geometry coordinates must be finite.')
    # Replace invalid values before SmoothL1 so masked NaNs cannot poison gradients.
    clean_target = torch.where(usable, target.float(), prediction.detach().float())
    error = F.smooth_l1_loss(prediction.float(), clean_target, beta=1., reduction='none')
    per_example = (error * mask).sum(-1) / (mask.sum(-1) + 1e-6)
    return (per_example * valid).sum() / (valid.sum() + 1e-6)
