"""Loss of both U-Nets (Project.md 4), computed on labelled cells only.

For each labelled cell of a tile, from the network output at its 3 x 3 window pixels:
    biomass   area-weighted mean of the 9 pixel predictions  -> Huber error against the standardised label
    class     area-weighted mean of the 9 pixels' class PROBABILITIES -> cross-entropy against the cell's class
              (no label is ever copied onto single pixels)
    loss = sum over cells of w * (huber + lam * cross-entropy) / sum of w        (w = 1 / number of tiles holding the cell)
With several outputs (UNet++ deep supervision) the same loss is computed for each and averaged with equal weights.
"""
import torch
import torch.nn.functional as F


def window_values(out, pos, r, c):
    """out (batch, channels, H, W) -> (cells, 9, channels): the 3 x 3 window of each cell, row by row."""
    a = torch.arange(3, device=out.device)
    rows = r[:, None] + a.repeat_interleave(3)[None]
    cols = c[:, None] + a.repeat(3)[None]
    return out[pos[:, None], :, rows, cols]


def cell_loss(out, cells, lam, delta):
    v = window_values(out.float(), cells["pos"], cells["r"], cells["c"])          # (m, 9, 1 + classes)
    w9, w = cells["w9"], cells["cell_weight"]
    biomass = (v[..., 0] * w9).sum(1) / w9.sum(1)
    huber = F.huber_loss(biomass, cells["y"], reduction="none", delta=delta)
    # log of the weighted mean of the pixel probabilities, computed stably in log space
    log_p = F.log_softmax(v[..., 1:], dim=2)
    log_cell = torch.logsumexp(log_p + torch.log(w9 / w9.sum(1, keepdim=True))[..., None], dim=1)
    ce = -log_cell.gather(1, cells["cls"][:, None])[:, 0]
    return (w * (huber + lam * ce)).sum() / w.sum()


def total_loss(outputs, cells, lam, delta):
    """outputs: the list a model returns. Equal average of the same loss over them."""
    return sum(cell_loss(o, cells, lam, delta) for o in outputs) / len(outputs)
