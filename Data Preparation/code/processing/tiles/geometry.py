"""Tile layout of the U-Nets (Project.md 4). Used by pack.py and by the training code (a copy travels in the package).

All positions are pixels of the 10 m grid (see gedi/cells.py), counted from its top-left corner.
  block  64 x 64 pixels; block (br, bc) starts at pixel (64 br, 64 bc). The data are stored once, as blocks.
  tile   128 x 128 pixels = 2 x 2 blocks; tile (tr, tc) = blocks (tr, tc) .. (tr + 1, tc + 1). Tiles therefore start every
         64 pixels (half overlap).
  window the 3 x 3 pixels of a label cell, from (win_row0, win_col0).

Training: a cell is used in a tile only if its WHOLE window is inside the tile, and then with weight 1 / n, where n is the
number of tiles that hold its whole window (1, 2 or 4), so every cell counts once in total.
Prediction: every tile that overlaps any window pixel is predicted and the overlaps are blended.
Block and tile positions are bookkeeping only: they are never given to a network (no location inputs).
"""
BLOCK = 64
TILE = 128
STRIDE = BLOCK
WIN = 3


def _containing(p0):
    """Tile indices (one axis) that hold the whole window starting at pixel p0."""
    first = -(-(p0 + WIN - TILE) // STRIDE)                  # ceil
    return [t for t in range(first, p0 // STRIDE + 1) if t >= 0]


def _overlapping(p0):
    """Tile indices (one axis) that hold at least one pixel of the window starting at pixel p0."""
    first = -(-(p0 - TILE + 1) // STRIDE)
    return [t for t in range(first, (p0 + WIN - 1) // STRIDE + 1) if t >= 0]


def tiles_containing(win_row0, win_col0):
    """Training tiles of a cell: those with its whole window inside."""
    return [(r, c) for r in _containing(int(win_row0)) for c in _containing(int(win_col0))]


def tiles_overlapping(win_row0, win_col0):
    """Prediction tiles of a cell: those with any of its window pixels inside."""
    return [(r, c) for r in _overlapping(int(win_row0)) for c in _overlapping(int(win_col0))]


def blocks_of_tile(tr, tc):
    """The 4 blocks of a tile, row by row."""
    return [(tr, tc), (tr, tc + 1), (tr + 1, tc), (tr + 1, tc + 1)]


def blocks_needed(win_row0, win_col0):
    """Sorted blocks of every tile that overlaps any of the windows (enough for training and for prediction)."""
    need = set()
    for r, c in zip(win_row0, win_col0):
        for tile in tiles_overlapping(r, c):
            need.update(blocks_of_tile(*tile))
    return sorted(need)


def blend_weights():
    """(128, 128) weights for averaging overlapping tile predictions (decided 2026-11-27): a smooth bell, highest at the
    tile centre and small but above zero at the edges (sin^2 along each axis)."""
    import numpy as np
    w = np.sin(np.pi * (np.arange(TILE) + 0.5) / TILE) ** 2
    return np.outer(w, w)


def window_from_blocks(blocks, index, win_row0, win_col0):
    """The (channels, 3, 3) window cut from the block array. blocks: (n, channels, 64, 64); index: (br, bc) -> position."""
    import numpy as np
    out = np.empty((blocks.shape[1], WIN, WIN), blocks.dtype)
    for a in range(WIN):
        for b in range(WIN):
            r, c = int(win_row0) + a, int(win_col0) + b
            out[:, a, b] = blocks[index[(r // BLOCK, c // BLOCK)], :, r % BLOCK, c % BLOCK]
    return out
