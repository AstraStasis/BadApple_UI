"""Spreading a set of points over a figure (used for the desktop icons)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def assign(old_xy, new_xy):
    """Which piece goes to which target, moving as little as possible. -> (pieces, targets)"""
    d = ((old_xy[:, None, :] - new_xy[None, :, :]) ** 2).sum(2)
    return linear_sum_assignment(d)


class Flock:
    """N points that spread over a figure and follow it from frame to frame."""

    def __init__(self, n, seed=7):
        self.n, self.rng, self.pts = n, np.random.default_rng(seed), None

    def follow(self, mask, steps=2):
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            self.pts = None
            return None
        px = np.column_stack((xs, ys)).astype(np.float32) + 0.5
        p = np.pad(mask, 1)
        inside = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        weight = np.where(inside[ys, xs], 1.0, 2.5)  # outlines carry the likeness
        if self.pts is None:
            self.pts = px[self.rng.choice(len(px), self.n, replace=len(px) < self.n)].copy()
            steps = 8
        for _ in range(steps):
            d = ((px[:, None, :] - self.pts[None]) ** 2).sum(2)
            near = d.argmin(1)
            total = np.bincount(near, weight, self.n)
            have = total > 0
            for k in (0, 1):
                self.pts[have, k] = np.bincount(near, weight * px[:, k], self.n)[have] / total[have]
            lost = np.flatnonzero(~have)
            if len(lost):  # stranded points jump to wherever coverage is worst
                gap = np.argsort(d.min(1))[::-1]
                self.pts[lost] = px[gap[np.arange(len(lost)) * 3 % len(gap)]]
        return self.pts
