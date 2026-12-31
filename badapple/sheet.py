"""Reads a screenshot into a scene and packs its pictures. While the show runs, a helper process does
this, or the figure would stutter each time you switch to another window."""
import os
import pickle
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
from . import parts, wallpaper
from .matte import bleed, tones

LIGHTER, DARKER = .3, .6  # with bold on: how much writing brightens on a dark page and darkens on a light one


def _half(rgba):
    f = rgba.astype(np.float32)
    f[..., :3] *= f[..., 3:] / 255  # weigh by opacity, or dark fringes appear
    f = cv2.resize(f, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    f[..., :3] /= np.maximum(f[..., 3:] / 255, 1e-3)
    return bleed(f.clip(0, 255).astype(np.uint8))


class Sheet:
    """All pictures of a scene packed into one, so a new scene can go to the graphics card in one go."""

    def __init__(self, scene, width=2048):
        pics, n = [p.pix for p in scene.parts], len(scene.parts)
        both = [self._plain(p.pix) if p.plain and not p.solid else tones(p.pix, p.solid, LIGHTER, DARKER) for p in scene.parts]
        pics += [b[0] for b in both] + [b[1] for b in both]
        half = {id(p): _half(p) if min(p.shape[:2]) > 9 else p for p in pics}
        pics += [half[id(p)] for p in pics] + [p.patch for p in scene.parts] + [p.below for p in scene.parts]
        first = {}
        same = [first.setdefault(id(p), i) for i, p in enumerate(pics)]  # what's the same in all tones is packed once
        self.at, x, y, row = [None] * len(pics), 0, 0, 0
        for i in sorted(first.values(), key=lambda i: -pics[i].shape[0]):
            h, w = pics[i].shape[0] + 2, pics[i].shape[1] + 2  # a clear rim keeps turned edges smooth
            if x + w > width:
                x, y, row = 0, y + row, 0
            self.at[i] = (x, y, w, h)
            x, row = x + w, max(row, h)
        self.rgba = np.zeros((y + row + 1, width, 4), np.uint8)
        for i in first.values():
            (x, y, w, h), p = self.at[i], pics[i]
            p = cv2.copyMakeBorder(p, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
            p[[0, -1], :, 3] = p[:, [0, -1], 3] = 0
            self.rgba[y:y + h, x:x + w] = p
        self.at = [self.at[i] for i in same]
        # Each in full and in half size: as it is, for on a dark page, for on a light page.
        self.own, self.up, self.down = ((self.at[k * n:(k + 1) * n], self.at[(k + 3) * n:(k + 4) * n]) for k in range(3))
        self.patch, self.below = self.at[6 * n:7 * n], self.at[7 * n:]

    @staticmethod
    def _plain(p):
        c = p[..., :3].astype(np.float32)
        return tuple(np.dstack((t, p[..., 3:])).astype(np.uint8) for t in (c + (255 - c) * .25, c * .76))


def read(page, unit, goes_on, every, desk):
    """See parts.scan. desk: what's on it, if this is the desktop with nothing open. Returns the scene and its pictures."""
    scene = parts.scan(page, unit, goes_on, every) if desk is None else wallpaper.scan(page, unit, desk, every)
    scene.desk = desk
    return scene, Sheet(scene)


class Reader:
    """read(), but in a process of its own. It ends when this one does, however that happens."""

    def __init__(self):
        self.helper = subprocess.Popen(
            [sys.executable, "-m", "badapple.sheet"], cwd=Path(__file__).parent.parent, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)

    def __call__(self, *job):
        try:
            pickle.dump(job, self.helper.stdin, 5)
            self.helper.stdin.flush()
            done = pickle.load(self.helper.stdout)
        except (OSError, EOFError, ValueError, pickle.UnpicklingError):
            done = None
        return done or read(*job)  # the helper is gone or got stuck on this one, so do it here

    def close(self):
        self.helper.kill()
        self.helper.wait(5)


def main():
    cv2.setNumThreads(2)  # leave the rest of the computer to the show, and to you
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # nothing but answers may go there
    while True:
        try:
            job = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        try:
            done = read(*job)
            for p in done[0].parts:
                p.pix = p.patch = p.below = None  # they're in the packed pictures
        except Exception:
            done = None
        pickle.dump(done, out, 5)
        out.flush()


if __name__ == "__main__":
    from badapple import sheet  # under its own name, so the other side knows what it gets
    sheet.main()
