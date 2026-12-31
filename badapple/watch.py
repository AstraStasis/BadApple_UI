"""Keeps an eye on the live screen while the show runs, so alt-tab, scrolling and typing just work."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from . import parts


def changed(a, b):
    """1 where two screenshots differ visibly."""
    d = cv2.absdiff(a, b)
    return (cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2]) > 10).astype(np.uint8)


def still_there(off, scene):
    """Which residents' real selves are still where we found them?"""
    if not scene.parts:
        return np.ones(0, bool)
    h, w = off.shape
    total = cv2.integral(off)
    x, y, pw, ph = np.array([(*p.home, p.w, p.h) for p in scene.parts]).T
    x0, x1 = (np.clip(np.round(x + s * pw / 2), 0, w).astype(int) for s in (-1, 1))
    y0, y1 = (np.clip(np.round(y + s * ph / 2), 0, h).astype(int) for s in (-1, 1))
    n = total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]
    return n <= .03 * pw * ph


def under(boxes, scene):
    """Who is, at least partly, under one of these?"""
    x, y, w, h = np.array([(*p.home, p.w / 2, p.h / 2) for p in scene.parts]).reshape(-1, 4).T
    out = np.zeros(len(x), bool)
    for x0, y0, x1, y1 in boxes:
        out |= (x + w > x0) & (x - w < x1) & (y + h > y0) & (y - h < y1)
    return out


class Watch(threading.Thread):
    """Runs beside the show. `fresh` says who may still be moved; `new` holds a rebuilt scene
    once the screen has turned into something else."""
    EVERY, PATIENCE = .05, 1.2  # seconds
    HASTE = .35  # patience on the desktop: windows have faded out by then, and a moving wallpaper never stops
    OTHER, TIRED = .4, 3  # a moving wallpaper is looked at again once this much of it has been different for so long

    def __init__(self, eye, build, scene, desktop=lambda: None):
        """eye(): makes a function that returns the live picture. build(page): scene and its pictures.
        desktop(): see screen.on_desktop."""
        super().__init__(daemon=True)
        self.eye, self.build, self.scene, self.desktop = eye, build, scene, desktop
        self.fresh, self.new, self.over, self.soon = None, None, False, threading.Event()
        self.turn, self.blind, self.lock = 0, 0, threading.Lock()
        self.start()

    def hurry(self):
        """Something happened, so look now."""
        self.fresh = None
        self.soon.set()

    def turn_to(self, scene, wait):
        """From now on it's this one. It takes so many seconds to show up, so don't look until then."""
        with self.lock:  # whatever is being read at the moment is of the window before, so forget that
            self.turn, self.blind = self.turn + 1, time.perf_counter() + wait
            self.scene, self.fresh, self.new = scene, None, None

    def run(self):
        look, last, since, job, turn = self.eye(), None, None, None, 0
        moving = 1.0  # how often the wallpaper moved lately
        with ThreadPoolExecutor(1) as pool:
            while True:
                self.soon.wait(self.EVERY)
                self.soon.clear()
                if self.over:
                    return
                now = look()
                with self.lock:
                    if turn != self.turn or time.perf_counter() < self.blind:
                        turn, last, since, job, moving = self.turn, None, None, None, 1.0
                        continue
                    if job and job.done() and self.new is None:  # the last one has been picked up
                        self.new, job, since = job.result(), None, None
                        self.scene = self.new[0]
                    scene = self.scene
                off = changed(now, scene.page)
                step = changed(now, last).mean() if last is not None else 1
                calm, last = step < .01, now
                bare = self.desktop()  # not None on the desktop with nothing open
                if bare is None or scene.desk is None:
                    moving = 1.0
                else:
                    moving += .1 * ((step > .0002) - moving)
                    if moving > .4:  # that's just what this wallpaper does, so carry on
                        self._tell(turn, scene, ~under(bare, scene))
                        since = since or time.perf_counter() if off.mean() > self.OTHER else None
                        if since and job is None and self.new is None and time.perf_counter() - since > self.TIRED:
                            job = pool.submit(self.build, now)
                        continue
                fresh = still_there(off, scene)
                self._tell(turn, scene, fresh)
                if off.mean() < .03 and fresh.mean() > .88 if len(fresh) else off.mean() < .01:
                    since = None
                    continue
                since = since or time.perf_counter()
                if job is None and self.new is None and (calm or time.perf_counter() - since > (self.PATIENCE if bare is None else self.HASTE)):
                    job = pool.submit(self.build, now)

    def _tell(self, turn, scene, fresh):
        with self.lock:
            if turn == self.turn:
                self.fresh = scene, fresh

    def stop(self):
        self.over = True
        self.soon.set()
        self.join(5)
