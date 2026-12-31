"""The snipped spot: a sheet of glass over the live screen. Nothing is drawn where the UI is at rest,
so what you see there is the real thing. Only a part that has left its place is drawn, plus a patch of
background where it used to be."""
import os
import time
from functools import lru_cache
import cv2
import numpy as np
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_RENDER_DRIVER", "opengl")  # the one that can do see-through
os.environ.setdefault("SDL_RENDER_SCALE_QUALITY", "linear")
os.environ.setdefault("SDL_WINDOW_NO_ACTIVATION_WHEN_SHOWN", "1")
import pygame
from pygame._sdl2 import video
from . import screen
from .crowd import Crowd
from .sheet import Reader, read
from .watch import Watch

ELBOW_ROOM = 110  # pixels around the snip whose UI can join in
ENOUGH = 760, 560  # a small snip looks further around, to about this size
DOUBT = .12  # seconds that what we know about the screen still counts after you've switched windows
TRUST = .3  # seconds until a window we've turned to is really there, and what's on the screen counts again
PATCH = 3  # clean background where something has left
PLENTY = .3  # UI that can fill this much of the snip is enough to play with; else look all over the screen


@lru_cache(8)
def _taper(size, n):
    """Weights that blur a line of this length, more and more with every step."""
    one = np.eye(size, dtype=np.float32)
    return np.array([cv2.GaussianBlur(one, (1, 0), 0, sigmaY=.8 + .9 * k, borderType=cv2.BORDER_REPLICATE) for k in range(n)])


def _beside(edge, n):
    """Carries the picture on past its edge: something that's cut off there tapers away, into what there's more of."""
    edge = edge.astype(np.float32)
    lean = (edge.mean() - .5) * np.minimum(1, np.arange(n) / 12)
    return (_taper(len(edge), n) @ edge + lean[:, None] > .5).astype(np.float32)


def fit(mask, w, h):
    """The 4:3 picture centred in any shape, carried on at the sides. Long or tall snips get several in a row."""
    mask = mask.astype(np.float32)
    mh, mw = mask.shape
    if w / h > 4.5 or h / w > 3.5:
        wide = w > h
        n = max(2, round(w / (h * 2.2) if wide else h / (w * 1.4)))
        part = fit(mask, w // n, h) if wide else fit(mask, w, h // n)
        return cv2.resize(np.hstack([part] * n) if wide else np.vstack([part] * n), (w, h))
    k = min(w / mw, h / mh)
    x, y = round((w / k - mw) / 2), round((h / k - mh) / 2)
    if x > 0:
        mask = np.hstack((_beside(mask[:, 0], x)[::-1].T, mask, _beside(mask[:, -1], x).T))
    if y > 0:
        mask = np.vstack((_beside(mask[0], y)[::-1], mask, _beside(mask[-1], y)))
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


def put(rows, pics):
    """Draws what a frame is made of, back to front. Each row: the number of a sheet of pictures, whose it is, a tone or
    PATCH, from where on the sheet (x, y, w, h), to where, how it's turned, and how visible it is."""
    for n, _, _, sx, sy, sw, sh, x, y, w, h, a, seen in rows:
        pic = pics[n]
        pic.alpha = int(255 * seen)
        pic.draw((sx, sy, sw, sh), pygame.FRect(x, y, w, h), a)
        pic.alpha = 255


class Stage:
    def __init__(self, rect, still=None, recordable=False, bold=False, every=True, desktop=None):
        """rect: x0,y0,x1,y1 on the desktop. still: a screenshot to play on, unseen, for tests.
        bold: writing in the figure stands out more than it does in reality. every: not just words and
        icons, but tab bars, rows, fields and so on too. desktop: if the still is a desktop with nothing open, what's on it."""
        ox, oy, W, H = (0, 0, still.shape[1], still.shape[0]) if still is not None else screen.desktop()
        x0, y0, x1, y1 = max(0, rect[0]), max(0, rect[1]), min(W, rect[2]), min(H, rect[3])
        bw, bh = x1 - x0, y1 - y0
        self.still, self.bold, self.every, self.desktop, self.reader = still, bold, every, desktop, None
        long = bw / bh > 4.5 or bh / bw > 3.5  # several pictures in a row
        span = min(bh, bw / 1.05 if long else bw * .75)  # how tall one picture is
        self.unit = min(92, max(16, span / 6))
        near = max(ELBOW_ROOM, (ENOUGH[0] - bw) // 2), max(ELBOW_ROOM, (ENOUGH[1] - bh) // 2)
        for ex, ey in (near, (W, H)):
            X0, Y0, X1, Y1 = max(0, x0 - ex), max(0, y0 - ey), min(W, x1 + ex), min(H, y1 + ey)
            self.w, self.h = X1 - X0, Y1 - Y0
            self.box = (x0 - X0, y0 - Y0, x1 - X0, y1 - Y0)
            if still is not None:
                self.eye = lambda a=X0, b=Y0, c=X1, d=Y1: lambda: np.ascontiguousarray(self.still[b:d, a:c])
            else:
                self.eye = lambda a=X0, b=Y0, c=X1, d=Y1: screen.Grab(a + ox, b + oy, c - a, d - b)
            self.goes_on = X0 > 0, Y0 > 0, X1 < W, Y1 < H
            self.area = X0 + ox, Y0 + oy, X1 + ox, Y1 + oy
            self.scene, sheet = self.build(self.eye()())
            self.crowd = Crowd(self.w, self.h, self.scene, span, bw * bh, self.box)
            if self.crowd.supply() > PLENTY * bw * bh or (self.w, self.h) == (W, H):
                break
        self.before = None

        pygame.display.init()
        pygame.display.gl_set_attribute(pygame.GL_ALPHA_SIZE, 8)
        self.window = pygame.Window("Bad Apple", (self.w, self.h), position=(X0 + ox, Y0 + oy),
                                    borderless=True, always_on_top=True, hidden=True)
        self.gpu = video.Renderer(self.window, vsync=False)
        self.under = self._texture(np.dstack((self.scene.page, np.full((self.h, self.w), 255, np.uint8)))) if still is not None else None
        self.cast, self.born, self.side = [], None, None
        self.sheets = self.turns = self.trust = 0  # turns: how often another window came to the front
        self._use(sheet)
        self.watch, self.hwnd, self.front, self.check, self.wait, self.doubt = None, 0, None, 0, .25, None
        self._draw()
        if still is None:
            self.hwnd = screen.own_window()
            screen.make_glass(self.hwnd)
            alone = not recordable and screen.unseen(self.hwnd, True)
            self.window.show()
            screen.make_glass(self.hwnd)  # showing it resets some of this
            screen.stay_on_top(self.hwnd)
            for _ in range(3):  # Windows takes its time over the first ones
                self._draw()
            self.front = screen.in_front()[:2]
            if alone:
                self.reader = Reader()
                self.watch = Watch(self.eye, self.build, self.scene, lambda: screen.on_desktop(self.area))
                for _ in range(8):  # its first looks at the screen hold up drawing; get that over with
                    time.sleep(.02)
                    self._draw()

    def build(self, page):
        desktop = screen.desk(self.area) if self.still is None else self.desktop
        how = page, self.unit, self.goes_on, self.every, desktop
        return self.reader(*how) if self.reader else read(*how)

    def _texture(self, rgba):
        t = video.Texture.from_surface(self.gpu, pygame.image.frombuffer(np.ascontiguousarray(rgba), (rgba.shape[1], rgba.shape[0]), "RGBA"))
        t.blend_mode = 1
        return t

    def prepared(self, scene, sheet):
        """For turn_to: a window that's been read ahead, so that its UI can take over at once."""
        self.sheets += 1
        sheet.number = self.sheets
        return scene, sheet, self._texture(sheet.rgba)

    def turn_to(self, prepared):
        """The screen is about to show this window, so carry on with its UI right away."""
        self.crowd.fresh[:] = False  # what's away from home now hasn't got one any more
        self.scene, sheet, pics = prepared
        self._use(sheet, self.crowd.recast(self.scene, ahead=True), pics)
        self.turns, self.trust, self.doubt = self.turns + 1, time.perf_counter() + TRUST, None
        if self.watch:
            self.watch.turn_to(self.scene, TRUST)

    def _use(self, sheet, guests=(), pics=None):
        """guests: which of the ones so far carry on for a while, after the new ones."""
        self.now = (self.scene, sheet, pics) if pics else self.prepared(self.scene, sheet)
        pics, n = self.now[2], len(self.scene.parts)
        old = self.cast, self.born, self.side
        # Everyone brings their own picture: the part, the packed pictures it's in, and its number there.
        self.cast = [(p, pics, sheet, k) for k, p in enumerate(self.scene.parts)] + [old[0][k] for k in guests]
        # A dark page brightens under the filter, a light page dims.
        small = cv2.resize(self.scene.bare, (self.w // 8, self.h // 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        self.ground = cv2.GaussianBlur(small @ np.array([.3, .59, .11], np.float32), (0, 0), 4)
        self.born = np.array([c[0].dark for c in self.cast], float)
        self.side = self.born.copy()
        if len(guests):
            self.side[n:] = old[2][guests]

    def _dark(self, x, y):
        """1 where the page is dark."""
        g = self.ground
        return g[np.clip((y / 8).astype(int), 0, g.shape[0] - 1), np.clip((x / 8).astype(int), 0, g.shape[1] - 1)] < 118

    def target(self, black):
        """Where it's black, on the crowd's grid, and how it got there from the last frame."""
        x0, y0, x1, y1 = self.box
        h, w = max(8, (y1 - y0) // 4), max(8, (x1 - x0) // 4)
        fig, g = fit(black, w, h), self.crowd
        to = np.float32([[(x1 - x0) / w / g.cell, 0, x0 / g.cell], [0, (y1 - y0) / h / g.cell, y0 / g.cell]])
        return cv2.warpAffine(fig, to, (g.gw, g.gh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), self._flow(fig)

    def _flow(self, fig):
        """Follows every bit of the figure from the last frame to this one."""
        k = min(1, 200 / max(fig.shape))
        small = cv2.resize(fig, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        now = (cv2.GaussianBlur(small, (0, 0), 1.5) * 255).astype(np.uint8)
        last, self.before = self.before, now
        if last is None or cv2.absdiff(last, now).mean() > 40:
            return None  # a cut to another scene: nothing to follow
        v = cv2.calcOpticalFlowFarneback(last, now, None, .5, 3, 21, 2, 7, 1.5, 0)
        x0, y0, x1, y1 = self.box
        sx, sy = (x1 - x0) / v.shape[1], (y1 - y0) / v.shape[0]

        def at(p):
            c = np.clip(((p[:, 1] - y0) / sy).astype(int), 0, v.shape[0] - 1), np.clip(((p[:, 0] - x0) / sx).astype(int), 0, v.shape[1] - 1)
            return np.clip(v[c] * (sx, sy), -90, 90)
        return at

    def _keep_up(self):
        """Follow whatever you're doing on the screen."""
        if not self.hwnd:
            return
        front = screen.in_front()[:2]
        if front != self.front:  # another window, or this one moved, so have a look right away
            self.front = front
            if time.perf_counter() > self.trust:  # else that's the one we've turned to
                self.turns, self.doubt = self.turns + 1, time.perf_counter() + DOUBT
                if self.watch:
                    self.watch.hurry()
        if self.doubt and time.perf_counter() > self.doubt:  # takes too long: trust nothing until it's done
            self.crowd.fresh[:], self.doubt = False, None
        if time.perf_counter() > self.check:
            if screen.above(self.hwnd):  # going back on top can take a moment, so try less and less often
                screen.stay_on_top(self.hwnd)
                self.wait = min(8, self.wait * 2)
            else:
                self.wait = .25
            self.check = time.perf_counter() + self.wait
        if self.watch:
            new, seen = self.watch.new, self.watch.fresh
            if new:
                self.scene, sheet = new
                self._use(sheet, self.crowd.recast(self.scene))
                self.watch.new = self.doubt = None
            elif seen and seen[0] is self.scene:
                self.crowd.fresh[:len(seen[1])], self.doubt = seen[1], None

    def frame(self, mask, t, soon=None):
        """mask: True where the video is dark. soon: the same a few frames later, which is where parts
        head for, as they take that long to get there."""
        pygame.event.pump()
        self._keep_up()
        self.crowd.step(*self.target(mask if soon is None else soon))
        self._draw()
        return True

    def _draw(self):
        self._paint()
        self.gpu.present()

    def _paint(self):
        self.gpu.draw_color = (0, 0, 0, 0)
        self.gpu.clear()
        if self.under:
            self.under.draw()
        self.rows, pics = [], {}
        g, add = self.crowd, self.rows.append
        gone = g.away().tolist()
        apart = set(gone)
        for k in gone:
            if g.fresh[k]:
                p, pic, sheet, j = self.cast[k]
                pics[sheet.number] = pic
                x, y, w, h = (sheet.below if p.on in apart else sheet.patch)[j]
                add((sheet.number, j, PATCH, x + 1, y + 1, w - 2, h - 2, *p.at, w - 2, h - 2, 0, 1))
        i = g.order()
        side = self._dark(*g.pos[i].T)
        self.side[i] += (side - self.side[i]) * .3
        # Dark words from a light page would vanish over a dark one, so there they always change.
        glow = np.maximum(g.glow[i] * self.bold, np.abs(self.side[i] - self.born[i]))
        for k, (x, y), z, a, f, s, seen in zip(i.tolist(), g.pos[i].tolist(), g.zoom[i].tolist(), g.angle[i].tolist(), glow.tolist(), self.side[i].tolist(), g.fade[i].tolist()):
            (p, pic, sheet, j), small = self.cast[k], z < .6
            pics[sheet.number] = pic
            for tone, share, which in ((0, 1, sheet.own), (1, f * s, sheet.up), (2, f * (1 - s), sheet.down)):
                if share < .01 or which is sheet.own and f > .99 and not .01 < s < .99:
                    continue
                src = which[small][j]
                w, h = p.w * z * src[2] / (src[2] - 2), p.h * z * src[3] / (src[3] - 2)
                add((sheet.number, j, tone, *src, x - w / 2, y - h / 2, w, h, a, share * seen))
        put(self.rows, pics)

    def settle(self, k):
        """The end: everyone walks home."""
        pygame.event.pump()
        self._keep_up()
        for _ in range(2):
            self.crowd.step(np.ones((self.crowd.gh, self.crowd.gw), np.float32))
        if k >= 1:
            self.crowd.everyone_home()
        self._draw()

    def picture(self):
        """What's on stage now, for tests."""
        self._paint()
        s = self.gpu.to_surface()
        return np.frombuffer(pygame.image.tobytes(s, "RGB"), np.uint8).reshape(self.h, self.w, 3)

    def close(self):
        if self.reader:
            self.reader.close()
        if self.watch:
            self.watch.stop()
        # Pictures must go before the renderer that owns them, and that before the window.
        self.under = self.cast = self.now = self.gpu = None
        self.window.destroy()
