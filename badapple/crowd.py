"""The choreography. Black in the video is where the UI is, white is where there's none.

A black figure is made of UI: it takes what's around, and from then on that's its body. Every part is
carried and turned by the motion of the bit of figure it's in, lies along the outline the way fur or
scales do, and pushes against its neighbours so nobody ends up on top of another. Where the background
is black, UI simply stays where it belongs, and rows of it line the outline of the white. Whatever
is in the white and isn't needed anywhere fades away until its place turns black again. Every part
exists once.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

BACK = .52, .44  # black covering this much of the picture is a background, not a figure, until it's less than that
PART = .08  # and so much of the picture is each part of it at least, if it's in several
CALM = 3, 4  # words in a background get up when the white is this many usual heights away, and lie down again at this many
NEXT = .7, 1.3  # the same for pieces of UI and wallpaper, which draw a clear edge as they are
ROWS = 2  # so many rows of UI line the outline of a white figure
WIDE = 4  # and pieces of wallpaper fill up what's empty this far behind it, in usual heights
ASIDE = 2.4  # how far a white figure pushes them aside, before they vanish instead
ROW = 1.1  # how thick a row is, in usual heights
CLEAR = .15  # room between them and the white
LEND = 450  # how much rather a part that's got no place anyway is used for them than one that's at rest
AFAR = 900  # how much rather a part from inside the snip is used than one from outside
BEAT = 26  # frames in two beats of the song; the figure rocks in time with it
TIGHT = .16  # how far neighbours may stay pressed into each other before someone has to go
AIR = .06  # room kept clear around every part, compared to its usual height
FULL = 1.2  # no more parts join once they add up to this much of the figure's area; they overlap and stick out a little
ROUNDS = 4  # how often per frame neighbours shove each other
BIG, LONG = 14, 4  # a piece of UI may be as thick as the picture's height divided by this, and as long
SHARE = .5  # how much of the figure may be pieces of UI, rather than words
REACH = 260  # how many pixels further away a piece of UI may come from than a word
GO = 8  # one in this many may be sent home at once
REST = 60  # frames that a place along a white figure that someone was squeezed out of isn't filled again, or fewer the more the picture moves
STAY = 15  # frames until UI of the window before leaves even if the new one hasn't enough to replace it


def turn(a):
    """The short way round; a part lying the other way up lies the same way."""
    return (a + 90) % 180 - 90


class Crowd:
    def __init__(self, w, h, scene, span, room, box=None):
        """span: height of the picture in pixels, room: its area. They decide the size of the parts.
        box: where the picture is, x0, y0, x1, y1."""
        self.w, self.h, self.span, self.room, self.box = w, h, span, room, box or (0, 0, w, h)
        self.t, self.since, self.ground, self.rng = 0, 0, False, np.random.default_rng(4)
        self._cast(scene)

    def _cast(self, scene):
        self.size = np.array([(p.w, p.h) for p in scene.parts], float).reshape(-1, 2)
        self.shape = np.array([p.shape[:2] for p in scene.parts], float).reshape(-1, 2)  # its length and thickness
        self.axis = np.array([p.shape[2] for p in scene.parts], float)  # which way it's long
        self.show = np.array([p.show for p in scene.parts], float)
        self.home = np.array([p.home for p in scene.parts], float).reshape(-1, 2)
        self.plain = np.array([p.plain for p in scene.parts], bool)
        self.whole = np.array([p.whole for p in scene.parts], bool)
        self.idle = np.array([p.idle for p in scene.parts], bool)  # never part of a figure
        n = self.n = self.own = len(self.size)  # own: how many are from the window we know, the rest are from before
        self.on = np.array([p.on for p in scene.parts], int)  # the piece of wallpaper it's on, or -1
        words, any_ = ~self.plain & ~self.whole & ~self.idle, ~self.plain & ~self.idle
        real = self.size[words if words.sum() > 20 else any_]
        usual = float(np.median(real[:, 1])) if len(real) else 20
        # Nothing is ever doubled, so where there's little UI it stands larger, and where there's a lot, smaller.
        scale = np.clip((.34 * self.room / max(1, real.prod(1).sum())) ** .5, .75, 1.4)
        self.pitch = float(np.clip((usual + 1) * scale, 6, max(6, min(32, self.span / 25))))  # usual height of a part
        self.hair = (self.shape[:, 1] < .4 * self.pitch) & (self.shape[:, 0] > 2.5 * self.pitch)  # lines, only good along the outline
        self.cell = float(max(np.clip(self.pitch / 4, 1.5, 5), (self.w * self.h / 250e3) ** .5))  # finer would be too slow
        self.gw, self.gh = max(8, int(self.w / self.cell)), max(8, int(self.h / self.cell))
        x0, y0, x1, y1 = (int(round(v / self.cell)) for v in self.box)
        self.stage = np.zeros((self.gh, self.gw), np.uint8)
        self.full, self.far = np.zeros((self.gh, self.gw), np.float32), None
        self.stage[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = 1
        # Nobody should wander off the picture. This is how far inside it every spot is.
        full = np.pad(self.stage, 1)
        self.margin = ((cv2.distanceTransform(full, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - full, cv2.DIST_L2, 5))[1:-1, 1:-1]
                       * self.cell + 1.5 * self.pitch)
        low, high = ((self.home + k * self.size / 2) / self.cell for k in (-1, 1))
        edge = np.array([self.gw, self.gh])
        low = np.clip(np.floor(low), 0, edge - 1).astype(int)
        self.cells = low, np.clip(np.ceil(high).astype(int), low + 1, edge)
        self.fit = np.minimum(1.6, np.minimum((self.pitch / self.size[:, 1]) ** .8, 2.4 * self.pitch / self.size[:, 1])) if n else np.ones(0)
        # Pieces of UI stay as large as the picture allows, so you can tell what they are.
        if n:
            large = np.clip(np.minimum(self.span / BIG / self.shape[:, 1], self.span / LONG / self.shape[:, 0]), .3, 1)
            self.fit = np.where(self.whole, large, self.fit)
        self.pos, self.spot = self.home.copy(), self.home.copy()  # where it's seen, where it's heading
        self.angle, self.lean = np.zeros(n), np.zeros(n)  # the same for how it's turned
        self.zoom, self.goal, self.glow = np.ones(n), self.fit.copy(), np.zeros(n)
        self.aim = self.fit.copy()  # how large it should be where it is now
        self.paper = scene.desk is not None  # it's mostly wallpaper, which has no gaps
        self.taken, self.fresh = np.zeros(n, bool), np.ones(n, bool)  # fresh: the real one is still there
        self.lost, self.press = np.zeros(n), np.zeros(n)
        # A guest's real self is gone, because you switched to another window. It dances on until UI from
        # there takes over, and then fades.
        self.guest, self.fade, self.swap = np.zeros(n, bool), np.ones(n), 0
        self.unseen = np.zeros(n, bool)  # just arrived with a window that isn't on the screen yet
        self.hide = self.calm = np.zeros(n, bool)
        self.spare, self.lent, self.edge, self.aside = (np.zeros(n, bool) for _ in range(4))
        self.out = self.stage[self._at(self.home)] == 0

    @property
    def tilt(self):
        """How a part has to be turned to lie flat. Writing already does."""
        return self.axis * self.whole

    def supply(self):
        """How much area the UI here can fill, not counting blank panel."""
        return float((self.shape.prod(1) * self.fit ** 2)[~self.plain & ~self.idle].sum())

    KEPT = "pos", "spot", "angle", "lean", "zoom", "goal", "aim", "glow", "taken", "lost", "press", "fade"
    OWN = "size", "shape", "axis", "show", "home", "plain", "whole", "idle", "hair", "on", "fit", "fresh", "guest", "out"

    def recast(self, scene, ahead=False):
        """The screen changed. Parts that are still the same carry on as they were. Others that are in the
        figure stay as guests, after the new ones. Returns which of the old ones those are. ahead: the new
        window is only about to show up, so nobody has seen its UI in its own place yet."""
        self._part_ways()
        old = {k: getattr(self, k) for k in self.KEPT + self.OWN}
        key = lambda: [(round(x), round(y), int(w), int(h)) for (x, y), (w, h) in zip(self.home, self.size)]
        were = {k: i for i, k in enumerate(key()) if not (self.guest[i] and self.fade[i] < 1)}
        self._cast(scene)
        same = [(i, were[k]) for i, k in enumerate(key()) if k in were]
        stay = (old["guest"] | old["taken"]) & (old["fade"] > 0)
        self.unseen[:] = ahead
        if same:
            new, before = np.array(same).T
            for k in self.KEPT:
                getattr(self, k)[new] = old[k][before]
            stay[before] = self.unseen[new] = False
        stay = np.flatnonzero(stay)
        for k in self.KEPT + self.OWN:
            setattr(self, k, np.concatenate((getattr(self, k), old[k][stay])))
        m = self.n
        self.n = len(self.size)
        self.fresh[m:], self.guest[m:], self.plain[m:], self.on[m:] = False, True, False, -1
        self.unseen = np.concatenate((self.unseen, np.zeros(len(stay), bool)))
        self.swap, self.since = -(-len(stay) // 20), self.t  # so many are relieved per frame
        low, high = self.cells
        self.cells = np.vstack((low, np.zeros((len(stay), 2), int))), np.vstack((high, np.ones((len(stay), 2), int)))
        self.hide = self.calm = np.zeros(self.n, bool)
        self.spare, self.lent, self.edge, self.aside = (np.zeros(self.n, bool) for _ in range(4))
        return stay

    def _part_ways(self):
        """Whoever is away from home while the real one disappears becomes a guest. Whoever is
        out of sight then can still help out, until we know the new ones."""
        self.spare |= self.hide & ~self.fresh & ~self.idle
        moved = (self.taken | (np.abs(self.pos - self.home).max(1) > .5)) & (self.fade > 0)
        self.guest = (self.guest | moved) & ~self.fresh

    def _relieve(self):
        """Lets some guests go, for as many as there are new parts to take their place. After a while the rest too."""
        guests = np.flatnonzero(self.guest & self.taken)
        area = self.shape.prod(1) * self.fit ** 2
        spare = area[self.fresh & ~self.taken & ~self.plain & ~self.idle & ~self.calm].sum()
        for k in self.rng.permutation(guests)[:self.swap].tolist():
            spare -= area[k]
            if spare < 0 and (self.t - self.since < STAY or not self.fresh.any()):
                break
            self.taken[k] = False

    # ---- one frame --------------------------------------------------------------------
    def step(self, black, flow=None):
        """black: how much of each cell is black, carried on past the edges of the picture. flow: tells how
        far the picture moved at given places since the last frame, or None right after a cut."""
        self.t += 1
        self._part_ways()
        dark = (black > .5).astype(np.uint8)
        # A white speck smaller than a word would only stir up what's around it.
        _, label, stats, _ = cv2.connectedComponentsWithStats(1 - dark)
        speck = stats[:, 4] < 1.4 * (self.pitch / self.cell) ** 2
        speck[0] = False
        dark[speck[label]] = 1
        deep = cv2.distanceTransform(dark, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - dark, cv2.DIST_L2, 5)
        was = self.far
        self.far = np.clip(cv2.GaussianBlur(deep, (0, 0), .8), -1e4, 1e4) * self.cell  # pixels away from the white, or into it
        near = np.abs(self.far) < 3 * self.pitch
        moved = np.abs(self.far - was)[near].mean() / self.pitch if was is not None and near.any() else 1
        self.full = self.full - 1 - 60 * moved
        self.deep = np.minimum(self.far, self.margin)
        self.gy, self.gx = np.gradient(self.deep / self.cell)
        self._look(dark)
        self.fade[self.unseen & ~self.calm & ~self.out] = 0  # so they come up right where the figure needs them
        self.lent &= self.taken
        self.taken &= ~(self.calm & ~self.out & ~self.guest & ~self.lent)
        if (dark & self.stage).any():
            self._along()
            self._ride(flow)
            self._leave()
            self._relieve()
            self._shove()
            self._join(dark)
            self._settle()
        else:
            self.taken[:] = self.aside[:] = False
        self._move()

    def _look(self, dark):
        """What the picture is like where everyone belongs: white, calm black, or something in between."""
        (x0, y0), (x1, y1) = (c.T for c in self.cells)
        size = (x1 - x0) * (y1 - y0)

        def share(m):
            t = cv2.integral(m.astype(np.uint8))
            return (t[y1, x1] - t[y0, x1] - t[y1, x0] + t[y0, x0]) / size
        on = self.stage > 0
        _, label, stats, _ = cv2.connectedComponentsWithStats(dark & self.stage)
        self.ground = bool((dark & self.stage).sum() > BACK[self.ground] * on.sum())
        big = (stats[:, 4] > PART * on.sum()) & self.ground
        big[0] = False
        self.back = big[label]
        # A small white figure needs finer UI around it.
        self.fine = float(np.clip(-self.far[on].min() / (3 * self.pitch), .62, 1)) if self.back.any() and on.any() else 1.
        up, down = (np.where(self.whole, *(share(on & ~(self.back & (self.far > k * self.pitch * self.fine))) == 0 for k in ks)) for ks in zip(NEXT, CALM))
        self.calm = np.where(self.taken | (self.fade < .5), down, up)
        self.white = share(on & (dark == 0))

    def _at(self, p):
        return (np.clip((p[:, 1] / self.cell).astype(int), 0, self.gh - 1), np.clip((p[:, 0] / self.cell).astype(int), 0, self.gw - 1))

    def _along(self):
        """Which way parts lie: along the nearest outline, blending smoothly in between."""
        smooth = cv2.GaussianBlur(self.far, (0, 0), 2)[::2, ::2]  # every other cell will do
        gy, gx = np.gradient(smooth)
        blur = lambda m: cv2.GaussianBlur(m, (0, 0), max(1, self.pitch / self.cell / 2))
        self.bend = blur(gx * gx - gy * gy), blur(2 * gx * gy)

    def _way(self, y, x):
        """That direction in these cells."""
        a, b = (m[y // 2, x // 2] for m in self.bend)
        return turn(np.degrees(np.arctan2(b, a)) / 2 + 90)

    def _discs(self, i):
        """Each part as a string of discs along its length, or a few strings side by side for a thick one:
        simple to push around, and it turns by itself."""
        long, thick = (self.shape[i] * self.goal[i, None]).T
        rows = np.clip(np.round(thick / (1.3 * self.pitch)), 1, 3).astype(int)
        r = np.maximum(thick / rows / 2, 1)
        reach = np.maximum(long / 2 - r, 0)
        cols = np.clip(np.ceil(reach / r * np.where(rows > 1, .8, 1)).astype(int) + 1, 1, 9)
        n = rows * cols
        who = np.repeat(np.arange(len(i)), n)
        k = np.arange(len(who)) - np.repeat(np.cumsum(n) - n, n)
        c, q = cols[who], rows[who]
        off = np.where(c > 1, (2 * (k % c) / np.maximum(c - 1, 1) - 1) * reach[who], 0)
        side = (2 * (k // c) - q + 1) * r[who]
        a = np.radians(self.lean[i] + self.axis[i])[who]
        arm = np.column_stack((np.cos(a) * off - np.sin(a) * side, np.sin(a) * off + np.cos(a) * side))
        return who, r[who] + min(1.2, AIR * self.pitch), arm, self.spot[i][who] + arm, n

    def _push(self, i, who, arm, r, force, n, share):
        """Moves and turns parts by what happens to their discs."""
        m = len(i)
        for d in (0, 1):
            self.spot[i, d] += np.bincount(who, force[:, d], m) / share
        twist = np.bincount(who, arm[:, 0] * force[:, 1] - arm[:, 1] * force[:, 0], m)
        self.lean[i] += np.degrees(np.clip(twist / (np.bincount(who, (arm ** 2).sum(1), m) + np.bincount(who, r ** 2, m)), -.35, .35))

    def _ride(self, flow):
        i = np.flatnonzero(self.taken)
        if flow is not None and len(i):
            who, r, arm, p, n = self._discs(i)
            self._push(i, who, arm, r, flow(p), n, n)

    def _leave(self):
        i = np.flatnonzero(self.taken)
        if not len(i):
            return
        who, r, arm, p, n = self._discs(i)
        out = np.bincount(who, self.deep[self._at(p)] < -r * .6, len(i)) / n
        self.lost[i] = np.where(out > .55, self.lost[i] + 1 + 2 * (self.deep[self._at(self.spot[i])] < -self.pitch * 3), 0)
        self.taken[i[self.lost[i] > 3]] = False
        self.taken[i[self.hair[i] & (self.far[self._at(self.spot[i])] > 2.2 * self.pitch)]] = False
        at = self._at(self.spot[i])
        self.taken[i[self.back[at] & (self.far[at] > ((WIDE if self.paper else ROWS * ROW) + 1.3) * self.pitch)]] = False
        # The figure got smaller here: whoever is squeezed most is free to go, a few at a time.
        i = i[self.taken[i]]
        tight = np.where(self.press[i] > TIGHT, self.press[i] + self.plain[i] * .3, 0)
        order = np.argsort(-tight)[:max(2, int(len(i) // GO))]
        for k in i[order[tight[order] > 0]].tolist():
            self.taken[k] = False
            self._stamp(self.full, k, value=REST)

    def _shove(self):
        """A white figure pushes the pieces of wallpaper it touches aside, just as far as it has to. So they
        line its outline, and the rest of the picture stays whole."""
        self.aside = np.zeros(self.n, bool)
        if not self.paper or not self.back.any():
            return
        i = np.flatnonzero(self.whole & self.fresh & ~self.taken & ~self.calm & ~self.out & (self.white < .55))
        if not len(i):
            return
        who, r, arm, p, n = self._discs(i)
        off = np.zeros((len(i), 2))
        for _ in range(5):
            c = self._at(p + off[who])
            need = np.clip(r * .85 + CLEAR * self.pitch - self.far[c], 0, None)
            total = np.maximum(np.bincount(who, need, len(i)), 1e-6)
            for d, g in enumerate((self.gx, self.gy)):
                off[:, d] += np.bincount(who, g[c] * need * need, len(i)) / total
        left = np.zeros(len(i))
        np.maximum.at(left, who, np.clip(r * .85 - self.far[self._at(p + off[who])], 0, None))
        good = (left < .35 * self.pitch) & (np.hypot(*off.T) < ASIDE * self.pitch)
        self.aside[i[good]] = True
        self.spot[i[good]] += off[good]

    def _join(self, dark):
        row = ROW * self.pitch * self.fine
        lined = self.back & (self.far > CLEAR * self.pitch)
        cover = (dark & self.stage) * (~self.back | lined & (self.far < (WIDE * self.pitch if self.paper else CLEAR * self.pitch + ROWS * row))).astype(np.uint8)
        where = cover.copy()
        at = self._at(self.home)
        rest = self.calm & ~self.taken & ~self.idle & ~self.out & self.fresh
        for k in np.flatnonzero(self.aside | rest & (self.far[at] < (ROWS + 5) * self.pitch)).tolist():
            self._stamp(cover, k)
        area = (cover * ~self.back).sum() * self.cell ** 2
        for k in np.flatnonzero(self.taken).tolist():
            self._stamp(cover, k)
        cover[(self.full > 0) & self.back] = 0
        ready = self.fresh & ~self.taken & ~self.idle & (self.out | ~self.calm) & ~self.aside
        if not (ready & ~self.plain).any():  # the new window hasn't been looked at yet, so make do
            again = (self.guest & (self.fade > .3) | self.spare) & ~self.taken
            if self.fresh.any():
                again[self.own:] = False  # they've been let go for good
            ready |= again
        size = self.shape.prod(1) * self.fit ** 2
        here = self.taken & ((where * ~self.back)[self._at(self.spot)] > 0)
        tally = [size[here].sum(), size[here & self.whole].sum()]
        # UI the black has just reached gets up right where it is.
        close = np.hypot(*(self.pos - self.home).T) < 60
        for k in np.flatnonzero(ready & close & ~self.out & ~self.guest & ~self.plain & ~self.hair & (cover[at] > 0) & ~self.back[at]).tolist():
            r = int(np.hypot(*self.shape[k]) * self.fit[k] / self.cell / 2) + 2
            y, x = max(0, at[0][k] - r), max(0, at[1][k] - r)
            here = cover[y:y + 2 * r + 2, x:x + 2 * r + 2]
            spot = np.zeros_like(here)
            self.goal[k] = self.fit[k]
            self._stamp(spot, k, self.home[k] - (x * self.cell, y * self.cell), 0, 1)
            on = spot > 0
            if here[on].sum() > .7 * on.sum():
                self._take(k, self.home[k], 0)
                tally[0] += size[k]
                here[on] = 0
                ready[k] = False
        self._fill(cover * ~self.back, ready, self.fit, area, tally)
        if self.back.any():
            slim = np.minimum(self.fit, 1.25 * self.pitch / self.shape[:, 1]) * self.fine
            lend = rest & ~self.taken & ~self.plain & ~self.whole  # a word leaves hardly a hole, a bar does
            for n in range(ROWS):  # the one right along the outline comes first, whatever it takes
                last = n and self.paper
                self._fill(cover * (lined & (last | (self.far < CLEAR * self.pitch + (n + 1) * row))), ready, self.fit if last else slim, None, tally, None if n else lend)

    def _fill(self, cover, ready, fit, area, tally, lend=None):
        """Every gap gets the nearest part that fits it. fit: how large they'd be. area: of a figure, or None along the outline of a white
        one. tally: how much of it is taken, and by pieces of UI. lend: who could help out from where they rest."""
        line = area is None
        may = ready | lend if lend is not None else ready
        i = np.flatnonzero(may & ~self.taken)
        if not len(i) or not cover.any():
            return
        words = (may & ~self.whole).any()
        gap = np.ascontiguousarray(cover, np.uint8)
        room = cv2.distanceTransform(np.pad(gap, 1), cv2.DIST_L2, 3)[1:-1, 1:-1] * self.cell
        large, small = (self.shape * fit[:, None]).T
        steps = np.arange(1, int(self.pitch * 7 / self.cell))
        # Pieces of UI are worth going further for. Blank panel only when there's nothing better.
        rank = np.where(self.whole & (small > .8 * self.pitch), -REACH, 0) - self.show * 1.5 * REACH + self.out * AFAR + self.plain * np.where(self.whole, REACH, 400)
        if line:
            rank = rank + self.hair * 700 + (self.calm & ~self.out) * LEND
        for _ in range(110):
            y, x = divmod(int(room.argmax()), self.gw)
            wide = room[y, x]
            if wide < self.pitch * .4 * (self.fine if line else 1) or not len(i) or not line and tally[0] > area * FULL:
                break
            way = self._way(y, x)
            a = np.radians(way)
            ends = []
            for d in (1, -1):  # how long is the gap, the way a part would lie in it?
                xs, ys = (x + d * steps * np.cos(a)).astype(int), (y + d * steps * np.sin(a)).astype(int)
                ok = (xs >= 0) & (ys >= 0) & (xs < self.gw) & (ys < self.gh)
                ok[ok] = room[ys[ok], xs[ok]] > 0
                ends.append(int(np.argmin(ok)) if not ok.all() else len(steps))
            long = (ends[0] + ends[1] + 1) * self.cell
            mid = (ends[0] - ends[1]) / 2
            spot = np.array([x + .5 + mid * np.cos(a), y + .5 + mid * np.sin(a)]) * self.cell
            over = np.log(large[i] / (long * 1.08))
            cost = (np.hypot(*(self.pos[i] - spot).T) + 90 * np.abs(np.log(small[i] / max(2 * wide, self.pitch * .6)))
                    + (700 if line else 260) * np.clip(over, 0, None) + (90 if line else 30) * np.clip(np.log(long / large[i]), 0, 1.5)
                    + rank[i] + (self.whole[i] * 2e3 if words and not line and tally[1] > SHARE * area else 0)
                    + self.whole[i] * 300 * np.clip(np.log(small[i] / (2.6 * wide)), 0, None))  # they'd stick out
            cost += self.hair[i] * ((over > .1) | (self.far[y, x] > 1.3 * self.pitch)) * 1e4
            j = int(cost.argmin())
            if cost[j] > 5e3:  # only lines are left, and this isn't the place for one
                r = max(1, int(wide / self.cell))
                room[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = 0
                continue
            k, i = int(i[j]), np.delete(i, j)
            if large[k] < long:  # shorter than the gap: leave the rest in one piece
                off = (long - large[k]) / 2 * (1 if (self.pos[k] - spot) @ (np.cos(a), np.sin(a)) > 0 else -1)
                spot = spot + np.array([np.cos(a), np.sin(a)]) * off
            self.lent[k] = self.calm[k] and not self.out[k]
            self._take(k, spot, way - self.tilt[k])
            self.goal[k] = self.aim[k] = fit[k]
            ready[k] = False
            if not line:
                tally[0] += large[k] * small[k]
                tally[1] += large[k] * small[k] * self.whole[k]
            if not line:  # a figure may be packed a little too full, that closes the last gaps
                self._stamp(room, k)
                continue
            self._stamp(gap, k, thick=.8 * self.pitch * self.fine)
            # What's left next to it is narrower now.
            m = int(wide / self.cell) + 2
            r = int(np.hypot(large[k], max(small[k], self.pitch)) / 2 / self.cell) + 2 + m
            cy, cx = int(spot[1] / self.cell), int(spot[0] / self.cell)
            y0, x0, y1, x1 = max(0, cy - r), max(0, cx - r), min(self.gh, cy + r + 1), min(self.gw, cx + r + 1)
            Y0, X0, Y1, X1 = max(0, y0 - m), max(0, x0 - m), min(self.gh, y1 + m), min(self.gw, x1 + m)
            if y1 > y0 and x1 > x0:
                new = cv2.distanceTransform(np.pad(gap[Y0:Y1, X0:X1], 1), cv2.DIST_L2, 3)[1:-1, 1:-1] * self.cell
                room[y0:y1, x0:x1] = np.minimum(room[y0:y1, x0:x1], new[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0])

    def _take(self, k, spot, way):
        self.taken[k], self.lost[k], self.press[k], self.goal[k] = True, 0, 0, self.fit[k]
        self.aim[k] = self.fit[k]
        self.spot[k] = spot
        self.lean[k] = self.angle[k] + turn(way - self.angle[k])
        if self.fade[k] < .3:  # nobody saw where it was, so it needn't come all the way
            d = (self.pos[k] - spot) * .3
            self.pos[k] = spot + d * min(1, 3 * self.pitch / max(1, np.hypot(*d)))
            self.zoom[k], self.angle[k] = self.fit[k] * .6, self.lean[k]

    def _stamp(self, m, k, spot=None, lean=None, value=0, thick=0):
        """Marks the place a part takes up. thick: at least that much, so that lines don't end up in bundles."""
        (x, y), lean = self.spot[k] if spot is None else spot, self.lean[k] if lean is None else lean
        box = cv2.boxPoints(((x / self.cell - .5, y / self.cell - .5), np.maximum(self.shape[k] * self.goal[k], (0, thick)) / self.cell, lean + self.axis[k]))
        cv2.fillConvexPoly(m, np.round(box * 16).astype(np.int32), value, shift=4)

    def _settle(self):
        """Neighbours make room for each other, inside the outline. UI that's at rest doesn't budge."""
        i = np.flatnonzero(self.taken)
        if not len(i):
            return
        # Slim parts of the figure need slimmer parts.
        d = self.deep[self._at(self.spot[i])]
        at = self._at(self.spot[i])
        self.edge = np.zeros(self.n, bool)
        lines = self.back[at] | self.back.any() & (self.far[at] <= 0)
        self.edge[i] = lines & (self.far[at] < 1.4 * ROW * self.pitch * self.fine)
        slim = np.clip(1.15 * np.maximum(d, self.pitch * .3) / (self.shape[i, 1] * self.aim[i] / 2), .6, 1)
        self.goal[i] += (self.aim[i] * np.where(lines, 1, slim) - self.goal[i]) * .15
        self.lean[i] += turn(self._way(*self._at(self.spot[i])) - self.tilt[i] - self.lean[i]) * .16
        rest = np.flatnonzero(self.aside | self.calm & ~self.taken & ~self.idle & ~self.out & self.fresh & (self.far[self._at(self.home)] < (ROWS + 5) * self.pitch))
        moving, i = len(i), np.concatenate((i, rest))
        for _ in range(int(ROUNDS)):
            who, r, arm, p, n = self._discs(i)
            force, into = np.zeros_like(p), np.zeros(len(p))
            pairs = cKDTree(p).query_pairs(float(np.percentile(r, 92)) * 2, output_type="ndarray")
            if len(pairs):
                a, b = pairs[who[pairs[:, 0]] != who[pairs[:, 1]]].T
                v = p[b] - p[a]
                gap = np.maximum(np.hypot(*v.T), 1e-3)
                over = np.maximum(r[a] + r[b] - gap, 0)
                hit = v / gap[:, None] * (over * .5)[:, None]
                np.maximum.at(into, a, over / (r[a] + r[b]))
                np.maximum.at(into, b, over / (r[a] + r[b]))
                for k in (0, 1):
                    force[:, k] += np.bincount(b, hit[:, k], len(p)) - np.bincount(a, hit[:, k], len(p))
            c = self._at(p)
            edge = self.edge[i][who]
            short = np.clip(np.where(edge, r + CLEAR * self.pitch, r * .85) - self.deep[c], 0, self.pitch * 2)  # sticking out this far
            # Whoever lines a white figure keeps close to it.
            short -= edge * np.clip(self.deep[c] - r - (CLEAR + .1) * self.pitch, 0, self.pitch * .5) * .3
            force += np.column_stack((self.gx[c], self.gy[c])) * short[:, None] * .7
            force[who >= moving] = 0
            touched = np.bincount(who, np.abs(force).sum(1) > .01, len(i))
            self._push(i, who, arm, r, np.clip(force, -self.pitch, self.pitch), n, np.maximum(1, touched))
        self.press[i] += (np.bincount(who, into, len(i)) / n - self.press[i]) * .25

    def _move(self):
        t = self.taken
        # In the white there's nothing, and in a black figure only what's part of it.
        self.hide = ~t & ~self.out & ~self.calm & ~self.aside & (~self.idle | (self.white > .3) | ~self.back[self._at(self.home)])
        gone = self.hide | self.guest & ~t
        self.fade[self.unseen & ~t & ~gone] = 1  # they come with the window
        self.unseen[:] = False
        goal = np.where((t | self.aside)[:, None], self.spot, np.where(gone[:, None], self.pos, self.home))
        d = goal - self.pos
        far = np.hypot(*d.T)
        # Nobody is seen crossing the white either: they fade, and come up again next to where they're going.
        white = (self.far < -.7 * self.pitch) & (self.stage > 0)
        astray = white[self._at(self.pos)]
        for k in (.25, .5, .75):
            astray |= (far > 1.5 * self.pitch) & white[self._at(self.pos + d * k)]
        astray &= ~gone
        self.fade = (self.fade + np.where(astray, -.5, np.where(gone, -.3, .34))).clip(0, 1)
        jump = astray & (self.fade <= 0) & (far > self.pitch)
        d[jump] *= (self.pitch / far[jump])[:, None]
        self.pos[jump] = goal[jump] - d[jump]
        self.zoom[jump] = self.fit[jump] * .6
        self.angle[jump] = np.where(t[jump], self.lean[jump], 0)
        self.pos += d * np.where(t, np.where(far > 50, .28, .62), np.where(self.aside, .45, .25))[:, None]
        rock = np.where(self.edge, 1.5, 5) * np.sin(2 * np.pi * self.t / BEAT + self.pos[:, 0] / 90)
        lie = np.where(t, self.lean + rock, np.where(gone, self.angle, np.round(self.angle / 360) * 360))
        self.angle += (lie - self.angle) * np.where(t, .4, .3)
        z = np.where(t, self.goal, np.where(gone, self.zoom * .85, 1))
        self.zoom += (z - self.zoom) * np.where(gone, 1, .3)
        self.glow = np.clip(self.glow + np.where(t & (far < 70), .25, -.2), 0, 1)
        # Whoever is nearly home is home, and so is whoever has faded away.
        lost = gone & (self.fade <= 0)
        near = ~t & ~gone
        for at, to, done in ((self.pos, np.where(lost[:, None], self.home, goal), near & (np.abs(d).max(1) < .5) | lost),
                             (self.angle, 0, near & (np.abs(lie - self.angle) < .3) | lost), (self.zoom, 1, near & (np.abs(1 - self.zoom) < .01) | lost)):
            at[done] = to[done] if at is self.pos else to
        self.lean[~t], self.goal[~t], self.spot[~t] = 0, 1, self.home[~t]

    def everyone_home(self):
        self.taken[:] = self.guest[:] = False
        self.hide, self.fade[:] = np.zeros(self.n, bool), 1
        self.pos[:], self.zoom[:], self.glow[:], self.angle[:], self.lean[:] = self.home, 1, 0, 0, 0

    def away(self):
        """Parts that aren't simply at rest in their own place."""
        moved = (np.abs(self.pos - self.home).max(1) > .01) | (np.abs(self.zoom - 1) > .001) | (self.glow > .01) | (self.angle != 0) | (self.fade < 1)
        moved &= self.fresh | (self.taken | self.guest) & (self.fade > 0)
        # An icon that stays while the wallpaper under it goes has to be drawn too, or that would cover it.
        return np.flatnonzero(moved | (self.on >= 0) & moved[self.on] & self.fresh)

    def order(self):
        """Who to draw, back to front: pieces of UI over words, and those still on their way over the ones in the figure."""
        i = self.away()
        i = i[self.fade[i] > 0]
        return i[np.argsort(self.taken[i] + .5 * self.whole[i] + 2.0 * (np.abs(self.spot[i] - self.pos[i]).max(1) > 25) * self.taken[i])]
