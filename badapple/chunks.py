"""The bigger pieces of UI: lengths of tab bar, toolbar and title bar, rows, fields, buttons, edges of
panels, divider lines, bits of pictures. Each comes exactly as it is, with its own surface, its border
and whatever is on it. Cuts go between things, never through a word.
"""
import cv2
import numpy as np
from .matte import usual

THICK = 72  # a bar or row is at most this thick; anything bigger is a panel, and stays
PLAIN = 5  # colours this close look the same


class Chunk:
    __slots__ = ("x", "y", "pix", "shape", "blank", "of", "fill")

    def __init__(self, x, y, pix, shape, blank=False, of=None, fill=None):
        self.x, self.y, self.pix, self.shape, self.blank = x, y, pix, shape, blank
        self.of, self.fill = of, fill  # what it was cut from, and the colour of the hole it leaves


def surfaces(page):
    """Every connected stretch of plain colour: a map of numbers, and x, y, w, h, area of each."""
    k = np.ones((3, 3), np.uint8)
    flat = ((cv2.dilate(page, k).astype(np.int16) - cv2.erode(page, k)).max(2) <= PLAIN).astype(np.uint8)
    _, label, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    return label, stats


def _filled(m):
    """With what's on it, even where a letter touches its edge."""
    r = min(9, (min(m.shape) // 2) | 1)
    whole = cv2.morphologyEx(cv2.copyMakeBorder(m.astype(np.uint8), r, r, r, r, cv2.BORDER_CONSTANT, value=0), cv2.MORPH_CLOSE, np.ones((r, r), np.uint8))
    edge, _ = cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(whole, edge, -1, 1, -1)
    return whole[r:-r, r:-r]


def _cuts(clear, unit, seed, empty=None):
    """Where to cut something long: in the wide gaps, at uneven lengths. The same thing is always cut the
    same way. clear: where there's nothing on it. empty: where there's at most a field with nothing in it."""
    n, rng, at = len(clear), np.random.default_rng(seed), [0]
    room = cv2.distanceTransform(np.pad(clear.astype(np.uint8), 1)[None], cv2.DIST_L1, 3)[0, 1:-1]
    empty = clear if empty is None else empty
    while n - at[-1] > 2.4 * unit:
        want = unit * rng.uniform(1.0, 2.1)
        a, b = int(at[-1] + .4 * want), int(min(n - .4 * unit, at[-1] + max(1.6 * want, 2.9 * unit)))
        spots = np.arange(a, max(a + 1, b))
        good = np.minimum(room[spots], 14) * 4 - np.abs(spots - at[-1] - want) * .3
        good[room[spots] == 0] -= 1e3
        good[~empty[spots]] -= 1e3
        at.append(int(spots[good.argmax()]))
    return list(zip(at, at[1:] + [n]))


class Finder:
    def __init__(self, page, unit, goes_on):
        """goes_on: whether the screen continues to the left of, above, to the right of and below our view."""
        self.page, self.unit, self.goes_on = page, unit, goes_on
        self.H, self.W = page.shape[:2]
        self.label, self.stats = surfaces(page)
        self.taken = np.zeros((self.H, self.W), bool)
        s = self.stats
        # What pieces are taken off of: panels. Not the bars and boxes themselves.
        self.found = []

    def _colour(self, i):
        """The colour of a surface, or None for a bit of wallpaper: that shades from one colour into another."""
        x, y, w, h, _ = self.stats[i]
        some = self.page[y:y + h, x:x + w][self.label[y:y + h, x:x + w] == i][::7]
        low, middle, high = np.percentile(some, (8, 50, 92), 0)
        return middle if (high - low).max() < 16 else None

    def _outside(self, box, d=5):
        """The colours just past each side."""
        x0, y0, x1, y1 = box
        p, out = self.page, []
        if y0 - d >= 0: out.append(np.median(p[y0 - d, x0:x1], 0))
        if y1 + d <= self.H: out.append(np.median(p[y1 + d - 1, x0:x1], 0))
        if x0 - d >= 0: out.append(np.median(p[y0:y1, x0 - d], 0))
        if x1 + d <= self.W: out.append(np.median(p[y0:y1, x1 + d - 1], 0))
        return out

    def _grown(self, i):
        """The surface with its border, up to where the next surface starts."""
        x, y, w, h, _ = self.stats[i]
        box = [x, y, x + w, y + h]
        rows = lambda side, at: (np.s_[at, box[0]:box[2]] if side % 2 else np.s_[box[1]:box[3], at])
        for side in range(4):
            step, end = (1, (0, 0, self.W, self.H)[side]) if side > 1 else (-1, 0)
            first = box[side]
            for _ in range(5):
                at = box[side] if side > 1 else box[side] - 1  # the next line of pixels outwards
                if box[side] == end:
                    break
                l = self.label[rows(side, at)]
                if ((l > 0) & (l != i)).mean() > .5:
                    # The last line often is the neighbour's already.
                    back = at - step
                    if box[side] != first and np.abs(np.median(self.page[rows(side, at)].astype(int), 0) - np.median(self.page[rows(side, back)].astype(int), 0)).max() <= PLAIN:
                        box[side] -= step
                    break
                box[side] += step
            else:
                box[side] = first + step  # no neighbour in sight, so only the edge itself
        return box

    def _shape(self, box, i):
        """Which pixels in the box belong to the piece: not a corner where the panel behind shows."""
        x0, y0, x1, y1 = box
        l = self.label[y0:y1, x0:x1]
        s = self.stats
        beyond = (s[:, 0] < x0 - 2) | (s[:, 1] < y0 - 2) | (s[:, 0] + s[:, 2] > x1 + 2) | (s[:, 1] + s[:, 3] > y1 + 2)
        beyond[[0, i]] = False
        out = beyond[l]
        if out.any():  # and not the last soft pixels of that panel either
            here = self.page[y0:y1, x0:x1].astype(int)
            rim = (cv2.dilate(out.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~out
            out = out | rim & (np.abs(here - np.median(here[out], 0)).max(2) <= 7)
        return ~out

    def _take(self, box, shape, blank=False, of=None, fill=None):
        x0, y0, x1, y1 = box
        shared = self.taken[y0:y1, x0:x1] & shape
        if shared.any():  # a border between two of them can only go with one
            if shared.sum() > .25 * shape.sum():
                return
            shape = shape & ~shared
        if shape.sum() < 60:
            return
        if not shape.all():  # a ragged outline means it isn't a surface, but a calm bit of a photo
            thick = min(shape.shape) > 12
            whole = cv2.morphologyEx(np.pad(shape, 3, mode="edge").astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))[3:-3, 3:-3]
            if thick and (shape & (whole == 0)).sum() > .012 * shape.sum():
                return
        ys, xs = np.flatnonzero(shape.any(1)), np.flatnonzero(shape.any(0))
        shape = shape[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        x0, y0 = int(x0 + xs[0]), int(y0 + ys[0])
        y1, x1 = y0 + shape.shape[0], x0 + shape.shape[1]
        self.taken[y0:y1, x0:x1] |= shape
        # Smooth the outline where it isn't simply the side of the box.
        a = shape.astype(np.uint8) * 255
        if not shape.all():
            a = np.minimum(a, cv2.blur(cv2.copyMakeBorder(a, 1, 1, 1, 1, cv2.BORDER_REPLICATE), (3, 3))[1:-1, 1:-1])
        self.found.append(Chunk(x0, y0, np.dstack((self.page[y0:y1, x0:x1], a)), shape, blank, of or len(self.found), fill))

    def _clear(self, box, i, down):
        """Along a bar: where is there nothing on it?"""
        x0, y0, x1, y1 = box
        l = self.label[y0:y1, x0:x1] if not down else self.label[y0:y1, x0:x1].T
        m = max(1, min(6, len(l) // 5))
        inner = l[m:-m]
        return (inner == i).mean(0) > .97, (inner > 0).mean(0) > .8

    def bars(self):
        """Long and thin: tab bars, toolbars, rows, side strips, scroll bars. They come off in lengths."""
        s, longest = self.stats, 2.4 * self.unit
        thin, long = s[:, 2:4].min(1), s[:, 2:4].max(1)
        for i in np.flatnonzero((thin >= 8) & (thin <= THICK) & (long > longest) & (s[:, 4] > .3 * thin * long)).tolist():
            if i == 0:
                continue
            x, y, w, h, _ = s[i]
            down = h > w
            left, top, right, bottom = self.goes_on
            if (left and x <= 1 or right and x + w >= self.W - 1) if down else (top and y <= 1 or bottom and y + h >= self.H - 1):
                continue  # we only see the edge of something
            box = self._grown(i)
            c = self._colour(i)
            if c is None:
                continue
            x0, y0, x1, y1 = box
            sides = [v for v in ((x0 - 5, x1 + 4) if down else (y0 - 5, y1 + 4))]
            lim = self.W if down else self.H
            around = [np.median(self.page[y0:y1, v] if down else self.page[v, x0:x1], 0) for v in sides if 0 <= v < lim]
            if around and max(np.abs(c - a).max() for a in around) < PLAIN - 1:
                # The same colour as the panel it's on. With that panel on all sides it's a field, else a row between two lines.
                far = [self.label[v] for v in ((y0 - 5, (x0 + x1) // 2), (min(self.H - 1, y1 + 4), (x0 + x1) // 2), ((y0 + y1) // 2, x0 - 5), ((y0 + y1) // 2, min(self.W - 1, x1 + 4)))]
                if min(x0, y0) < 5 or far[0] == 0 or far[0] != far[1] or far[0] not in far[2:]:
                    continue
            shape = self._shape(box, i)
            along = shape.mean(1 if down else 0) > .5
            clear, empty = self._clear(box, i, down)
            for a, b in np.flatnonzero(np.diff(np.pad(along, 1).astype(np.int8))).reshape(-1, 2).tolist():
                for p, q in _cuts(clear[a:b], self.unit * (.8 if down else 1), (int(x), int(y), int(w), int(h), a), empty[a:b]):
                    p, q = a + p, a + q
                    if q - p < 10:
                        continue
                    at_end = (p == 0 and (top if down else left)) or (q == len(along) and (bottom if down else right))
                    if at_end and not clear[p if p == 0 else q - 1]:
                        continue  # what's on it goes on outside our view
                    part = (x0, y0 + p, x1, y0 + q) if down else (x0 + p, y0, x0 + q, y1)
                    self._take(part, shape[p:q] if down else shape[:, p:q], blank=bool(clear[p:q].mean() > .96), of=("bar", i))

    def boxes(self):
        """Small and whole: buttons, fields, tabs, chips, short rows, icons with a tile."""
        s, longest = self.stats, 2.4 * self.unit
        ok = (s[:, 2] >= 22) & (s[:, 3] >= 13) & (s[:, 3] <= THICK) & (s[:, 2] <= longest) & (s[:, 4] >= .3 * s[:, 2] * s[:, 3])
        ok[0] = False
        for i in sorted(np.flatnonzero(ok).tolist(), key=lambda i: -s[i, 2] * s[i, 3]):
            x, y, w, h, _ = s[i]
            left, top, right, bottom = self.goes_on
            if left and x <= 1 or top and y <= 1 or right and x + w >= self.W - 1 or bottom and y + h >= self.H - 1 or self.taken[y:y + h, x:x + w].any():
                continue
            body = _filled(self.label[y:y + h, x:x + w] == i)
            box = self._grown(i)
            c = self._colour(i)
            if c is None:
                continue
            around = self._outside(box)
            differs = sorted(np.abs(c - a).max() for a in around)[min(1, len(around) - 1)] if around else 0  # one side may be more of the same
            if body.mean() < (.72 if differs > 12 else .86):
                continue
            blank = (self.label[y + 2:y + h - 2, x + 2:x + w - 2] == i).mean() > .985
            if blank and differs < PLAIN:
                continue  # a gap between things, not a thing
            # It has the outline of its surface, plus the border: rounded corners stay rounded.
            x0, y0, x1, y1 = box
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            m[y - y0:y - y0 + h, x - x0:x - x0 + w] = body[max(0, y0 - y):, max(0, x0 - x):][:y1 - y, :x1 - x]
            g = max(1, min(3, max(x - x0, y - y0, x1 - x - w, y1 - y - h)))
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
            self._take(box, self._shape(box, i) & (m > 0), blank)

    def edges(self, across, down, ink):
        """Where two panels meet, a slice of the smaller one comes off with its border. A line on one panel comes alone."""
        busy = self.taken | (ink > 0)
        for m, vertical in ((across, False), (down, True)):
            page, label, full = (a.transpose(1, 0, *range(2, a.ndim)) if vertical else a for a in (self.page, self.label, busy))
            m = m.T if vertical else m
            H, W = m.shape
            for x, y, w, h, _ in cv2.connectedComponentsWithStats(m.copy())[2][1:].tolist():
                if h > 14 or y < 4 or y + h > H - 4 or w < 60:
                    continue
                for a, b in _cuts(np.ones(w, bool), self.unit, (x, y, w, h, vertical)):
                    a, b = x + a + 1, x + b - 1
                    up, low = (np.bincount(label[v, a:b]).argmax() for v in (y - 2, y + h + 1))
                    cu, cl = (np.median(page[v, a:b].astype(int), 0) for v in (y - 2, y + h + 1))
                    if np.abs(cu - cl).max() < PLAIN - 1:  # the line and nothing else
                        y0, y1 = y - 1, y + h + 1
                        far = np.abs(page[y0:y1, a:b].astype(int) - (cu + cl) / 2).max(2)
                        shape, back = far > PLAIN, cu
                    else:
                        above = self.stats[up, 4] < self.stats[low, 4]  # the smaller panel is the one on top
                        want = max(9, int(self.unit * .16))
                        y0, y1 = (y - want, y + h - 1) if above else (y + 1, y + h + want)
                        y0, y1 = max(0, y0), min(H, y1)
                        # Filled like the panel it's from, which keeps its straight edge that way. Unless that was all of it.
                        slim = self.stats[up if above else low, 2 if vertical else 3] < 2 * want
                        shape, back = np.ones((y1 - y0, b - a), bool), cu if above != slim else cl
                    if full[y0:y1, a:b][shape].any():
                        continue
                    box = (y0, a, y1, b) if vertical else (a, y0, b, y1)
                    self._take(box, shape.T if vertical else shape, fill=back.astype(np.uint8))

    def pictures(self):
        """Photos and thumbnails come off in tiles. One that fills the view is a wallpaper, and stays."""
        s = self.stats
        flat = (s[:, 4] > 900) & (s[:, 2:4].min(1) >= 8)
        flat[0] = False
        rich = cv2.morphologyEx((~flat[self.label] & ~self.taken).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        rich = cv2.morphologyEx(rich, cv2.MORPH_OPEN, np.ones((41, 41), np.uint8))
        for x, y, w, h, n in cv2.connectedComponentsWithStats(rich)[2][1:].tolist():
            if min(w, h) < 60 or n < .85 * w * h or w * h > .4 * self.W * self.H:
                continue
            here = self.page[y:y + h, x:x + w]
            some = here[::3, ::3].reshape(-1, 3).astype(int)
            if (np.abs(some - np.median(some, 0)).max(1) < 14).mean() > .3:
                continue  # mostly one colour: dense text, not a picture
            rng, b = np.random.default_rng((x, y, w, h)), 0
            while b < h:
                B = min(h, b + int(self.unit * rng.uniform(.4, .75)))
                B = h if h - B < self.unit * .3 else B
                a = 0
                while a < w:
                    A = min(w, a + int(self.unit * rng.uniform(.7, 1.6)))
                    A = w if w - A < self.unit * .4 else A
                    self._take((x + a, y + b, x + A, y + B), np.ones((B - b, A - a), bool), of=("picture", x, y))
                    a = A
                b = B

    def holes(self):
        """Every hole gets one clean colour: that of the panel around it, and the same one for all pieces
        of a bar or a picture. Where there are two panels, it's the bigger one."""
        much, group = counted(self.page), {}
        for c in self.found:
            if c.fill is None:
                group.setdefault(c.of, []).append(c)
        for cs in group.values():
            x0, y0 = min(c.x for c in cs), min(c.y for c in cs)
            x1, y1 = max(c.x + c.shape.shape[1] for c in cs), max(c.y + c.shape.shape[0] for c in cs)
            hole = np.zeros((y1 - y0, x1 - x0), np.uint8)
            for c in cs:
                hole[c.y - y0:c.y - y0 + c.shape.shape[0], c.x - x0:c.x - x0 + c.shape.shape[1]] |= c.shape
            fill = around(self.page, self.taken, x0, y0, hole, much)
            for c in cs:
                c.fill = fill


def counted(page):
    """How often every colour is on the page, roughly."""
    code, n = np.unique(page[::3, ::3].reshape(-1, 3).astype(np.uint32) @ np.uint32([65536, 256, 1]), return_counts=True)
    return dict(zip(code.tolist(), n.tolist()))


def around(page, taken, x, y, hole, much):
    """The colour next to a hole, leaving out what's gone too. hole: its shape, with this corner."""
    H, W = page.shape[:2]
    h, w = hole.shape
    for m in (6, 14, 40, 120):  # the closest that's still there
        X0, Y0, X1, Y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
        full = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
        full[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = hole > 0
        rim = cv2.dilate(full, np.ones((2 * m - 1, 2 * m - 1), np.uint8)) > cv2.dilate(full, np.ones((5, 5), np.uint8))
        free = rim & ~taken[Y0:Y1, X0:X1]
        if free.sum() > max(20, .15 * rim.sum()):
            return usual(page[Y0:Y1, X0:X1][free], much)
    return usual(page[::4, ::4])


def find(page, unit, goes_on, lines):
    """All the pieces of a page, and where they are. lines: from parts, the long
    straight edges across and down, and everything else that's drawn."""
    f = Finder(page, unit, goes_on)
    f.bars()
    f.boxes()
    f.pictures()
    f.edges(*lines)
    f.holes()
    return f.found, f.taken
