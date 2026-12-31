"""Takes a screen apart into the UI it's made of. Every part exists once, in its real pixels.

Words and icons come without the background they were on. Tab bars, rows, fields, buttons and edges of
panels are UI themselves, so they come whole, with what's on them (see chunks.py). Cuts only go between
things, and never across a divider.
"""
import cv2
import numpy as np
from . import chunks
from .matte import backdrop, lift, under, usual

SOFT = 24  # a shadow is at most this much darker than what it falls on
SHAPE = 40  # a button is lifted whole if its colour stands out this much; from a paler one or a row, only the writing


def flat(fill, cover):
    """A clean patch."""
    out = np.zeros((*cover.shape, 4), np.uint8)
    out[..., :3], out[..., 3] = fill, (cover > 0) * 255
    return out


class Part:
    __slots__ = ("pix", "w", "h", "home", "patch", "at", "plain", "solid", "whole", "dark", "on", "below", "shape", "show", "idle")

    def __init__(self, pix, home, cover, at, fill, plain=False, solid=False, whole=False):
        """cover, at: what to paint over once it's gone, and where. fill: the colour for that, or a
        picture of it with one for every letter. Always clean colours, never a blur."""
        self.pix, self.home, self.at = pix, home, at
        self.patch = flat(fill, cover)
        self.plain, self.solid = plain, solid  # a piece of empty panel; something with a colour of its own
        self.on, self.below = -1, self.patch  # which piece of wallpaper it's on, and what shows if that's gone too
        self.whole = whole  # a piece of UI with its own surface
        self.dark = float(np.dot(np.median(fill[cover > 0], 0) if np.ndim(fill) > 1 else fill, (.3, .59, .11))) < 118  # what it was on
        self.h, self.w = pix.shape[:2]
        self.shape = max(self.w, self.h), min(self.w, self.h), 90 * (self.h > self.w)  # length, thickness, and which way it's long
        self.idle = False  # it only ever disappears, and never becomes part of a figure
        self.show = 0  # how well it stands out, -1 to 1; the best ones go first


class Scene:
    def __init__(self, page, parts, bare):
        self.page, self.parts, self.bare = page, parts, bare  # bare: the page with every part gone
        self.desk = None  # what's on the desktop, if that's what this is


def _boxes(mask, least):
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    return label, [(i, *stats[i].tolist()) for i in range(1, n) if stats[i][4] >= least]


def _corner(h, w, r):
    m = np.zeros((h * 4, w * 4), np.uint8)
    r = int(min(r, h / 2, w / 2) * 4)
    H, W = m.shape
    cv2.rectangle(m, (r, 0), (W - 1 - r, H - 1), 255, -1)
    cv2.rectangle(m, (0, r), (W - 1, H - 1 - r), 255, -1)
    for c in ((r, r), (W - 1 - r, r), (r, H - 1 - r), (W - 1 - r, H - 1 - r)):
        cv2.circle(m, c, r, 255, -1)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)


def _controls(page, widest):
    """Flat-coloured shapes on another colour: buttons, inputs, chips, selected rows."""
    h, w = page.shape[:2]
    code = (page[..., 0].astype(np.uint32) << 16) | (page[..., 1].astype(np.uint32) << 8) | page[..., 2]
    colours, count = np.unique(code[::3, ::3], return_counts=True)
    order = np.argsort(-count)[:26]
    for c in colours[order][count[order] > min(h * w * .0008, 420) / 9]:
        want = np.array([c >> 16, c >> 8 & 255, c & 255], np.int16)
        m = cv2.inRange(page, *(np.clip(want + k, 0, 255).astype(np.uint8) for k in (-2, 2)))
        label, found = _boxes(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8)), 300)
        for i, x, y, bw, bh, n in found:
            if 26 <= bw <= widest and 14 <= bh <= 64 and n > .6 * bw * bh and x > 1 and y > 1 and x + bw < w - 2 and y + bh < h - 2:
                edge, _ = cv2.findContours((label[y:y + bh, x:x + bw] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                full = np.zeros((bh, bw), np.uint8)
                cv2.drawContours(full, edge, -1, 255, -1)
                paper = np.median(_ring(page, x, y, x + bw, y + bh, 2), 0)
                if (full > 0).mean() > .7 and np.abs(paper - want).max() >= 4:
                    around = np.median(_ring(page, x, y, x + bw, y + bh, 7), 0)  # past any border
                    stands_out = bw <= 5 * bh and min(np.abs(p - want).max() for p in (paper, around)) >= SHAPE
                    yield x, y, bw, bh, full, want.astype(np.uint8), stands_out


def _ring(page, x0, y0, x1, y1, d=1):
    H, W = page.shape[:2]
    a, b, A, B = max(0, x0 - d), max(0, y0 - d), min(W, x1 + d) - 1, min(H, y1 + d) - 1
    return np.concatenate((page[b, x0:x1], page[B, x0:x1], page[y0:y1, a], page[y0:y1, A]))


def _runs(on):
    return np.flatnonzero(np.diff(np.pad(on, 1).astype(np.int8))).reshape(-1, 2).tolist()


def _even(a, b, length):
    n = max(1, round((b - a) / length))
    return [(a + (b - a) * k // n, a + (b - a) * (k + 1) // n) for k in range(n)]


def _lines(ink):
    """Rows of a patch of UI: from middle to middle of the gaps between lines. A photo has no lines
    and gets cut evenly; a big heading is one line."""
    rows = ink.sum(1)
    runs = _runs(rows > .14 * np.median(rows[rows > 0]))
    lines = []
    for a, b in runs:  # an underline or a row of dots belongs to its text
        if lines and (b - a < 6 or lines[-1][1] - lines[-1][0] < 6) and a - lines[-1][1] <= 5:
            lines[-1][1] = b
        else:
            lines.append([a, b])
    ends = [0] + [(p[1] + q[0]) // 2 for p, q in zip(lines, lines[1:])] + [len(rows)]
    for (a, b), A, B in zip(lines, ends, ends[1:]):
        A, B = max(A, a - 5), min(B, b + 6)
        yield from _even(A, B, 44) if B - A > 90 else [(A, B)]


def _words(ink, unit):
    """Stretches of a line, parted at the widest gaps: between words, not letters."""
    h = len(ink)
    length = max(unit, h * unit / 20)
    longest = length * 2.3
    on = ink[:max(1, int(h * .74))].any(0)  # an underline would join them all
    runs = _runs(on if on.any() else ink.any(0))
    while runs:
        first = runs[0][0]
        n = max(1, sum(b - first <= length for _, b in runs))
        if n < len(runs):
            gap = [(runs[k + 1][0] - runs[k][1], k) for k in range(n) if runs[k][1] - first >= length * .4 or k == n - 1]
            n = max(gap)[1] + 1
        a, b = first, runs[n - 1][1]
        yield from _even(a, b, length) if b - a > longest else [(a, b)]
        runs = runs[n:]


def _edges(page):
    """By brightness, and for a green icon on an equally bright blue, by colour."""
    dx, dy = (cv2.Sobel(page, cv2.CV_16S, *d) for d in ((1, 0), (0, 1)))
    size = np.abs(dx) + np.abs(dy)
    best = size.max(2)
    x, y = dx[..., 2].copy(), dy[..., 2].copy()
    for c in (0, 1):
        on = size[..., c] == best
        np.copyto(x, dx[..., c], where=on)
        np.copyto(y, dy[..., c], where=on)
    return cv2.Canny(cv2.cvtColor(page, cv2.COLOR_RGB2GRAY), 24, 70) | cv2.Canny(x, y, 90, 200)


def _dividers(across, down):
    """Lines that are there to separate things. A short one underlines a word and goes with it."""
    out = np.zeros_like(across)
    for m, side, least in ((across, 2, 260), (down, 3, 90)):
        n, label, stats, _ = cv2.connectedComponentsWithStats(m)
        long = stats[:, side] > least
        long[0] = False
        out |= long[label].astype(np.uint8)
    return out


def _drawn(page):
    """What's drawn on the page: long straight edges across, the same down, and the rest."""
    edges = _edges(page)
    across, down = (cv2.dilate(cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones(k, np.uint8)), np.ones((3, 3), np.uint8)) for k in ((1, 45), (45, 1)))
    ink = cv2.dilate(edges, np.ones((1, 3), np.uint8))
    ink[(across > 0) | (down > 0)] = 0
    return across, down, ink


def _pieces(page, drawn, taken, rims, unit):
    """Everything that isn't plain background, a line of text or an icon at a time."""
    across, down, ink = drawn
    ink = ink.copy()
    ink[(cv2.dilate(taken.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) | rims] = 0
    ink = (ink > 0).astype(np.uint8)
    wide = cv2.dilate(ink, np.ones((3, 15), np.uint8))
    wide[(down > 0) | taken | rims] = 0
    H, W = page.shape[:2]
    for _, x, y, w, h, _ in _boxes(wide, 30)[1]:
        spot = ink[y:y + h, x:x + w]
        if not spot.any():
            continue
        for b, B in _lines(spot):
            for a, A in _words(spot[b:B], unit):
                r = x + a - 2, y + b - 1, x + A + 2, y + B + 1
                if r[0] > 0 and r[1] > 0 and r[2] < W and r[3] < H:  # else it goes on outside our view
                    yield r


def _empty(page, busy, w, h):
    """Empty panel comes in pieces too, wherever there's a plain stretch of it."""
    H, W = page.shape[:2]
    shade = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    lines = cv2.integral(((cv2.morphologyEx(shade, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 3) | busy).astype(np.uint8))
    for k, y in enumerate(range(4, H - h - 4, h + 6)):
        for x in range(4 + k % 2 * (w // 2), W - w - 4, w + 8):
            if lines[y + h, x + w] - lines[y, x + w] - lines[y + h, x] + lines[y, x] == 0:
                yield x, y, x + w, y + h


def _with_shadow(page, busy, x0, y0, x1, y1, most=10):
    """Makes the box larger if what's in it has a soft shadow beyond it. Also returns the colour all around, if it's one."""
    H, W = page.shape[:2]
    if x0 < most + 2 or y0 < most + 2 or x1 > W - most - 2 or y1 > H - most - 2:
        return (x0, y0, x1, y1), None
    rim = _ring(page, x0, y0, x1, y1, most + 1).astype(int)
    tone = np.median(rim, 0)
    if (np.abs(rim - tone).max(1) <= 3).mean() < .85:
        return (x0, y0, x1, y1), None

    def soft(rows, cols):
        d = np.abs(page[rows, cols].astype(int) - tone).max(-1)
        return d.max() < SOFT and (d > 1).mean() > .2 and not busy[rows, cols].any()
    for _ in range(most):
        grown = (x0 - soft(np.s_[y0:y1], x0 - 1), y0 - soft(y0 - 1, np.s_[x0:x1]),
                 x1 + soft(np.s_[y0:y1], x1), y1 + soft(y1, np.s_[x0:x1]))
        if grown == (x0, y0, x1, y1):
            break
        x0, y0, x1, y1 = map(int, grown)
    return (x0, y0, x1, y1), tone


def _hole(page, taken, x, y, full):
    """What to cover when a solid thing leaves: a little more than itself, or a ghost of its border stays
    behind, and its shadow. Returns the box, the mask, and the colour all around if it's one."""
    H, W = page.shape[:2]
    h, w = full.shape
    (a, b, A, B), tone = _with_shadow(page, taken, max(0, x - 2), max(0, y - 2), min(W, x + w + 2), min(H, y + h + 2))
    cover = np.zeros((B - b, A - a), np.uint8)
    cover[y - b:y - b + h, x - a:x - a + w] = full > 0
    k = 3 if tone is None else 5
    more = cv2.dilate(cover, np.ones((k, k), np.uint8)) > 0
    if tone is not None:
        d = np.abs(page[b:B, a:A] - tone).max(2)
        more |= (d > 1) & (d < SOFT)
    cover[more & ~taken[b:B, a:A]] = 1  # but nothing of the piece next to it
    return (a, b, A, B), cover, tone


def _tight(ink):
    """The part of a picture that has something on it."""
    on = ink[..., 3] > 24
    xs, ys = np.flatnonzero(on.any(0)), np.flatnonzero(on.any(1))
    return (max(0, xs[0] - 1), max(0, ys[0] - 1), min(on.shape[1], xs[-1] + 2), min(on.shape[0], ys[-1] + 2)) if len(xs) else None


def carry_on(here, hole):
    """Lets what's around a hole run on into it."""
    k = min(1, 40 / max(hole.shape))  # it's soft anyway, and this is slow
    size = max(2, round(hole.shape[1] * k)), max(2, round(hole.shape[0] * k))
    small = cv2.inpaint(cv2.resize(here, size, interpolation=cv2.INTER_AREA),
                        (cv2.resize(hole, size, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8), 4, cv2.INPAINT_TELEA)
    return cv2.resize(small, hole.shape[::-1], interpolation=cv2.INTER_LINEAR)


def _leftovers(parts, page, bare, unit):
    """Whatever nobody took, like a lone comma, a photo that fills the page or the end of a bar. It can at
    least disappear, so that nothing is left but clean panels."""
    H, W = page.shape[:2]
    label, stats = chunks.surfaces(bare)
    least = min(chunks.THICK, .3 * min(H, W))
    panel = (stats[:, 2:4].min(1) > least) & (stats[:, 4] > least ** 2)
    panel[0] = False
    on = panel[label]
    if on.any():
        _, near = cv2.distanceTransformWithLabels((~on).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        of = np.zeros((near.max() + 1, 3), np.uint8)
        of[near[on]] = bare[on]
        behind = of[near]
    else:
        behind = np.full_like(bare, usual(bare[::3, ::3], shaded=True))
    odd = (cv2.absdiff(bare, behind).max(2) > 6).astype(np.uint8)
    odd = cv2.morphologyEx(odd, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    used = np.zeros((H, W), bool)  # nothing of what others have, as they may still be there when this goes
    for p in parts:
        (x, y), (h, w) = p.at, p.patch.shape[:2]
        used[y:y + h, x:x + w] |= p.patch[..., 3] > 0
    odd[used] = 0
    label, found = _boxes(odd, 2)
    for i, x, y, w, h, _ in found:
        for a, A in _even(x, x + w, unit) if w > 1.5 * unit else [(x, x + w)]:
            for b, B in _even(y, y + h, unit) if h > 1.5 * unit else [(y, y + h)]:
                x0, y0, x1, y1 = max(0, a - 1), max(0, b - 1), min(W, A + 1), min(H, B + 1)
                m = ((label[y0:y1, x0:x1] == i) & ~used[y0:y1, x0:x1]).astype(np.uint8)
                if m.any():
                    cover = cv2.dilate(m, np.ones((3, 3), np.uint8)) * ~used[y0:y1, x0:x1]
                    fill = usual(behind[y0:y1, x0:x1][cover > 0])
                    p = Part(np.dstack((bare[y0:y1, x0:x1], cover * 255)), ((x0 + x1) / 2, (y0 + y1) / 2), cover, (x0, y0), fill, solid=True)
                    p.idle = True
                    parts.append(p)
                    bare[y0:y1, x0:x1][cover > 0] = fill
                    used[y0:y1, x0:x1] |= cover > 0


def scan(page, unit=92, goes_on=(True,) * 4, every=True):
    """unit: about how long a part should be. A small snip needs small parts, down to single letters.
    goes_on: whether the screen goes on to the left, above, to the right and below. every: take the
    pieces of UI that words and icons are on too, not just what's on them."""
    H, W = page.shape[:2]
    taken, bare, parts = np.zeros((H, W), bool), page.copy(), []
    drawn = _drawn(page)
    dividers = _dividers(*drawn[:2])
    if every:
        found, taken = chunks.find(page, unit, goes_on, (drawn[0] * dividers, drawn[1] * dividers, drawn[2]))
        for c in found:
            h, w = c.shape.shape
            (x0, y0, x1, y1), cover, _ = _hole(page, taken, c.x, c.y, c.shape)
            bare[y0:y1, x0:x1][cover > 0] = c.fill
            parts.append(Part(c.pix, (c.x + w / 2, c.y + h / 2), cover, (x0, y0), c.fill, plain=c.blank, solid=True, whole=True))
    rims, fields, whole = np.zeros((H, W), bool), [], []
    for x, y, w, h, full, want, stands_out in sorted(_controls(page, unit * 2.95), key=lambda s: -s[2] * s[3]):
        if taken[y:y + h, x:x + w].any():
            continue
        if stands_out:
            whole.append((x, y, full))
            taken[y:y + h, x:x + w] |= full > 0
            continue
        fields.append((x, y, full, want))
        wide = cv2.dilate(cv2.copyMakeBorder(full, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0), np.ones((5, 5), np.uint8))
        wide[3:-3, 3:-3][cv2.erode(full, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0] = 0
        a, b = max(0, x - 3), max(0, y - 3)
        to = rims[b:y + h + 3, a:x + w + 3]
        to |= wide[b - y + 3:, a - x + 3:][:to.shape[0], :to.shape[1]] > 0
    behind, much = backdrop(page, fields, whole), chunks.counted(page)
    for x, y, full in whole:
        h, w = full.shape
        (a, b, A, B), cover, _ = _hole(page, taken, x, y, full)
        fill = chunks.around(page, taken, x, y, full, much)
        bare[b:B, a:A][cover > 0] = fill
        parts.append(Part(np.dstack((page[y:y + h, x:x + w], full)), (x + w / 2, y + h / 2), cover, (a, b), fill, solid=True))
    busy = taken.copy()
    lines, photos = dividers | rims, []
    for x0, y0, x1, y1 in sorted(_pieces(page, drawn, taken, rims, unit), key=lambda r: (r[0] - r[2]) * (r[3] - r[1])):
        # Neighbours may share a few pixels of margin; the first one gets them.
        for _ in range(4):
            x0 += busy[y0 + 2:y1 - 2, x0].any()
            x1 -= busy[y0 + 2:y1 - 2, x1 - 1].any()
        for _ in range(4):
            y0 += busy[y0, x0:x1].any()
            y1 -= busy[y1 - 1, x0:x1].any()
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        h, w = y1 - y0, x1 - x0
        if h < 5 or w < 5 or busy[y0:y1, x0:x1].any():
            continue
        if min(h, w) > 20:
            y0, y1 = y0 - (not busy[y0 - 1, x0:x1].any()), y1 + (not busy[min(H - 1, y1), x0:x1].any())  # its last faint pixels
            (x0, y0, x1, y1), _ = _with_shadow(page, busy, x0, y0, x1, min(H, y1))
            h, w = y1 - y0, x1 - x0
        found = lift(page, behind, x0, y0, x1, y1, lines[y0:y1, x0:x1])
        if not found:
            continue
        ink, back, cover, own = found
        if ink is None:
            photos.append((x0, y0, x1, y1))
            continue
        a, b, A, B = _tight(ink) or (0, 0, 0, 0)
        if A - a < 3 or B - b < 3:
            continue
        busy[y0:y1, x0:x1] = True
        fill = under(back, cover)
        np.copyto(bare[y0:y1, x0:x1], fill, where=cover[..., None] > 0)
        parts.append(Part(ink[b:B, a:A], (x0 + (a + A) / 2, y0 + (b + B) / 2), cover, (x0, y0), fill, solid=own))
    if sum(p.w * p.h for p in parts) < .02 * H * W:  # next to nothing here, so the photo or the empty panel has to do it
        fill = usual(page[::3, ::3])
        for x0, y0, x1, y1 in photos:
            if not busy[y0:y1, x0:x1].any():
                h, w = y1 - y0, x1 - x0
                busy[y0:y1, x0:x1] = True
                bare[y0:y1, x0:x1] = fill
                parts.append(Part(np.dstack((page[y0:y1, x0:x1], _corner(h, w, min(h, w) * .3))), ((x0 + x1) / 2, (y0 + y1) / 2),
                                  np.ones((h, w)), (x0, y0), fill, solid=True))
        for x0, y0, x1, y1 in _empty(page, busy, max(14, int(unit * .82)), max(9, int(unit * .24))):
            here = page[y0:y1, x0:x1]
            parts.append(Part(np.dstack((here, _corner(y1 - y0, x1 - x0, 4))), ((x0 + x1) / 2, (y0 + y1) / 2),
                              np.zeros(here.shape[:2]), (x0, y0), here.mean((0, 1)), plain=True))
    if every:
        _leftovers(parts, page, bare, unit)
    return Scene(page, parts, bare)
