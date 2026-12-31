"""Lifts a word or an icon off its background: only the ink, with clear edges and nothing around it."""
import cv2
import numpy as np
from scipy.ndimage import uniform_filter

DISC = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def usual(c, much=None, shaded=False):
    """The one colour that stands for all of these. much: how often each colour is on the page, to tell
    the big panel from the small one where there are two. shaded: it's a picture, so a sky that goes from
    one blue to another counts for more than a smaller bit in exactly one colour."""
    c = c.reshape(-1, 3)
    code, n = np.unique(c.astype(np.uint32) @ np.uint32([65536, 256, 1]), return_counts=True)
    plain = code[n >= .22 * len(c)]
    if len(plain) and not shaded:
        best = max(plain.tolist(), key=lambda k: (much.get(k, 0) if much else 0, n[code == k][0]))
        return np.array([best >> 16, best >> 8 & 255, best & 255], np.uint8)
    # Nothing plain here, so the middle of the shades there are most of.
    rough = np.bincount((c >> 4).astype(np.int64) @ [256, 16, 1], minlength=4096).reshape(16, 16, 16)
    middle = np.array(np.unravel_index(uniform_filter(rough.astype(float), 3, mode="constant").argmax(), rough.shape)) * 16 + 8
    for reach in (24, 12):
        near = c[np.abs(c - middle).max(1) <= reach]
        middle = np.median(near, 0) if len(near) else middle
    return middle.astype(np.uint8)


def under(back, cover):
    """The colour of the holes writing leaves: one for all of it, or on a gradient or a photo one for each
    letter, as a single one would be off at both ends and leave a ghost of the word."""
    on = cover > 0
    c = back[on].astype(np.uint8)
    one = usual(c)
    if np.percentile(np.abs(c.astype(int) - one).max(1), 90) <= 2:
        return one
    n, label = cv2.connectedComponents(on.astype(np.uint8))
    each = np.zeros((n, 3), np.uint8)
    for i in range(1, n):
        each[i] = np.median(back[label == i], 0)
    return each[label]


def backdrop(page, fields=(), things=()):
    """What every pixel is on: the colour of the nearest stretch of plain panel, and how far that is.
    fields: x, y, shape and colour of small panels, like a selected row. things: x, y and shape of
    what may look like a panel but isn't one, like a big button."""
    k = np.ones((3, 3), np.uint8)
    flat = ((cv2.dilate(page, k).astype(np.int16) - cv2.erode(page, k)).max(2) <= 5).astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    # Letters and icons have plain bits too, but small ones.
    panel = (stats[:, 2:4].max(1) >= 64) & (stats[:, 2:4].min(1) >= 8) & (stats[:, 4] >= 900)
    panel[0] = False
    on, colour = panel[label], page.copy()
    for x, y, full, c in fields:
        h, w = full.shape
        on[y:y + h, x:x + w][full > 0] = True
        colour[y:y + h, x:x + w][full > 0] = c
    for x, y, full in things:
        h, w = full.shape
        on[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2] = False
    if not on.any():
        return colour, np.full(on.shape, 1e3, np.float32)
    far, near = cv2.distanceTransformWithLabels((~on).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros((near.max() + 1, 3), np.uint8)
    of[near[on]] = colour[on]
    return of[near], far


def ground(page, x0, y0, x1, y1):
    """The background behind a spot, judged by the pixels around it: a flat colour or a gentle
    gradient. Also how far those pixels are off, which is a lot on a photo."""
    H, W = page.shape[:2]
    a, b, A, B = max(0, x0 - 1), max(0, y0 - 1), min(W, x1 + 1) - 1, min(H, y1 + 1) - 1
    c = np.concatenate((page[b, x0:x1], page[B, x0:x1], page[y0:y1, a], page[y0:y1, A])).astype(np.float32)
    flat = np.median(c, 0)
    off = np.abs(c - flat).max(1)
    if (off <= 3).mean() > .6:
        return np.broadcast_to(flat, (y1 - y0, x1 - x0, 3)), 0.0
    xs, ys = np.arange(x0, x1), np.arange(y0, y1)
    x = np.concatenate((xs, xs, np.full(len(ys), a), np.full(len(ys), A))) - x0
    y = np.concatenate((np.full(len(xs), b), np.full(len(xs), B), ys, ys)) - y0
    m, ok = np.column_stack((x, y, np.ones(len(x)))).astype(np.float32), off <= max(12, np.median(off))
    for _ in range(3):  # leave out whatever else happens to touch the rim
        k = np.linalg.lstsq(m[ok], c[ok], rcond=None)[0]
        off = np.abs(c - m @ k).max(1)
        ok = off <= max(3, np.percentile(off, 65))
    gx, gy = np.meshgrid(np.arange(x1 - x0), np.arange(y1 - y0))
    return np.clip(np.dstack((gx, gy, np.ones_like(gx))) @ k, 0, 255).astype(np.float32), float(np.percentile(off, 65))


def bleed(rgba):
    """Gives the clear pixels the colour of the ink next to them, or edges pick up a dark rim."""
    f, a = rgba[..., :3].astype(np.float32), rgba[..., 3:].astype(np.float32) / 255
    if not a.any():
        return rgba
    near = cv2.blur(np.dstack((f * a, a)), (5, 5))
    mean = (f * a).sum((0, 1)) / a.sum()
    c = np.where(near[..., 3:] > .004, near[..., :3] / np.maximum(near[..., 3:], .004), mean)
    return np.dstack((np.where(a > 0, f, c), rgba[..., 3:])).clip(0, 255).astype(np.uint8)


def _crossing(ink):
    """Bits of line that run on past our view: guides, borders of tabs. They aren't part of the word."""
    h, w = ink.shape
    _, label, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    x, y, a, b = stats[:, :4].T
    side, end = (x == 0) | (x + a == w), (y == 0) | (y + b == h)
    thin = (a <= 4) & ((b >= h - 1) | side & (b > .5 * h)) | (b <= 4) & ((a >= w - 1) | end & (a > .3 * w))
    thin[0] = False
    return thin[label]


def written(back, d, far, least):
    """How opaque writing is, and its colour. It's as strong as the strongest bit nearby; anything weaker
    is a soft edge we see through."""
    a = np.clip(far / np.maximum(.85 * cv2.dilate(far, DISC), 1), 0, 1) * np.clip((far - least * .5) / (least * .5), 0, 1)
    return a, back + d / np.maximum(a, .05)[..., None]


def lift(page, behind, x0, y0, x1, y1, line):
    """Returns the ink as RGBA, the background without it, where that shows, and whether it's a thing with
    colours of its own rather than writing. behind: from backdrop(). line: dividers crossing here, which
    stay. None if there's nothing to see; the ink is None on a photo."""
    here, noise = page[y0:y1, x0:x1].astype(np.float32), 0
    back = behind[0][y0:y1, x0:x1].astype(np.float32)
    if np.percentile(behind[1][y0:y1, x0:x1], 40) > 12:  # no plain panel around: a photo, or a wallpaper
        back, noise = ground(page, x0, y0, x1, y1)
        if noise > 14:
            return None, back, None, True
    else:
        rim = np.concatenate((back[0], back[-1], back[:, 0], back[:, -1]))
        usual = np.median(rim, 0)
        if (np.abs(rim - usual).max(1) <= 3).mean() > .8 and np.abs(back - usual).max() < 24:
            back[:] = usual  # one colour all around, so what's darker in the middle is a shadow, and goes along
    d = here - back
    far = np.abs(d).max(2)
    far[(line > 0) | _crossing(far > 7)] = 0
    least = max(7, noise * 2.2)
    ink = far > least
    if ink.sum() < 6 or far.max() < 26:
        return None
    if np.concatenate((ink[0], ink[-1], ink[:, 0], ink[:, -1])).mean() > (.14 if len(ink) < 26 or back.std((0, 1)).max() < 1 else .07):
        return None, back, None, True  # it goes on all around, so it's a bit of something bigger
    big, body = ink.mean() > .5 and min(ink.shape) > 13, None
    if big:
        body = cv2.morphologyEx(cv2.copyMakeBorder(ink.astype(np.uint8), 9, 9, 9, 9, cv2.BORDER_CONSTANT, value=0), cv2.MORPH_CLOSE, DISC)
        xs, ys = np.flatnonzero(ink.any(0)), np.flatnonzero(ink.any(1))
        tint = np.median(here[ink], 0)
        same = (np.abs(here[ink] - tint).max(1) < 5).mean()
        if np.median(far[ink]) < 40 and same > .4 and np.ptp(xs) > 1.35 * np.ptp(ys):  # a pale chip: it stays, and only what's on it goes
            inner = cv2.erode(body, np.ones((5, 5), np.uint8))[9:-9, 9:-9] > 0
            back = np.where(body[9:-9, 9:-9, None] > 0, np.where(inner[..., None], tint, here), back)
            d = here - back
            far = np.abs(d).max(2) * inner
            ink, big = far > least, False
            if ink.sum() < 6 or far.max() < 26:
                return None
    # Something with a body of its own, like a picture or a badge. Small text can have a faint glow, which isn't one.
    solid = big and (far > max(least, .35 * np.percentile(far, 95))).mean() > .5
    if solid:
        body = body[9:-9, 9:-9]
        a, colour = np.maximum(cv2.GaussianBlur(body.astype(np.float32), (3, 3), 0) * 2 - 1, 0), here
    else:
        a, colour = written(back, d, far, least)
    cover = cv2.dilate((far > least * .5).astype(np.uint8), np.ones((3, 3), np.uint8)) * 255
    cover[far == 0] = 0
    # Several hues make it an icon. White letters with a black shadow can be read on anything, too.
    c, lit = colour[a > .5], d.mean(2)[ink]
    icon = min(ink.shape) > 13 and len(c) > 60 and np.ptp(here, 2)[a > .5].mean() > 60 and c.std(0).max() > 45
    own = solid or icon or min((lit > 25).mean(), (lit < -25).mean()) > .2
    return bleed(np.dstack((colour.clip(0, 255), a * 255)).astype(np.uint8)), back, cover, bool(own)


def _tone(c, light):
    """The same hue at another lightness."""
    hls = cv2.cvtColor(c.astype(np.float32) / 255, cv2.COLOR_RGB2HLS)
    hls[..., 1] = light(hls[..., 1])
    return cv2.cvtColor(hls, cv2.COLOR_HLS2RGB) * 255


def tones(rgba, solid, brighter, darker):
    """Two versions of the ink: to stand out on a dark page and on a light one."""
    if solid:
        return rgba, rgba
    c, a = rgba[..., :3], rgba[..., 3].astype(np.float32) / 255
    grey = float((c @ np.array([.3, .59, .11]) * a).sum() / max(a.sum(), 1e-3))
    bold = np.dstack((a ** .75 * 255,))
    up = _tone(c, lambda l: (1 - l if grey < 105 else l) * (1 - brighter) + brighter)
    down = _tone(c, lambda l: (1 - l if grey > 150 else l) * darker)
    return tuple(np.dstack((t.clip(0, 255), bold)).astype(np.uint8) for t in (up, down))
