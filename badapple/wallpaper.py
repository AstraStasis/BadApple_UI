"""A desktop with nothing open: the wallpaper itself comes apart, along its own shapes and colours, and
the icons on it go their own way."""
from collections import namedtuple
import cv2
import numpy as np
from . import parts
from .chunks import surfaces
from .matte import DISC, bleed, under, usual, written
from .parts import Part, Scene, carry_on, flat

# What's on the desktop. icons: boxes around their pictures. step: how far apart they are. bars: taskbars.
Desk = namedtuple("Desk", "icons step bars", defaults=((), (76, 100), ()))

FINE = 640  # it's worked out on a picture this wide


def sky(page):
    """The wallpaper with everything on it gone: its largest calm area, carried on behind the rest."""
    label, stats = surfaces(page)
    H, W = label.shape
    calm = np.flatnonzero(stats[:, 4] > .1 * H * W)
    calm = calm[calm > 0]
    known = np.isin(label, calm) if len(calm) else np.ones((H, W), bool)
    k = 160 / max(H, W)
    size = max(8, round(W * k)), max(8, round(H * k))
    c = cv2.resize((page * known[..., None]).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    w = cv2.resize(known.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    if not len(calm):  # something everywhere, so just its colours
        return cv2.resize(cv2.GaussianBlur(c, (0, 0), 22), (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8)
    out, done = np.zeros_like(c), np.zeros_like(w)
    for s in (1, 3, 8, 20, 50):  # from the nearest calm bit; from further away where there's none near
        a, b = cv2.GaussianBlur(c, (0, 0), s), cv2.GaussianBlur(w, (0, 0), s)
        part = np.clip(b * 4, 0, 1) * (1 - done)
        out += a / np.maximum(b, 1e-4)[..., None] * part[..., None]
        done += part
    out = cv2.GaussianBlur(out / np.maximum(done, 1e-4)[..., None], (0, 0), 1.5)
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8)


def pieces(page, unit, free):
    """Yields x, y, the piece as RGBA and whether it's just sky, and first of all what's behind them.
    page: the wallpaper without the icons. free: where there is wallpaper."""
    H, W = page.shape[:2]
    behind = sky(page)
    yield behind
    k = min(1, FINE / max(H, W))
    small = cv2.resize(page, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    soft = cv2.pyrMeanShiftFiltering(small, 5, 14)
    edge = cv2.GaussianBlur(cv2.morphologyEx(soft, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(2).astype(np.float32), (0, 0), 1)
    # Shapes grow from evenly spread calm spots until they meet at the edges in the picture.
    rng, seed, n = np.random.default_rng(5), np.zeros((h, w), np.int32), 0
    step = max(8, unit * .85 * k)
    for j, y in enumerate(np.arange(step / 2, h, step * .8)):
        for x in np.arange(step / 2 * (1 + j % 2), w, step):
            r = step * .3
            y0, x0 = int(max(0, y - r + rng.uniform(-r, r) * .6)), int(max(0, x - r + rng.uniform(-r, r) * .6))
            spot = edge[y0:int(y0 + 2 * r) + 1, x0:int(x0 + 2 * r) + 1]
            if spot.size:
                a, b = np.unravel_index(spot.argmin(), spot.shape)
                n += 1
                cv2.circle(seed, (int(x0 + b), int(y0 + a)), 2, n, -1)
    if not n:
        return
    label = cv2.watershed(soft, seed)
    lost = (label < 1).astype(np.uint8)
    _, near = cv2.distanceTransformWithLabels(lost, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(near.max() + 1, np.int32)
    of[near[lost == 0]] = label[lost == 0]
    label = of[near]
    differs = np.abs(small.astype(np.int16) - cv2.resize(behind, (w, h), interpolation=cv2.INTER_AREA)).max(2)
    x, y, a, b, _ = np.array([(*cv2.boundingRect((label == i).astype(np.uint8)), 0) for i in range(1, n + 1)]).T
    for i in range(n):
        if a[i] < 3 or b[i] < 3:
            continue
        x0, y0, x1, y1 = max(0, x[i] - 4), max(0, y[i] - 4), min(w, x[i] + a[i] + 4), min(h, y[i] + b[i] + 4)
        m = label[y0:y1, x0:x1] == i + 1
        X0, Y0, X1, Y1 = round(x0 * W / w), round(y0 * H / h), round(x1 * W / w), round(y1 * H / h)
        full = cv2.resize(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.8), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_CUBIC)
        full = np.clip((full - .5) * 4 / k + .5, 0, 1) * free[Y0:Y1, X0:X1]
        on = full > .1
        if on.sum() < 150 or (full > .55).sum() < 50:
            continue
        ys, xs = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
        s = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        X, Y = X0 + int(xs[0]), Y0 + int(ys[0])
        here = page[Y0:Y1, X0:X1][s]
        yield X, Y, np.dstack((here, (full[s] * 255).astype(np.uint8))), bool(np.percentile(differs[y0:y1, x0:x1][m], 70) < 14)


def _icon(page, x0, y0, x1, y1):
    """An icon cut out of the wallpaper: the box it's in, its shape there, and the wallpaper without it."""
    H, W = page.shape[:2]
    a, b, A, B = max(0, x0 - 7), max(0, y0 - 7), min(W, x1 + 7), min(H, y1 + 7)
    here = page[b:B, a:A]
    inside = np.zeros(here.shape[:2], np.uint8)
    inside[y0 - 1 - b if y0 > b else 0:y1 + 1 - b, x0 - 1 - a if x0 > a else 0:x1 + 1 - a] = 1
    back = carry_on(here, inside)
    d = np.abs(here.astype(np.int16) - back).max(2)
    rough = np.percentile(d[inside == 0], 85) if (inside == 0).any() else 0
    if rough > 14:  # a busy picture behind it: tell them apart by their colours
        body = np.where(inside > 0, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
        cv2.setRNGSeed(1)
        cv2.grabCut(here[..., ::-1].copy(), body, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
        body = (body & 1) * inside
    else:
        body = (d > max(9, 2 * rough)).astype(np.uint8) * inside
    body = cv2.morphologyEx(cv2.copyMakeBorder(body, 9, 9, 9, 9, cv2.BORDER_CONSTANT, value=0), cv2.MORPH_CLOSE, DISC)
    edge, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    body[:] = 0
    cv2.drawContours(body, [e for e in edge if cv2.contourArea(e) > 12], -1, 1, -1)
    return (a, b, A, B), body[9:-9, 9:-9], back


def _label(page, x0, y0, x1, y1):
    """The name under an icon: white letters with their shadow. None if they can't be told from the wallpaper."""
    a, b = max(0, x0 - 16), max(0, y0 - 16)
    back = cv2.medianBlur(page[b:y1 + 16, a:x1 + 16], 25)[y0 - b:y1 - b, x0 - a:x1 - a].astype(np.float32)
    here = page[y0:y1, x0:x1].astype(np.float32)
    d = here - back
    white = (here.min(2) > 185) & (np.ptp(here, 2) < 45) & (d.min(2) > 14)
    if white.sum() < 12:
        return None
    far = np.abs(d).max(2)
    far[cv2.dilate(white.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0] = 0
    a, colour = written(back, d, far, 9)
    cover = cv2.dilate((far > 5).astype(np.uint8), np.ones((3, 3), np.uint8)) * 255
    return bleed(np.dstack((colour.clip(0, 255), a * 255)).astype(np.uint8)), back.astype(np.uint8), cover


def scan(page, unit, desk, every=True):
    """parts.scan for a desktop. every: take the wallpaper too, not just what's on it."""
    H, W = page.shape[:2]
    bare, found, free = page.copy(), [], np.ones((H, W), bool)
    for x0, y0, x1, y1 in desk.bars:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        free[y0:y1, x0:x1] = False
        if y1 - y0 > 9 and x1 - x0 > 9:
            bar = parts.scan(np.ascontiguousarray(page[y0:y1, x0:x1]), unit, every=every)
            bare[y0:y1, x0:x1] = bar.bare
            for p in bar.parts:
                p.home, p.at = (p.home[0] + x0, p.home[1] + y0), (p.at[0] + x0, p.at[1] + y0)
            found += bar.parts
    icons, first = np.zeros((H, W), bool), len(found)
    whole = bare.copy()  # the wallpaper as if there had never been icons, to find its shapes
    for x0, y0, x1, y1 in desk.icons:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 9 or y1 - y0 < 9 or not free[y0:y1, x0:x1].all():
            continue
        (a, b, A, B), body, back = _icon(page, x0, y0, x1, y1)
        rim = parts._tight(np.dstack((page[b:B, a:A], body * 255)))
        if rim:
            l, t, r, u = rim
            soft = np.maximum(cv2.GaussianBlur(body.astype(np.float32), (3, 3), 0) * 2 - 1, 0) * 255
            cover = cv2.dilate(body, np.ones((3, 3), np.uint8))
            fill = usual(back[cover > 0])
            found.append(Part(np.dstack((page[b:B, a:A], soft.astype(np.uint8)))[t:u, l:r], (a + (l + r) / 2, b + (t + u) / 2),
                              cover, (a, b), fill, solid=True))
            bare[b:B, a:A][cover > 0], whole[b:B, a:A][cover > 0] = fill, back[cover > 0]
        x0, x1, y0, y1 = (x0 + x1 - desk.step[0]) // 2 + 1, (x0 + x1 + desk.step[0]) // 2 - 1, y1 + 1, y0 + desk.step[1] - 2
        x0, x1, y1 = max(0, x0), min(W, x1), min(H, y1)
        name = _label(bare, x0, y0, x1, y1) if y1 - y0 > 9 else None
        rim = name and parts._tight(name[0])
        if rim:
            ink, back, cover = name
            fill = under(back, cover)
            l, t, r, u = rim
            found.append(Part(ink[t:u, l:r], (x0 + (l + r) / 2, y0 + (t + u) / 2), cover, (x0, y0), fill, solid=True))
            for to, what in ((bare, fill), (whole, back)):
                np.copyto(to[y0:y1, x0:x1], what, where=cover[..., None] > 0)
    for p in found[first:]:
        (x, y), (h, w) = p.at, p.patch.shape[:2]
        icons[y:y + h, x:x + w] |= p.patch[..., 3] > 0
    if every:
        _paper(found, first, bare, whole, unit, icons, free)
    return Scene(page, found, bare)


def _scraps(of, free):
    """Bits too small to be a piece, left over where pieces meet. They disappear along with the one next
    to them: x0, y0, x1, y1 and shape, for each piece."""
    H, W = of.shape
    left = ((cv2.dilate((of >= 0).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0) & free).astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(left, connectivity=4)
    thick = np.unique(label[cv2.erode(left, np.ones((7, 7), np.uint8)) > 0])
    out = {}
    for i in set(range(1, n)) - {k for k in thick.tolist() if stats[k, 4] > 700}:
        x, y, w, h, _ = stats[i].tolist()
        a, b, A, B = max(0, x - 3), max(0, y - 3), min(W, x + w + 3), min(H, y + h + 3)
        near = of[b:B, a:A]
        near = near[near >= 0]
        if len(near):
            m = cv2.dilate((label[b:B, a:A] == i).astype(np.uint8), np.ones((3, 3), np.uint8))
            out.setdefault(int(np.bincount(near).argmax()), []).append((a, b, A, B, m))
    return out


def _paper(found, first, bare, whole, unit, icons, free):
    """Adds the wallpaper, in pieces. What's on it can leave without them, and the other way round.
    Behind all of it is one clean colour."""
    H, W = bare.shape[:2]
    pics = pieces(whole, unit, free)
    fill, of = usual(next(pics)[::3, ::3], shaded=True), np.full((H, W), -1, np.int32)
    pics, start = list(pics), len(found)
    # A piece of empty sky is no use in a figure if there's something better.
    idle = sum((p[2][..., 3] > 128).sum() for p in pics if not p[3]) > .06 * H * W
    light = np.array([.3, .59, .11])
    tone = np.array([(p[2][..., :3][p[2][..., 3] > 128] @ light).mean() for p in pics])
    middle = float(fill @ light)
    area = np.array([(p[2][..., 3] > 128).sum() for p in pics])
    bright = (area * (tone - middle).clip(0, 60)).sum() > (area * (middle - tone).clip(0, 60)).sum()
    for k, (x, y, pix, _) in enumerate(pics):
        h, w = pix.shape[:2]
        of[y:y + h, x:x + w][pix[..., 3] > 40] = start + k
    scraps = _scraps(of, free)
    for (x, y, pix, calm), t in zip(pics, tone):
        h, w = pix.shape[:2]
        more = scraps.get(len(found), ())
        x0, y0, x1, y1 = (f(v) for f, v in zip((min, min, max, max), zip((x - 1, y - 1, x + w + 1, y + h + 1), *(m[:4] for m in more))))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        cover = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cover[y - y0:y - y0 + h, x - x0:x - x0 + w] = pix[..., 3] > 40
        cover = cv2.dilate(cover, np.ones((3, 3), np.uint8))
        for a, b, A, B, m in more:
            cover[b - y0:B - y0, a - x0:A - x0] |= m
        cover[icons[y0:y1, x0:x1] | ~free[y0:y1, x0:x1]] = 0  # the icon on it may still be there
        pix[..., :3] = bare[y:y + h, x:x + w]
        p = Part(pix, (x + w / 2, y + h / 2), cover, (x0, y0), fill, plain=calm, solid=True, whole=True)
        p.idle = calm and idle
        p.show = float(np.clip((t - middle) / (50 if bright else -50), -1, 1))
        # Its real length and direction, and so much slimmer as its box has empty corners.
        on = (pix[..., 3] > 128).astype(np.uint8)
        _, (a, b), turn = cv2.minAreaRect(cv2.findNonZero(on))
        a, b = a + 1, b + 1
        full = min(1, on.sum() / (a * b)) ** .5
        p.shape = max(a, b) * full, min(a, b) * full, turn + 90 * (b > a)
        found.append(p)
    for p in found[first:start]:
        (x, y), (h, w) = p.at, p.patch.shape[:2]
        under = of[y:y + h, x:x + w][p.patch[..., 3] > 0]
        under = under[under >= 0]
        if len(under):
            p.on = int(np.bincount(under).argmax())
            p.below = flat(fill, p.patch[..., 3])
