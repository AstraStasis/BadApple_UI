import sys, tempfile, time, unittest
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from badapple import frames, parts, screen, shapes
from badapple.crowd import Crowd
from badapple.journal import Journal, recover
from badapple.sheet import Reader, read
from badapple.stage import Stage
from badapple.wallpaper import Desk, scan as scan_desktop
from badapple.watch import Watch


class Shapes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = frames.load()
        cls.sample = [cls.f[i] for i in range(0, len(cls.f), 97)]

    def test_video_is_whole_song(self):
        self.assertAlmostEqual(self.f.duration, 219, delta=1)

    def test_web_frames_match_video(self):
        size = (frames.HERE / "extension" / "frames.bin").stat().st_size
        self.assertEqual(size, len(self.f) * frames.WEB_COLS * frames.WEB_ROWS // 8)

    def test_flock_stays_in_figure_and_moves_smoothly(self):
        fl, jumps = shapes.Flock(50), []
        prev = None
        for i in range(900, 1000):
            m = frames.shrink(self.f[i], 40, 30)
            m = m if m.mean() < .5 else ~m
            p = fl.follow(m)
            self.assertEqual(p.shape, (50, 2))
            self.assertTrue(np.isfinite(p).all())
            if prev is not None:
                jumps.append(np.median(np.hypot(*(p - prev).T)))
            prev = p.copy()
        self.assertLess(np.median(jumps), 1.5)

    def test_flock_empty(self):
        self.assertIsNone(shapes.Flock(5).follow(np.zeros((9, 9), bool)))


def fake_app(w=900, h=600):
    img = np.full((h, w, 3), 250, np.uint8)
    for k in range(40):
        x, y = 20 + k % 5 * 170, 20 + k // 5 * 70
        cv2.rectangle(img, (x, y), (x + 130, y + 40), [(40, 90, 220), (225, 228, 235), (20, 160, 90)][k % 3], -1)
        cv2.putText(img, f"Item {k}", (x + 10, y + 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (20, 20, 20), 2)
    return img


def editor(w=900, h=600):
    """A dark code editor: icon strip, file tree, code."""
    img = np.full((h, w, 3), 30, np.uint8)
    img[:, :48], img[:, 48:250] = 51, 37
    font = cv2.FONT_HERSHEY_SIMPLEX
    for k in range(6):
        cv2.circle(img, (24, 30 + k * 48), 11, (200, 200, 200), 2)
    for k in range(24):
        y = 22 + k * 24
        cv2.putText(img, ">", (60 + k % 3 * 12, y), font, .4, (190, 190, 190), 1, cv2.LINE_AA)
        cv2.putText(img, f"folder_{k}", (80 + k % 3 * 12, y), font, .45, (204, 204, 204), 1, cv2.LINE_AA)
        cv2.putText(img, f"{k + 1}", (262, y), font, .4, (110, 110, 110), 1, cv2.LINE_AA)
        cv2.putText(img, f"value_{k} = call(item, {k * 7})", (300 + k % 4 * 20, y), font, .45,
                    [(86, 156, 214), (206, 145, 120), (106, 153, 85)][k % 3], 1, cv2.LINE_AA)
    return img


def covered(g):
    """Which part of the grid the parts in the figure cover."""
    m = np.zeros((g.gh, g.gw), np.uint8)
    for k in np.flatnonzero(g.taken):
        g._stamp(m, k, value=1)
    return m > 0


class OnStage(unittest.TestCase):
    """Whatever gets snipped: invisible at rest, readable in motion, everything back afterwards."""

    def check(self, shot, box, filled=.7):
        film, st = frames.load(), Stage(box, shot)
        try:
            g, off = st.crowd, lambda: int((st.picture() != st.scene.page).sum())
            self.assertEqual(off(), 0, "you can tell it's there before it starts")
            full, ms, travelled = [], [], 0
            for a in (900, 2600):
                for i in range(a, a + 45):
                    was, t = g.pos.copy(), time.perf_counter()
                    self.assertTrue(st.frame(film[i], i / 30, film[i + frames.LEAD]))
                    ms.append(time.perf_counter() - t)
                    self.assertTrue(np.isfinite(g.pos).all())
                    travelled += np.hypot(*(g.pos - was).T).sum()
                full.append(covered(g)[(g.deep > g.cell) & (g.stage > 0)].mean())
            self.assertGreater(full[0], filled, "too many gaps in the figure")  # the second scene is a black background
            self.assertGreater(travelled, 500, "nothing really moved")
            self.assertLess(np.median(ms), 1 / 30)
            for k in range(20):
                st.settle((k + 1) / 20)
            self.assertEqual(off(), 0, "something didn't go home")
        finally:
            st.close()

    def test_window(self): self.check(fake_app(), (0, 0, 900, 600), .6)
    def test_editor(self): self.check(editor(), (0, 0, 900, 600))
    def test_small_part(self): self.check(fake_app(), (100, 80, 420, 300), .6)
    def test_nothing_but_empty_space(self): self.check(np.full((500, 700, 3), 40, np.uint8), (0, 0, 700, 500), .6)
    def test_taskbar_strip(self): self.check(np.vstack((fake_app(1920, 600), fake_app(1920, 48))), (0, 600, 1920, 648), .5)
    def test_tall_strip(self): self.check(fake_app(), (0, 0, 120, 600), .5)


class BlackAndWhite(unittest.TestCase):
    """UI is where the video is black. Where it's white there's none, and nothing is painted there either."""

    def play(self, st, *masks, n=25):
        for m in masks:
            for _ in range(n):
                st.frame(m, 0, m)
        return st.picture()[..., :3].astype(int)

    def ink(self, st, picture):
        return np.abs(picture - st.scene.bare.astype(int)).max(2) > 25

    def setUp(self):
        self.black, self.white = np.ones((90, 120), bool), np.zeros((90, 120), bool)
        self.disc = np.hypot(*(np.mgrid[:90, :120] - np.array([45, 60])[:, None, None])) < 28

    def test_all_white_is_empty_and_all_black_is_the_page_itself(self):
        for shot in (fake_app(), editor(), 255 - editor()):
            st = Stage((0, 0, 900, 600), np.ascontiguousarray(shot))
            self.addCleanup(st.close)
            self.assertLess(self.ink(st, self.play(st, self.white)).mean(), .001)
            self.assertEqual((self.play(st, self.black, n=50) != st.scene.page[..., :3]).sum(), 0)

    def test_a_black_disc_is_all_there_is(self):
        st = Stage((0, 0, 900, 600), editor())
        self.addCleanup(st.close)
        ink, g = self.ink(st, self.play(st, self.disc)), st.crowd
        far = cv2.resize(g.far.astype(np.float32), (900, 600))
        self.assertLess(ink[far < -12].mean(), .003)
        self.assertGreater(covered(g)[g.deep > g.cell].mean(), .7)

    def test_a_white_disc_is_a_clean_hole_in_the_page(self):
        st = Stage((0, 0, 900, 600), editor())
        self.addCleanup(st.close)
        picture, g = self.play(st, ~self.disc, n=40), st.crowd
        far = cv2.resize(g.far.astype(np.float32), (900, 600))
        self.assertLess(self.ink(st, picture)[far < -12].mean(), .003)
        rest = g.calm & ~g.taken
        self.assertGreater(rest.sum(), 15, "away from the edge everything stays where it belongs")
        self.assertLess((np.abs(g.pos - g.home)[rest].max(1) > 0).mean(), .05)

    def drawn(self, g):
        """Which share of the outline has a part right along it."""
        at = (np.abs(g.far) < g.cell) & (cv2.erode(g.stage, np.ones((9, 9), np.uint8)) > 0)
        k = int(1.2 * g.pitch / g.cell) * 2 + 1
        band = (covered(g) & (g.far > 0) & (g.far < 1.3 * g.pitch)).astype(np.uint8)
        return (cv2.dilate(band, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0)[at].mean()

    def test_a_white_character_has_a_clear_outline(self):
        for shot in (editor(), fake_app(), window()):
            h, w = shot.shape[:2]
            st = Stage((0, 0, w, h), shot)
            self.addCleanup(st.close)
            self.play(st, ~self.disc, n=40)
            self.assertGreater(self.drawn(st.crowd), .8)

    def test_a_small_one_too_with_words_from_elsewhere(self):
        small = np.hypot(*(np.mgrid[:90, :120] - np.array([45, 70])[:, None, None])) < 5
        st = Stage((0, 0, 900, 600), editor())
        self.addCleanup(st.close)
        self.play(st, ~small, n=40)
        g = st.crowd
        self.assertGreater(self.drawn(g), .8)
        self.assertLess(g.fine, 1, "small figures need finer UI around them")
        self.assertFalse((g.lent & g.whole).any(), "a bar would leave a hole somewhere else")
        self.play(st, self.black, n=50)
        self.assertEqual(len(g.away()), 0)

    def test_nobody_keeps_swapping_while_the_picture_stands_still(self):
        for m in (self.disc, ~self.disc):
            st = Stage((0, 0, 900, 600), editor())
            self.addCleanup(st.close)
            self.play(st, m, n=50)
            g, swaps = st.crowd, 0
            for _ in range(40):
                was = g.taken.copy()
                self.play(st, m, n=1)
                swaps += (was != g.taken).sum()
            self.assertLess(swaps / 40, 1)

    def test_it_never_turns_the_picture_around(self):
        st = Stage((0, 0, 900, 600), editor())
        self.addCleanup(st.close)
        small = np.zeros((90, 120), bool)
        small[40:50, 50:70] = True
        for m in (small, ~small, small, ~small):
            self.play(st, m, n=3)
            g = st.crowd
            self.assertEqual(g.far[g.gh // 2, g.gw // 2] > 0, bool(m[45, 60]))

    def test_outside_the_snip_nothing_goes_missing(self):
        shot = editor()
        st = Stage((260, 150, 700, 480), shot)
        self.addCleanup(st.close)
        self.play(st, self.white)
        g = st.crowd
        self.assertGreater(g.out.sum(), 10)
        self.assertEqual(g.fade[g.out].min(), 1)
        self.assertEqual(g.fade[~g.out].max(), 0)

    def test_nobody_is_seen_crossing_the_white(self):
        st, film = Stage((0, 0, 900, 600), editor()), frames.load()
        self.addCleanup(st.close)
        g, seen, all_ = st.crowd, 0, 0
        for a in (900, 2030, 2600):
            for i in range(a, a + 60):
                st.frame(film[i], i / 30, film[i + frames.LEAD])
                if i > a + 10:
                    at = g._at(g.pos)
                    seen += ((g.fade > .6) & (g.far[at] < -g.pitch) & (g.stage[at] > 0)).sum()
                    all_ += g.taken.sum()
        self.assertLess(seen, .01 * all_)

    def test_a_tiny_white_speck_stirs_nothing_up(self):
        st = Stage((0, 0, 900, 600), editor())
        self.addCleanup(st.close)
        speck = self.black.copy()
        speck[40:42, 60:62] = False
        self.assertEqual((self.play(st, speck) != st.scene.page[..., :3]).sum(), 0)

    def test_lines_only_follow_the_outline(self):
        page = editor()
        page[60:560:25, 300:880] = 90
        st = Stage((0, 0, 900, 600), page)
        self.addCleanup(st.close)
        self.play(st, self.disc)
        g = st.crowd
        self.assertGreater(g.hair.sum(), 10)
        lines = g.taken & g.hair
        self.assertLess(g.far[g._at(g.spot)][lines].max(initial=0), 2.3 * g.pitch)

    def test_a_panel_keeps_its_straight_edge(self):
        page = np.full((400, 700, 3), 30, np.uint8)
        page[:, :220] = 48
        page[:, 220] = 90
        for y in range(40, 380, 40):
            cv2.putText(page, "file name", (30, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (220,) * 3, 1, cv2.LINE_AA)
        bare = parts.scan(page, goes_on=(False,) * 4).bare
        self.assertLessEqual((np.abs(bare[:, 100:218].astype(int) - 48).max(2) > 2).mean(), .001)

    def test_a_sliver_of_a_bar_goes_completely(self):
        page = np.full((400, 700, 3), 30, np.uint8)
        page[391:] = 200, 120, 40  # the view ends in the middle of the status bar
        bare = parts.scan(page).bare
        self.assertLess((np.abs(bare.astype(int) - 30).max(2) > 6).mean(), .001)


class OneOfEach(unittest.TestCase):
    """Nothing is multiplied, and what's been taken belongs to the figure until it has moved on."""

    @classmethod
    def setUpClass(cls):
        cls.film, cls.scene = frames.load(), parts.scan(editor())

    def test_no_two_parts_show_the_same_thing(self):
        seen = np.zeros(self.scene.page.shape[:2], int)
        ink = seen.copy()
        for p in self.scene.parts:
            x, y = round(p.home[0] - p.w / 2), round(p.home[1] - p.h / 2)
            seen[y:y + p.h, x:x + p.w] += not p.idle
            ink[y:y + p.h, x:x + p.w] += p.pix[..., 3] > 128
        self.assertEqual((seen.max(), ink.max()), (1, 1))

    def test_a_place_is_empty_once_its_part_has_left(self):
        left = (np.abs(self.scene.bare.astype(int) - np.median(self.scene.bare[:, 300:], (0, 1))).max(2) > 60)[:, 300:].mean()
        there = (np.abs(self.scene.page.astype(int) - np.median(self.scene.page[:, 300:], (0, 1))).max(2) > 60)[:, 300:].mean()
        self.assertGreater(there, .02)
        self.assertLess(left, there * .05)

    def test_rows_and_icons_all_take_part(self):
        self.assertFalse(any(p.plain for p in self.scene.parts), "a blank piece of panel is moving")
        self.assertGreater(sum(p.home[0] < 48 for p in self.scene.parts), 4, "the icon strip")
        self.assertGreater(sum(48 < p.home[0] < 250 for p in self.scene.parts), 15, "the file tree")

    def test_nothing_brings_its_background_along(self):
        for page in (editor(), editor()[:, :, ::-1] // 2 + 120, 255 - editor()):
            found = parts.scan(np.ascontiguousarray(page), every=False).parts
            self.assertGreater(len(found), 60)
            for p in found:
                a = p.pix[..., 3]
                self.assertLess(np.concatenate((a[0], a[-1], a[:, 0], a[:, -1])).mean(), 60, f"a box around the part at {p.home}")
                self.assertLess((a > 128).mean(), .75, f"a filled box at {p.home}")

    def test_put_back_together_it_is_the_same_page(self):
        """So the colours are the real ones and nothing gets lost."""
        page = self.scene.bare.astype(float)
        for p in self.scene.parts:
            x, y = round(p.home[0] - p.w / 2), round(p.home[1] - p.h / 2)
            a = p.pix[..., 3:] / 255
            page[y:y + p.h, x:x + p.w] = p.pix[..., :3] * a + page[y:y + p.h, x:x + p.w] * (1 - a)
        self.assertLess((np.abs(page - self.scene.page).max(2) > 12).mean(), .002)

    def test_a_button_goes_whole_but_a_pale_row_stays(self):
        page = np.full((300, 500, 3), 40, np.uint8)
        page[50:80, 60:160] = 30, 110, 220  # a blue button
        page[150:176, 40:260] = 58  # a selected row
        page[200:300, 250:] = 52  # another panel, right through a word
        for text, at in (("Save", (85, 71)), ("selected.txt", (60, 168)), ("both sides", (215, 255))):
            cv2.putText(page, text, at, cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 230, 230), 1, cv2.LINE_AA)
        scene = parts.scan(page, every=False)
        button = [p for p in scene.parts if p.home[1] < 90]
        self.assertEqual([(p.w, p.h) for p in button], [(100, 30)])
        self.assertTrue((scene.bare[52:78, 62:158] == 40).all(), "the button left something behind")
        self.assertTrue((scene.bare[152:174, 42:258] == 58).all(), "the row didn't stay, or not empty")
        self.assertTrue((scene.bare[202:298, 200:248] == 40).all() and (scene.bare[202:298, 253:400] == 52).all())
        for p in scene.parts:
            if p not in button:
                self.assertLess((p.pix[..., 3] > 128).mean(), .6)

    def test_dark_words_can_be_read_on_a_dark_page(self):
        page = np.full((600, 900, 3), 250, np.uint8)
        page[:, 450:] = 25
        for k in range(22):
            cv2.putText(page, f"black on white {k}", (20 + k % 2 * 200, 30 + k // 2 * 50), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 1, cv2.LINE_AA)
        st = Stage((0, 0, 900, 600), page)
        self.addCleanup(st.close)
        g = st.crowd
        for _ in range(25):
            st.crowd.step(cv2.resize(self.blob(90, 45).astype(np.float32), (g.gw, g.gh)))
            st._draw()
        there = [k for k in np.flatnonzero(g.taken) if g.pos[k, 0] > 520]
        self.assertGreater(len(there), 5)
        self.assertGreater(st.picture()[:, 520:].max(2).max(), 150, "black words on a black page")

    def stage(self):
        st = Stage((0, 0, 900, 600), editor())
        self.addCleanup(st.close)
        return st, st.crowd

    @staticmethod
    def blob(x, y, tilt=0):
        """A tall figure, 120 x 90 like the film."""
        m = np.zeros((90, 120), np.uint8)
        cv2.ellipse(m, (x, y), (13, 30), tilt, 0, 360, 1, -1)
        return m > 0

    def test_taken_means_it_stays(self):
        st, g = self.stage()
        for i in range(60):
            st.frame(self.blob(40, 45), i / 30)
        first = g.taken.copy()
        for i in range(90):
            st.frame(self.blob(40, 45), i / 30)
        self.assertGreater(first.sum(), 20)
        self.assertGreater((first & g.taken).sum() / first.sum(), .85, "they come and go though the figure stands still")

    def test_parts_travel_with_the_figure(self):
        st, g = self.stage()
        for i in range(60):
            st.frame(self.blob(35, 45), i / 30)
        first, start = g.taken.copy(), g.pos.copy()
        for i in range(60):
            st.frame(self.blob(35 + i // 2, 45), i / 30)  # 30 cells to the right, 6.7 pixels each
        same = first & g.taken
        self.assertGreater(same.sum() / first.sum(), .6, "left behind instead of carried along")
        self.assertAlmostEqual(np.median((g.pos - start)[same, 0]), 29 * 600 / 90, delta=45)

    def test_parts_turn_with_the_figure(self):
        st, g = self.stage()
        for tilt in (0, 90):
            for i in range(60):
                st.frame(self.blob(60, 45, tilt), i / 30)
            t = g.taken & (g.size[:, 0] > 2 * g.size[:, 1])
            lying = np.abs((g.angle[t] + 90) % 180 - 90)
            (self.assertGreater if tilt == 0 else self.assertLess)(np.median(lying), 45)

    def test_no_pile_and_nobody_drawn_twice(self):
        st, g = self.stage()
        for i in range(900, 1100):
            st.frame(self.film[i], i / 30, self.film[i + frames.LEAD])
            order = g.order()
            self.assertEqual(len(order), len(set(order.tolist())))
        area = (g.size[g.taken].prod(1) * g.goal[g.taken] ** 2).sum() / g.cell ** 2
        self.assertGreater(covered(g).sum() / area, .7, "parts lie on top of each other")

    def test_a_speck_or_a_full_picture_does_not_break_it(self):
        """With no outline to measure from, distances are endless. That once ended a show halfway."""
        g = Crowd(900, 600, self.scene, 600, 900 * 600)
        half, rng = np.zeros((g.gh, g.gw), np.float32), np.random.default_rng(1)
        half[:, :g.gw // 2] = 1
        for i in range(120):
            odd = np.full_like(half, i % 10 == 0)
            y, x = rng.integers(g.gh), rng.integers(g.gw)
            odd[y, x:x + 1 + i % 3] = 1
            for fig in (odd, half):
                g.step(fig)
                for now in (g.pos, g.spot, g.angle, g.lean, g.zoom):
                    self.assertTrue(np.isfinite(now).all())

    def test_it_never_freezes_while_the_figure_moves(self):
        st, g = self.stage()
        moving = []
        for i in range(900, 1050):
            was = g.pos.copy()
            st.frame(self.film[i], i / 30, self.film[i + frames.LEAD])
            if i > 930 and g.taken.any():
                moving.append((np.hypot(*(g.pos - was)[g.taken].T) > .5).mean())
        self.assertGreater(np.mean(moving), .8)


def window(w=900, h=600):
    """An app with a bit of everything: a tab bar with a rounded corner and a border, a side panel with a
    selected row, a field, a button and a divider."""
    page = np.full((h, w, 3), 30, np.uint8)
    say = lambda text, x, y, c=205: cv2.putText(page, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .45, (c,) * 3, 1, cv2.LINE_AA)
    page[300:336, 100:] = 48
    page[300:302, 100:] = 80
    corner = np.hypot(*np.mgrid[10:0:-1, 10:0:-1]) > 10
    page[300:310, 100:110][corner] = 30
    for k, text in enumerate(("Problems", "Output", "Debug Console", "Terminal", "Ports", "Comments")):
        say(text, 122 + k * 128, 323)
    page[60:86, 100:300] = 70, 74, 90  # a selected row
    say("selected.txt", 112, 78)
    cv2.rectangle(page, (400, 60), (580, 88), (110, 110, 110), 1)
    say("Search", 412, 79, 150)
    page[60:88, 640:740] = 30, 110, 220
    say("Save", 670, 79, 240)
    page[450, 40:860] = 75
    for k in range(9):
        say(f"a line of text, number {k}", 60 + k % 3 * 280, 390 + k // 3 * 26)
        say(f"another one below {k}", 60 + k % 3 * 280, 500 + k // 3 * 26)
    return page


class Pieces(unittest.TestCase):
    """Not just words: every piece of UI can come loose, and leaves a clean spot behind."""

    @classmethod
    def setUpClass(cls):
        cls.page = window()
        cls.scene = parts.scan(cls.page, goes_on=(False,) * 4)
        cls.whole = [p for p in cls.scene.parts if p.whole]

    def at(self, x0, y0, x1, y1):
        return [p for p in self.whole if x0 <= p.home[0] < x1 and y0 <= p.home[1] < y1]

    def test_a_tab_bar_comes_in_lengths_with_its_surface(self):
        bar = self.at(90, 295, 900, 340)
        self.assertGreater(len(bar), 3)
        self.assertGreater(sum(p.w for p in bar), 780, "some of it stays")
        for p in bar:
            self.assertGreaterEqual(p.h, 35)
            self.assertTrue((p.pix[p.h // 2, p.w // 2, 3] == 255) and (p.pix[1, p.w // 2, :3] == 80).all(), "no border on top")
            for column in (p.pix[4:-2, 1], p.pix[4:-2, -2]):
                self.assertLess(np.abs(column[column[:, 3] > 200][:, :3].astype(int) - 48).max(initial=0), 6, "cut through a word")
        first = min(bar, key=lambda p: p.home[0])
        self.assertLess(first.pix[0, 0, 3], 40, "the rounded corner came with what's behind it")

    def test_rows_fields_and_buttons_come_whole(self):
        for box, w, h in (((90, 55, 310, 90), 200, 26), ((395, 55, 590, 92), 181, 29), ((630, 55, 750, 92), 100, 28)):
            found = self.at(*box)
            self.assertAlmostEqual(sum(p.w for p in found), w, delta=5)
            self.assertAlmostEqual(found[0].h, h, delta=3)

    def test_a_shadow_goes_with_what_casts_it(self):
        page = np.full((200, 400, 3), 30, np.uint8)
        cv2.circle(page, (200, 104), 15, (10, 10, 10), -1)
        page = cv2.GaussianBlur(page, (0, 0), 2.5)
        cv2.circle(page, (200, 100), 14, (60, 90, 250), -1, cv2.LINE_AA)
        self.assertLess(np.abs(parts.scan(page).bare.astype(int) - 30).max(), 7)

    def test_a_letter_touching_the_edge_does_not_stay_behind(self):
        page = np.full((200, 500, 3), 30, np.uint8)
        page[86:110, 60:220] = 70, 74, 90
        cv2.putText(page, "gyjp array", (80, 102), cv2.FONT_HERSHEY_SIMPLEX, .45, (220,) * 3, 1, cv2.LINE_AA)
        page[103:110, 90] = 220
        scene = parts.scan(page)
        self.assertTrue(any(p.whole for p in scene.parts))
        self.assertLess((np.abs(scene.bare.astype(int) - 30).max(2) > 7).sum(), 5)

    def test_dividers_come_too(self):
        self.assertGreater(sum(p.w for p in self.at(0, 445, 900, 456)), 700)

    def test_the_hole_looks_like_nothing_was_there(self):
        self.assertLess((np.abs(self.scene.bare.astype(int) - 30).max(2) > 2).mean(), .002)

    def test_nothing_belongs_to_two_pieces(self):
        for page in (self.page, fake_app(), editor()):
            seen = np.zeros(page.shape[:2], int)
            for p in parts.scan(page).parts:
                x, y = round(p.home[0] - p.w / 2), round(p.home[1] - p.h / 2)
                seen[y:y + p.h, x:x + p.w] += p.pix[..., 3] > 128
            self.assertLessEqual(seen.max(), 1)

    def test_put_back_together_it_is_the_same_page(self):
        page = self.scene.bare.astype(float)
        for p in self.scene.parts:
            x, y = round(p.home[0] - p.w / 2), round(p.home[1] - p.h / 2)
            a = p.pix[..., 3:] / 255
            page[y:y + p.h, x:x + p.w] = p.pix[..., :3] * a + page[y:y + p.h, x:x + p.w] * (1 - a)
        self.assertLess((np.abs(page - self.page).max(2) > 14).mean(), .002)

    def test_half_a_bar_at_the_edge_of_the_view_stays(self):
        page = window()[318:]  # the view starts halfway down the tab bar
        found = [p for p in parts.scan(page, goes_on=(False, True, False, False)).parts if p.whole and p.home[1] < 18]
        self.assertFalse([p for p in found if p.home[1] - p.h / 2 < 1 and p.h > 6], "a bar cut off by our own view")

    def test_every_hole_is_a_clean_colour(self):
        x, y = np.meshgrid(np.linspace(0, 1, 900), np.linspace(0, 1, 600))
        shaded = np.dstack((40 + 150 * x, 60 + 90 * y, 220 - 150 * x)).astype(np.uint8)  # a page on a gradient
        ink = window().astype(int).max(2) > 120
        shaded[ink] = 250
        shaded[300:336, 100:] = window()[300:336, 100:]
        page, _, desk = desktop()
        for scene in (self.scene, parts.scan(fake_app()), parts.scan(editor()), parts.scan(shaded), scan_desktop(page, 92, desk)):
            self.assertGreater(len(scene.parts), 10)
            for p in scene.parts:
                for patch in (p.patch, p.below):
                    n, spot = cv2.connectedComponents((patch[..., 3] > 0).astype(np.uint8))
                    for i in range(1, n):
                        self.assertEqual(len(np.unique(patch[spot == i][:, :3], axis=0)), 1, "a smear instead of a colour")
                if p.whole:
                    self.assertLessEqual(len(np.unique(p.patch[p.patch[..., 3] > 0][:, :3], axis=0)), 1)

    def test_all_pieces_of_a_bar_leave_the_same_colour(self):
        bar = self.at(90, 295, 900, 340)
        self.assertEqual({tuple(p.patch[p.patch[..., 3] > 0][0, :3].tolist()) for p in bar}, {(30, 30, 30)})

    def test_a_status_bar_shows_the_panel_above_it(self):
        page = window()
        page[570:] = 0, 122, 204  # along the bottom of the screen, so only one side is left to go by
        for k in range(7):
            cv2.putText(page, f"item {k}", (20 + k * 125, 590), cv2.FONT_HERSHEY_SIMPLEX, .45, (255,) * 3, 1, cv2.LINE_AA)
        bar = [p for p in parts.scan(page, goes_on=(False,) * 4).parts if p.whole and p.home[1] > 570]
        self.assertGreater(len(bar), 3)
        for p in bar:
            self.assertEqual(p.patch[p.patch[..., 3] > 0][:, :3].max(), 30)

    def test_a_hole_in_a_wallpaper_is_painted_over(self):
        x, y = np.meshgrid(np.linspace(0, 1, 800), np.linspace(0, 1, 500))
        paper = np.dstack((60 + 90 * x, 90 + 80 * y, 200 - 90 * x * y)).astype(np.uint8)
        page = paper.copy()
        for k in range(12):
            page[60 + k // 4 * 130:104 + k // 4 * 130, 90 + k % 4 * 170:134 + k % 4 * 170] = 200, 60 + k * 10, 40
        scene = parts.scan(page)
        self.assertEqual(sum(p.solid for p in scene.parts), 12)
        self.assertLess(np.abs(scene.bare.astype(int) - paper).max(), 24)

    def test_words_only(self):
        self.assertFalse(any(p.whole for p in parts.scan(self.page, every=False).parts))

    def test_they_join_the_figure(self):
        film, st = frames.load(), Stage((0, 0, 900, 600), self.page)
        self.addCleanup(st.close)
        g, most, share = st.crowd, 0, []
        for i in range(900, 1000):
            st.frame(film[i], i / 30, film[i + frames.LEAD])
            most = max(most, (g.taken & g.whole).sum())
            area = g.size.prod(1) * g.goal ** 2
            share.append(area[g.taken & g.whole].sum() / max(1, area[g.taken].sum()))
        self.assertGreater(most, 4)
        self.assertLess(np.mean(share), .8, "nothing but big pieces")


class KeepsUp(unittest.TestCase):
    """The screen changes under the show."""

    def setUp(self):
        self.film = frames.load()
        self.shot = editor()
        self.st = Stage((0, 0, 900, 600), self.shot)
        self.addCleanup(self.st.close)
        self.st.hwnd, self.st.front = 1, "x"  # act as if live
        self.real = screen.in_front, screen.above
        self.addCleanup(lambda: [setattr(screen, n, f) for n, f in zip(("in_front", "above"), self.real)])
        screen.in_front, screen.above = lambda: ("x", None, None), lambda h: set()
        self.st.front = ("x", None)
        self.st.watch = Watch(self.st.eye, self.st.build, self.st.scene)

    def play(self, start, seconds, until=lambda: False):
        t0 = time.perf_counter()
        i = start
        while time.perf_counter() - t0 < seconds and not until():
            self.st.frame(self.film[i], i / 30, self.film[i + frames.LEAD])
            i += 1
            time.sleep(.02)
        return i

    def test_another_app_takes_over(self):
        i = self.play(900, .6)
        old = self.st.scene
        self.st.still = fake_app()
        i = self.play(i, 6, lambda: self.st.scene is not old)
        self.assertIsNot(self.st.scene, old, "still dancing with the old app's UI")
        np.testing.assert_array_equal(self.st.scene.page, self.st.still)
        self.play(i, 1.5)
        g = self.st.crowd
        self.assertGreater(covered(g)[g.deep > g.cell].mean(), .6, "the figure fell apart")
        self.assertGreater(g.fresh[:len(self.st.scene.parts)].mean(), .95)

    def test_the_old_ui_dances_on_until_new_ui_takes_over(self):
        i, g = self.play(900, .8), self.st.crowd
        full = lambda: covered(g)[g.deep > g.cell].mean()
        usual, low, old, most, seen = full(), 1, self.st.scene, 0, []
        screen.in_front = lambda: ("y", None, None)
        self.st.still = fake_app()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 5 and (self.st.scene is old or len(seen) < 45):
            i = self.play(i, .001)
            low, most = min(low, full()), max(most, int(g.guest[g.taken].sum()))
            if self.st.scene is not old:
                seen.append(int(g.guest[g.taken].sum()))
        self.assertGreater(low, usual * .7, "the figure fell apart in between")
        self.assertGreater(most, 15, "the old UI vanished at once")
        self.assertGreater(seen[0], 15, "the old UI vanished as soon as there was new UI")
        self.assertLess(seen[-1], most * .15, "still the old UI")
        self.assertTrue(all(self.st.cast[k][0] is p for k, p in enumerate(self.st.scene.parts)))
        self.assertEqual(len(self.st.cast), g.n)

    def test_switching_again_and_again(self):
        i, g = self.play(900, .4), self.st.crowd
        self.st.watch.stop()
        self.st.watch = None
        for k in range(12):  # faster than anyone can take over
            self.st.scene, sheet = read((fake_app, editor, window)[k % 3](), self.st.unit, (True,) * 4, True, None)
            self.st._use(sheet, g.recast(self.st.scene))
            i = self.play(i, .001) if k % 2 else self.play(i, .1)
            self.assertTrue(np.isfinite(g.pos).all() and len(self.st.cast) == g.n == len(g.pos))
        self.assertLess(g.n, 900, "guests pile up")
        for k in range(40):  # frames, so that a busy computer makes no difference
            i = self.play(i, .001)
        self.assertEqual(g.guest[g.taken].sum(), 0, "UI of a window from before stays on")
        g.fresh[:len(self.st.scene.parts)] = True
        for k in range(25):
            self.st.settle((k + 1) / 25)
        self.assertEqual(len(g.away()), 0, "guests left behind at the end")

    def test_clicking_about_does_not_make_it_flash(self):
        i, g = self.play(900, .5), self.st.crowd
        for k in range(4):
            screen.in_front = lambda k=k: (k, None, None)  # another window in front, but nothing looks different
            for _ in range(8):
                i = self.play(i, .001)
                self.assertGreater(g.fresh.mean(), .95)

    def test_what_did_not_change_carries_on(self):
        i = self.play(900, .6)
        old, g = self.st.scene, self.st.crowd
        self.st.still = self.shot.copy()
        self.st.still[:, 620:] = 90  # something opens on the right
        i = self.play(i, 6, lambda: self.st.scene is not old)
        self.assertIsNot(self.st.scene, old)
        kept = g.taken & (np.abs(g.spot - g.pos).max(1) < 12)
        self.assertGreater(kept.sum(), 15, "everything jumped home over a small change")

    def test_a_small_change_only_frees_what_changed(self):
        self.play(900, .3)
        old = self.st.scene
        p = max((p for p in old.parts if not p.plain), key=lambda p: p.w)
        self.st.still = self.shot.copy()
        x, y = int(p.home[0]), int(p.home[1])
        self.st.still[y - 6:y + 6, x - 30:x + 30] = 128
        self.play(910, .5)
        self.assertIs(self.st.scene, old)
        self.assertFalse(self.st.crowd.fresh[old.parts.index(p)], "would paint over what's new there")
        self.assertGreater(self.st.crowd.fresh.mean(), .9)

    def test_comes_back_on_top_every_time(self):
        raised = []
        real, screen.stay_on_top = screen.stay_on_top, lambda h: raised.append(time.perf_counter())
        self.addCleanup(lambda: setattr(screen, "stay_on_top", real))
        screen.above = lambda h: {7}  # the same window keeps getting in front
        self.play(900, 2)
        self.assertGreaterEqual(len(raised), 2, "gave up after the first time")
        self.assertLessEqual(len(raised), 5, "fights over it")

    def test_window_switch_uncovers_soon_even_if_nobody_looks(self):
        self.play(900, .4)
        g = self.st.crowd
        self.assertGreater(g.fresh[g.away()].sum(), 5)
        self.st.watch.stop()
        screen.in_front = lambda: ("y", None, None)
        self.play(930, .2)
        self.assertEqual(g.fresh[g.away()].sum(), 0, "patches of the old app left on the new one")


def desktop(w=900, h=600):
    """A wallpaper of hills under a sky, with a sun, and icons with names. Also returns the wallpaper alone and what's on it."""
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    paper = np.dstack((60 + y * .1, 90 + y * .15, 150 + y * .1)).astype(np.uint8)
    cv2.circle(paper, (640, 170), 60, (240, 200, 120), -1, cv2.LINE_AA)
    for k, c in enumerate(((40, 90, 70), (30, 120, 60), (90, 60, 50))):
        paper[y > 330 + k * 80 + 40 * np.sin(x / (70 + 20 * k) + k)] = c
    page, boxes = paper.copy(), []
    for k in range(8):
        a, b = 30 + k // 4 * 76, 20 + k % 4 * 90
        boxes.append((a, b, a + 32, b + 32))
        cv2.circle(page, (a + 16, b + 16), 15, (200, 40 + 20 * k, 60), -1, cv2.LINE_AA)
        page[b + 10:b + 22, a + 10:a + 22] = 240
        for off, c in ((1, 0), (0, 255)):
            cv2.putText(page, f"File {k}", (a - 6 + off, b + 48 + off), cv2.FONT_HERSHEY_SIMPLEX, .4, (c,) * 3, 1, cv2.LINE_AA)
    return page, paper, Desk(boxes, (76, 90), ())


class Wallpaper(unittest.TestCase):
    """The desktop with nothing open."""

    @classmethod
    def setUpClass(cls):
        cls.page, cls.paper, cls.desk = desktop()
        cls.scene = scan_desktop(cls.page, 92, cls.desk)
        cls.small = [p for p in cls.scene.parts if not p.whole]
        cls.whole = [p for p in cls.scene.parts if p.whole]

    def test_every_icon_and_name_comes_loose(self):
        self.assertEqual(len(self.small), 16)
        icons = [p for p in self.small if p.pix[p.h // 2, p.w // 2, :3].min() > 230 and abs(p.w - 33) < 3 and abs(p.h - 33) < 3]  # with a clear rim
        self.assertEqual(len(icons), 8)
        self.assertLess(icons[0].pix[0, 0, 3], 30, "brought its background along")
        self.assertLess((np.abs(self.scene.bare.astype(int) - self.paper).max(2) > 25).mean(), .004, "left something behind")

    def test_the_wallpaper_comes_in_pieces_along_its_shapes(self):
        self.assertGreater(len(self.whole), 15)
        mixed = [p for p in self.whole if p.pix[..., :3][p.pix[..., 3] > 250].std(0).max() > 40]
        self.assertLess(len(mixed), .3 * len(self.whole))
        sun = np.zeros(self.page.shape[:2], int)
        for p in self.whole:
            x, y = round(p.home[0] - p.w / 2), round(p.home[1] - p.h / 2)
            sun[y:y + p.h, x:x + p.w] += p.pix[..., 3] > 128
        self.assertGreater((sun[130:210, 600:680] > 0).mean(), .9)
        self.assertLess((sun > 1).mean(), .006, "the same bit twice")

    def test_with_all_of_it_gone_there_is_one_colour_and_no_scraps(self):
        page = self.page.copy()
        for p in self.small + self.whole:
            (x, y), (h, w) = p.at, p.below.shape[:2]
            page[y:y + h, x:x + w][p.below[..., 3] > 0] = p.below[p.below[..., 3] > 0][:, :3]
        colour = self.whole[0].patch[self.whole[0].patch[..., 3] > 0][0, :3]
        gone = (page == colour).all(2)
        n, _, stats, _ = cv2.connectedComponentsWithStats((~gone).astype(np.uint8))
        self.assertGreater(gone.mean(), .4)
        self.assertEqual(sum(a < 700 for a in stats[1:, 4]), 0, "scraps left between the pieces")

    def test_put_back_together_it_is_the_same_page(self):
        page = self.scene.bare.astype(float)
        for p in self.whole + self.small:
            x, y = round(p.home[0] - p.w / 2), round(p.home[1] - p.h / 2)
            a = p.pix[..., 3:] / 255
            page[y:y + p.h, x:x + p.w] = p.pix[..., :3] * a + page[y:y + p.h, x:x + p.w] * (1 - a)
        self.assertLess((np.abs(page - self.page).max(2) > 25).mean(), .004)

    def test_icons_are_optional_and_so_is_the_wallpaper(self):
        self.assertTrue(all(p.whole for p in scan_desktop(self.paper, 92, Desk()).parts))
        self.assertEqual(len(scan_desktop(self.page, 92, self.desk, every=False).parts), 16)

    def test_a_white_character_pushes_the_wallpaper_aside(self):
        disc = np.hypot(*(np.mgrid[:90, :120] - np.array([45, 60])[:, None, None])) < 24
        h, w = self.page.shape[:2]
        st = Stage((0, 0, w, h), self.page, desktop=self.desk)
        self.addCleanup(st.close)
        for _ in range(40):
            st.frame(~disc, 0, ~disc)
        g = st.crowd
        self.assertGreater(g.aside.sum(), 3)
        self.assertLess(np.hypot(*(g.pos - g.home)[g.aside].T).max(), 2.5 * g.pitch, "just as far as it has to be")
        self.assertEqual(np.abs(g.angle[g.aside]).max(), 0)
        clean = np.array(next(p for p in st.scene.parts if p.whole).patch[..., :3].reshape(-1, 3).max(0)).astype(int)
        ink = np.abs(st.picture()[..., :3].astype(int) - clean).max(2) > 25
        far = cv2.resize(g.far.astype(np.float32), (w, h))
        self.assertLess(ink[far < -g.pitch].mean(), .03)
        self.assertGreater(ink[(far > 0) & (far < 3 * g.pitch)].mean(), .6 * (np.abs(self.page.astype(int) - clean).max(2) > 25).mean())
        for _ in range(60):
            st.frame(np.ones((90, 120), bool), 0, np.ones((90, 120), bool))
        self.assertEqual(len(g.away()), 0)

    def test_a_tiny_cut_of_the_wallpaper(self):
        for w, h in ((20, 20), (300, 24), (24, 300), (60, 45)):
            for desk in (Desk(), Desk((), (76, 100), ((0, h - 12, w, h),))):
                scene = scan_desktop(np.ascontiguousarray(self.paper[:h, :w]), 92, desk)
                self.assertTrue(np.isfinite([p.show for p in scene.parts]).all())

    def test_the_taskbar_is_ordinary_ui(self):
        page = self.page.copy()
        page[552:] = editor(900, 48)
        found = scan_desktop(page, 92, self.desk._replace(bars=[(0, 552, 900, 600)])).parts
        self.assertGreater(sum(p.home[1] > 552 for p in found), 3)
        for p in found:
            self.assertFalse(p.home[1] - p.h / 2 < 548 and p.home[1] + p.h / 2 > 556, "wallpaper and taskbar in one piece")

    def test_it_plays_and_goes_home(self):
        film, st = frames.load(), Stage((0, 0, 900, 600), self.page, desktop=self.desk)
        self.addCleanup(st.close)
        g, most = st.crowd, 0
        self.assertEqual(int((st.picture() != self.page).sum()), 0)
        for i in range(900, 1000):
            st.frame(film[i], i / 30, film[i + frames.LEAD])
            most = max(most, (g.taken & g.whole).sum())
        self.assertGreater(most, 8)
        self.assertGreater(covered(g)[g.deep > g.cell].mean(), .5)
        for k in range(25):
            st.settle((k + 1) / 25)
        self.assertEqual(int((st.picture() != self.page).sum()), 0, "something didn't go home")

    def test_an_icon_stays_when_the_wallpaper_under_it_goes(self):
        st = Stage((0, 0, 900, 600), self.page, desktop=self.desk)
        self.addCleanup(st.close)
        g = st.crowd
        k = next(k for k, p in enumerate(st.scene.parts) if p.on >= 0 and p.pix[p.h // 2, p.w // 2, :3].min() > 230)
        x, y = st.scene.parts[k].home
        g.pos[g.on[k]] += 300  # its piece of wallpaper leaves
        self.assertLess(np.abs(st.picture()[int(y), int(x)].astype(int) - 240).max(), 4)
        self.assertIn(k, g.away())

    def test_a_moving_wallpaper_is_left_alone(self):
        class Eye:
            t, page = 0, self.paper

            def __call__(self):
                self.t += 1
                q = self.page.copy()
                cv2.circle(q, (100 + self.t * 9 % 700, 300), 25, (255, 255, 255), -1)
                return q
        eye, reads, menu, scene = Eye(), [], [], read(self.paper, 92, (False,) * 4, True, Desk())[0]
        w = Watch(lambda: eye, lambda page: reads.append(1) or (scene, None), scene, lambda: menu)
        w.TIRED = .5
        self.addCleanup(w.stop)
        time.sleep(1.2)
        self.assertTrue(w.fresh[1].all(), "gave up on what the wallpaper moved behind")
        self.assertFalse(reads, "started over because the wallpaper moves")
        menu.append((500, 300, 700, 500))  # a right-click menu must not be covered
        time.sleep(.2)
        x, y = np.array([p.home for p in scene.parts]).T
        self.assertFalse(w.fresh[1][(x > 500) & (x < 700) & (y > 300) & (y < 500)].any())
        self.assertGreater(w.fresh[1].mean(), .5)
        menu.clear()
        eye.page = 255 - self.paper  # now it's another wallpaper
        time.sleep(1.2)
        self.assertTrue(reads)

    def test_asking_windows_whats_on_the_desktop(self):
        boxes, step = __import__("badapple.icons").icons.spots()
        self.assertTrue(all(B > b and A > a for a, b, A, B in boxes))
        self.assertGreater(min(step), 20)
        real, screen.windows = screen.windows, lambda area: ([(0, 0, 300, 300)], [(0, 560, 900, 600)])
        self.addCleanup(lambda: setattr(screen, "windows", real))
        self.assertIsNone(screen.desk((0, 0, 900, 600)), "there's a window in front")
        self.assertEqual(screen.desk((0, 0, 1920, 1080)).bars, [(0, 560, 900, 600)])


class Helper(unittest.TestCase):
    """Reading the screen in a process of its own."""

    def test_same_result_and_survives_trouble(self):
        reader, how = Reader(), (editor(), 92, (True,) * 4, True, None)
        self.addCleanup(reader.close)
        (scene, sheet), (scene2, sheet2) = read(*how), reader(*how)
        np.testing.assert_array_equal(sheet.rgba, sheet2.rgba)
        self.assertEqual([p.home for p in scene.parts], [p.home for p in scene2.parts])
        reader.helper.kill()
        self.assertEqual(len(reader(*how)[0].parts), len(scene.parts), "no helper, no show")

    def test_it_ends_with_us(self):
        reader = Reader()
        reader(np.zeros((40, 40, 3), np.uint8), 20, (True,) * 4, True, None)
        reader.helper.stdin.close()  # as happens when we're gone
        self.assertEqual(reader.helper.wait(5), 0)
        reader.close()


class Recovery(unittest.TestCase):
    def test_crash_is_undone_once(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.json"
            j = Journal(p)
            j.add("x", hwnd=1)
            j.add("x", hwnd=2)
            j.done("x", hwnd=1)
            seen = []
            self.assertEqual(recover({"x": lambda i: seen.append(i["hwnd"])}, p), 1)
            self.assertEqual(seen, [2])
            self.assertFalse(p.exists())

    def test_failed_restore_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.json"
            Journal(p).add("x", hwnd=1)
            recover({"x": lambda i: 1 / 0}, p)
            self.assertTrue(p.exists())


if __name__ == "__main__":
    unittest.main()
