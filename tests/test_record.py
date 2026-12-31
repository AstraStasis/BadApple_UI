import json, sys, tempfile, time, unittest
from fractions import Fraction
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from badapple import camera, develop, frames, take, tour
from badapple.sheet import read
from badapple.stage import PATCH, Stage
from badapple.watch import Watch
from tests.test_core import covered, editor, fake_app


class Route(unittest.TestCase):
    def test_every_browser_the_desktop_halfway_and_back(self):
        film = frames.load()
        for n in range(9):
            others = [f"browser {k}" for k in range(n)]
            stops = tour.route("code", ["code"] + others)
            self.assertEqual((stops[0], stops[-1]), ("code", "code"))
            self.assertLessEqual(set(others), set(stops))
            self.assertEqual(stops.count(tour.DESKTOP), 1)
            self.assertFalse(any(a == b for a, b in zip(stops, stops[1:])))
            mid = stops.index(tour.DESKTOP)
            when = tour.moments(film, 0, film.duration, mid, len(stops) - 1 - mid)
            self.assertEqual(len(when), len(stops) - 1)
            edges = [0, *when, len(film)]
            self.assertGreater(min(np.diff(edges)), .4 * len(film) / len(stops), "hardly any time for one of them")
            self.assertTrue(when[mid - 1] < len(film) / 2 < when[mid], "the desktop isn't in the middle")

    def test_starting_on_the_desktop(self):
        self.assertEqual(tour.route(tour.DESKTOP, []), [tour.DESKTOP])
        self.assertEqual(tour.route(tour.DESKTOP, ["a", "b"]), [tour.DESKTOP, "a", tour.DESKTOP, "b", tour.DESKTOP])


class Turning(unittest.TestCase):
    """To a window that's been read ahead."""

    def setUp(self):
        self.film, self.pages = frames.load(), (editor(), fake_app())
        self.st = Stage((0, 0, 900, 600), self.pages[0])
        self.next = self.st.prepared(*read(self.pages[1], self.st.unit, self.st.goes_on, True, None))

    def tearDown(self):
        self.st.close()

    def play(self, a, b):
        for i in range(a, b):
            self.st.frame(self.film[i], i / 30, self.film[i + frames.LEAD])

    def test_the_new_ui_takes_over_without_flashing_up(self):
        self.play(880, 940)
        st, g = self.st, self.st.crowd
        st.turn_to(self.next)
        self.play(940, 941)
        new = [r for r in st.rows if r[0] == st.now[1].number and r[2] != PATCH]
        full = [r for r in new if r[-1] > .5]
        self.assertLess(len(full), .1 * len(st.scene.parts), "the new window's UI is there before the window is")
        self.assertTrue(any(r[0] != st.now[1].number for r in st.rows), "the old UI is gone at once")
        self.assertTrue(covered(g)[(g.deep > g.cell) & (g.stage > 0)].mean() > .5, "the figure fell apart")
        self.play(941, 1000)
        self.assertFalse((g.guest & (g.fade > 0)).any(), "UI of the old window is still there")

    def test_what_is_at_rest_comes_with_the_window(self):
        black = np.ones_like(self.film[0])
        self.play(880, 940)
        self.st.turn_to(self.next)
        for _ in range(3):
            self.st.frame(black, 0, black)
        self.assertEqual([r for r in self.st.rows if r[0] == self.st.now[1].number], [])

    def test_there_and_back(self):
        first = self.st.now
        self.play(880, 910)
        for page in (self.next, first, self.next, first):
            self.st.turn_to(page)
            self.play(910, 916)
            self.assertEqual(len(self.st.cast), self.st.crowd.n)
        for k in range(20):
            self.st.settle((k + 1) / 20)
        self.assertEqual(int((self.st.picture() != self.pages[0]).sum()), 0)

    def test_what_was_being_read_is_forgotten(self):
        old, live, slow = self.st.scene, [self.pages[0]], []

        def build(page):
            slow.append(1)
            time.sleep(.5)
            return read(page, self.st.unit, self.st.goes_on, True, None)
        live[0] = np.full_like(self.pages[0], 90)
        w = Watch(lambda: lambda: live[0], build, old)
        try:
            t = time.time()
            while not slow and time.time() - t < 5:
                time.sleep(.01)
            self.assertTrue(slow)
            live[0] = self.pages[1]
            w.turn_to(self.next[0], .1)
            time.sleep(1)
            self.assertIsNone(w.new, "a window that's no longer there took over")
            self.assertIs(w.scene, self.next[0])
            self.assertTrue(w.fresh[0] is self.next[0] and w.fresh[1].mean() > .95)
        finally:
            w.stop()


class InBetween(unittest.TestCase):
    row = staticmethod(lambda who, x, a=0., tone=0, seen=1.: [1, who, tone, 0, 0, 5, 5, x, 10, 5, 5, a, seen])

    def test_halfway(self):
        a = np.array([self.row(1, 0, 170), self.row(2, 50), self.row(3, 7, tone=PATCH)], float)
        b = np.array([self.row(4, 9), self.row(1, 10, -170, seen=.5)], float)
        m = develop.between(a, b, .5)
        self.assertEqual(m[:, 1].tolist(), [4, 1])  # who comes and goes does so along with its patch
        self.assertAlmostEqual(m[1, 7], 5)
        self.assertAlmostEqual(abs(m[1, 11]), 180)
        self.assertAlmostEqual(m[1, 12], .75)
        early = develop.between(a, b, .25)
        self.assertEqual(early[:, 1].tolist(), [1, 2, 3])
        self.assertAlmostEqual(early[0, 7], 2.5)
        self.assertEqual(develop.between(a, b, .75, same=False)[:, 1].tolist(), [1, 2, 3])

    def test_the_wait_for_a_window_is_skipped(self):
        class N: shift, cuts = 1., np.array([5., 9.])
        s = develop.Screen(N, np.arange(0, 20, 1 / 60), [(6.02, 6.3), None])
        at = lambda t: s.at(t) / 60
        self.assertAlmostEqual(at(4.9), 5.9, delta=.03)
        self.assertLess(at(4.999), 6.01)
        self.assertGreaterEqual(at(5), 6.28)
        all_ = [s.at(t) for t in np.arange(0, 12, 1 / 60)]
        self.assertTrue((np.diff(all_) >= 0).all(), "the film runs backwards")
        self.assertAlmostEqual(at(8), 9, delta=.03)
        s = develop.Screen(N, np.arange(0, 20, 1 / 60), [(5.95, 5.95), None])  # noticed too late
        self.assertLess(at(4.999), 5.95)
        self.assertGreaterEqual(at(5), 5.98)
        self.assertEqual((s.fading(4.9)[0], s.fading(5.1)[0], s.fading(9.1)[0]), (None, 0, None))


class Video(unittest.TestCase):
    def test_from_a_show_to_a_file(self):
        film, a, b = frames.load(), editor(), fake_app()
        with tempfile.TemporaryDirectory() as d:
            t = take.Take(Path(d) / "parts")
            st = Stage((0, 0, 900, 600), a)
            try:
                other = st.prepared(*read(b, st.unit, st.goes_on, True, None))
                for i in range(900, 960):
                    if i == 930:
                        st.turn_to(other)
                        st.under = st._texture(np.dstack((b, np.full(b.shape[:2], 255, np.uint8))))
                    st.frame(film[i], 0, film[i + 2])
                    if i not in (910, 911):  # it stumbled
                        t.frame(i / 30, i / 30 + .01, st)
                    if i in (920, 955):
                        t.__dict__.setdefault("seen", {})[i] = st.picture().copy()
            finally:
                st.close()
            box, out = camera.opened(t.folder / take.SCREEN, (900, 600))
            import av
            for k in range(200):
                white = 0 <= k / 60 - 1.5 - .04 < .1
                page = np.full_like(a, 255) if white else a if k / 60 < 1.54 else b
                f = av.VideoFrame.from_ndarray(page, "rgb24").reformat(format="yuv444p", dst_colorspace="ITU709")
                f.pts, f.time_base = k * 1500, Fraction(1, 90000)
                box.mux(out.encode(f))
            box.mux(out.encode(None))
            box.close()
            t.close(start=30, lead=.5, tail=.5, shift=.5 - 30, corner=(0, 0), screen=(0, 0), sound=True, played=2, short=True)
            told = []
            develop.develop(t.folder, Path(d) / "v.mp4", told.append, workers=2)
            self.assertEqual(told[-1], 1)
            with av.open(str(Path(d) / "v.mp4")) as v:
                self.assertEqual(len(v.streams.audio), 1)
                got = [f.to_ndarray(format="rgb24", src_colorspace="ITU709") for f in v.decode(video=0)]
            self.assertEqual(len(got), round((.5 + 59 / 30 + .5) * 60))
            for i, want in t.seen.items():
                self.assertLess(np.abs(got[round((i / 30 - 29.5) * 60)].astype(int) - want).mean(), 6, "not what was on the screen")
            around = [g.mean() for g in got[85:125]]
            self.assertLess(max(np.abs(np.diff(around))), 25, "it jumps or flashes when the window changes")
            self.assertTrue((np.diff(around) > -3).all(), "the white flash of the window can be seen")
            json.loads((t.folder / take.NOTES).read_text())
            develop.clear(t.folder)
            self.assertFalse(t.folder.exists())

    def test_the_mouse_pointer_has_a_picture(self):
        import win32con, win32gui
        pic, x, y = take.portrait(win32gui.LoadCursor(0, win32con.IDC_ARROW))
        self.assertTrue(0 < (pic[..., 3] > 0).mean() < .5)
        self.assertLess(max(x, y), 32)

    def test_one_that_is_not_wanted_is_gone(self):
        with tempfile.TemporaryDirectory() as d:
            t = take.Take(Path(d) / "parts")
            t.drop()
            self.assertFalse(t.folder.exists())


if __name__ == "__main__":
    unittest.main()
