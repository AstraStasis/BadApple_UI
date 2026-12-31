// Runs inside the page. The page's own elements are moved with CSS and put back afterwards.
(async () => {
  if (window.__badApple) return window.__badApple.stop();
  const COLS = 48, ROWS = 36, FPS = 30, BYTES = COLS * ROWS / 8, MAX = 260;
  const show = (window.__badApple = { stop() { this.stopped = true; }, stopped: false });
  const get = (f) => fetch(chrome.runtime.getURL(f)).then((r) => r.arrayBuffer());

  let film, song;
  const audio = new AudioContext();
  try {
    [film, song] = await Promise.all([
      get("frames.bin").then((b) => new Uint8Array(b)),
      get("bad_apple.mp3").then((b) => audio.decodeAudioData(b)).catch(() => null),
    ]);
  } catch (e) { delete window.__badApple; audio.close(); throw e; }
  const total = film.length / BYTES;

  // ---- choosing the cast -------------------------------------------------------------
  const rgba = (c) => (c.match(/[\d.]+/g) || [0, 0, 0, 0]).map(Number);
  const solid = (c) => { const v = rgba(c); return v.length < 4 || v[3] > 0.5; };
  const backdropOf = (el) => {
    for (; el; el = el.parentElement) {
      const c = getComputedStyle(el).backgroundColor;
      if (solid(c)) return c;
    }
    return "rgb(255,255,255)";
  };
  const lum = (c) => { const [r, g, b] = rgba(c); return 0.3 * r + 0.59 * g + 0.11 * b; };
  const light = lum(backdropOf(document.body)) > 127; // light pages play the white parts
  const vw = innerWidth, vh = innerHeight;

  const WANT = "button,a,img,input,select,textarea,video,canvas,svg,h1,h2,h3,h4,h5,h6,p,li,span,label,td,th,dt,dd,code,summary,time,b,i,em,strong";
  const usable = [...document.body.querySelectorAll(WANT)].filter((el) => {
    if (el.ownerSVGElement) return false;
    const r = el.getBoundingClientRect();
    if (r.width < 12 || r.height < 8 || r.width * r.height > vw * vh * 0.3) return false;
    if (r.bottom < -vh || r.top > vh * 4 || r.right < 0 || r.left > vw) return false;
    return el.checkVisibility({ opacityProperty: true, visibilityProperty: true });
  });
  const pool = new Set(usable), whole = "button,a,input,select,textarea,video,svg";
  const busy = new Set(); // elements that contain a smaller candidate
  for (const el of usable)
    for (let p = el.parentElement; p; p = p.parentElement) {
      if (pool.has(p) && p.matches(whole)) { pool.delete(el); break; }
      busy.add(p);
    }
  const middle = (el) => { const r = el.getBoundingClientRect(); return Math.abs(r.top + r.height / 2 - vh / 2); };
  let cast = [...pool].filter((el) => el.matches(whole) || !busy.has(el))
    .map((el) => [middle(el), el]).sort((a, b) => a[0] - b[0]).slice(0, MAX).map((x) => x[1]);
  if (!cast.length) { delete window.__badApple; audio.close(); return; }

  // ---- everything below is undone by restore() ---------------------------------------
  const undo = [];
  const keep = (el, attr) => { const v = el.getAttribute(attr); undo.push(() => {
    if (v !== null) return el.setAttribute(attr, v);
    el.getAttribute(attr); // browsers write styles back lazily; without this an empty style="" stays behind
    el.removeAttribute(attr);
  }); };
  const mark = (el, name) => { el.setAttribute(name, ""); undo.push(() => el.removeAttribute(name)); };
  const scrolls = [], up = new Set();
  for (const el of cast) for (let p = el.parentElement; p; p = p.parentElement) up.add(p);
  for (const p of up) if (p.scrollTop || p.scrollLeft) scrolls.push([p, p.scrollLeft, p.scrollTop]);
  const title = document.title;

  let crowd = null;
  if (cast.length < 140) { // small page: its elements get understudies
    crowd = document.createElement("div");
    crowd.style.cssText = "position:fixed;left:0;top:0;width:0;height:0";
    const stars = cast.slice();
    for (let i = 0; cast.length < 180; i++) {
      const star = stars[i % stars.length], r = star.getBoundingClientRect(), c = star.cloneNode(true);
      c.removeAttribute("id");
      c.querySelectorAll("[id]").forEach((x) => x.removeAttribute("id"));
      c.style.cssText += `;position:absolute;left:${r.left}px;top:${r.top}px;width:${r.width}px;height:${r.height}px;margin:0`;
      const cs = getComputedStyle(star);
      c.style.font = cs.font; c.style.color = cs.color;
      crowd.append(c); cast.push(c);
    }
  }
  const bg = cast.map((el) => backdropOf(el.isConnected ? el : document.body));
  const inline = cast.map((el) => el.isConnected && getComputedStyle(el).display === "inline");

  const sheet = new CSSStyleSheet();
  sheet.replaceSync(`
    html *, html *::before, html *::after { visibility: hidden !important; transition: none !important; animation: none !important; }
    [data-ba-up] { overflow: visible !important; transform: none !important; translate: none !important; scale: none !important;
      rotate: none !important; filter: none !important; backdrop-filter: none !important; perspective: none !important;
      contain: none !important; container-type: normal !important; clip-path: none !important; mask: none !important; opacity: 1 !important;
      will-change: auto !important; content-visibility: visible !important; }
    html[data-ba-up] { background: ${light ? "#0a0a0a" : "#f4f4f4"} !important; overflow: hidden !important; }
    [data-ba], [data-ba] *, [data-ba]::before, [data-ba]::after, [data-ba] *::before, [data-ba] *::after { visibility: visible !important; }
    [data-ba] { transform-origin: 0 0 !important; opacity: 1 !important; pointer-events: none !important; max-width: none !important; }`);
  const restore = () => {
    document.adoptedStyleSheets = document.adoptedStyleSheets.filter((s) => s !== sheet);
    crowd?.remove();
    for (const f of undo.reverse()) f();
    for (const [p, x, y] of scrolls) p.scrollTo({ left: x, top: y, behavior: "instant" });
    document.title = title;
    removeEventListener("keydown", onKey, true);
    removeEventListener("pointerdown", unmute, true);
    audio.close();
    delete window.__badApple;
  };

  // ---- sound, which is also the clock ------------------------------------------------
  const started = performance.now();
  let source = null, zero = 0;
  const seconds = () => source ? audio.currentTime - zero : (performance.now() - started) / 1000;
  const unmute = async () => {
    if (source || !song) return;
    await audio.resume();
    if (source || audio.state !== "running") return;
    const at = seconds();
    const s = audio.createBufferSource();
    s.buffer = song; s.connect(audio.destination);
    zero = audio.currentTime - at; s.start(0, at); source = s;
  };
  const onKey = (e) => { if (e.key === "Escape") { show.stop(); e.preventDefault(); e.stopPropagation(); } else unmute(); };

  try {
    for (const p of up) mark(p, "data-ba-up");
    if (crowd) document.body.append(crowd);
    cast.forEach((el, i) => {
      keep(el, "style"); mark(el, "data-ba");
      if (inline[i]) el.style.setProperty("display", "inline-block", "important");
      if (!el.matches("img,video,canvas") && !solid(getComputedStyle(el).backgroundColor))
        el.style.setProperty("background-color", bg[i], "important");
      el.style.setProperty("transform", "none", "important");
    });
    document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet];
    for (const [p, x, y] of scrolls) p.scrollTo({ left: x, top: y, behavior: "instant" });
    const base = cast.map((el) => { const r = el.getBoundingClientRect(); return [r.left, r.top, Math.max(1, r.width), Math.max(1, r.height)]; });
    const now = base.map((b) => [b[0], b[1], b[2], b[3]]), on = cast.map(() => true);
    document.title = "♪ Bad Apple";
    addEventListener("keydown", onKey, true);
    addEventListener("pointerdown", unmute, true);
    unmute();

    // ---- frame -> blocks: same method as badapple/shapes.py --------------------------
    const cell = vh / ROWS, wide = Math.max(1, Math.round(vw / cell)), cw = vw / wide;
    const pad = Math.max(0, wide - COLS), left = pad >> 1, skip = Math.max(0, (COLS - wide) >> 1);
    const sum = new Int32Array((wide + 1) * (ROWS + 1)), W1 = wide + 1;
    const blocks = (f) => {
      const o = f * BYTES, bit = (x, y) => { const k = y * COLS + x; return ((film[o + (k >> 3)] >> (7 - (k & 7))) & 1) ^ (light ? 1 : 0); };
      let l = 0, r = 0;
      for (let y = 0; y < ROWS; y++) { l += bit(0, y); r += bit(COLS - 1, y); }
      l = l * 2 > ROWS ? 1 : 0; r = r * 2 > ROWS ? 1 : 0;
      for (let y = 0; y < ROWS; y++)
        for (let x = 0, row = 0; x < wide; x++) {
          const sx = x - left + skip;
          row += sx < 0 ? l : sx >= COLS ? r : bit(sx, y);
          sum[(y + 1) * W1 + x + 1] = sum[y * W1 + x + 1] + row;
        }
      const count = (x0, y0, x1, y1) => sum[y1 * W1 + x1] - sum[y0 * W1 + x1] - sum[y1 * W1 + x0] + sum[y0 * W1 + x0];
      const node = (x0, y0, x1, y1) => { const d = count(x0, y0, x1, y1), a = (x1 - x0) * (y1 - y0); return { x0, y0, x1, y1, on: d * 2 > a, err: Math.min(d, a - d) }; };
      const open = [node(0, 0, wide, ROWS)], budget = Math.min(cast.length, 220) * 0.8;
      let lit = open[0].on ? 1 : 0;
      while (lit < budget && open.length < budget * 4) {
        let w = 0;
        for (let i = 1; i < open.length; i++) if (open[i].err > open[w].err) w = i;
        const n = open[w]; if (!n.err) break;
        let best = Infinity, pair = null;
        const consider = (a, b, extra) => { const e = a.err + b.err + extra; if (e < best) { best = e; pair = [a, b]; } };
        for (let c = n.x0 + 1; c < n.x1; c++) consider(node(n.x0, n.y0, c, n.y1), node(c, n.y0, n.x1, n.y1), 1.5 + Math.abs(c - (n.x0 + n.x1) / 2) / (n.x1 - n.x0) / 2);
        for (let c = n.y0 + 1; c < n.y1; c++) consider(node(n.x0, n.y0, n.x1, c), node(n.x0, c, n.x1, n.y1), Math.abs(c - (n.y0 + n.y1) / 2) / (n.y1 - n.y0) / 2);
        open.splice(w, 1, ...pair); lit += pair[0].on + pair[1].on - n.on;
      }
      const out = [];
      for (const n of open) if (n.on) {
        const nx = Math.ceil((n.x1 - n.x0) / 7), ny = Math.ceil((n.y1 - n.y0) / 5), w = (n.x1 - n.x0) / nx, h = (n.y1 - n.y0) / ny;
        for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++)
          out.push([(n.x0 + i * w) * cw + 1.5, (n.y0 + j * h) * cell + 1.5, w * cw - 3, h * cell - 3]);
      }
      return out.sort((a, b) => b[2] * b[3] - a[2] * a[3]).slice(0, cast.length);
    };

    const draw = () => {
      for (let i = 0; i < cast.length; i++) {
        const [x, y, w, h] = now[i], [bx, by, bw, bh] = base[i], st = cast[i].style;
        if (w < 3 || h < 3) { if (on[i] !== null) { st.setProperty("transform", "scale(0)", "important"); on[i] = null; } continue; }
        // Fill the block, bending the shape only a little and cropping the rest.
        let sx = w / bw, sy = h / bh;
        if (sx > sy * 1.6) sy = sx / 1.6; else if (sy > sx * 1.6) sx = sy / 1.6;
        const cutX = Math.max(0, bw - w / sx), cutY = Math.max(0, bh - h / sy) / 2;
        st.setProperty("transform", `translate(${x - bx}px,${y - by - cutY * sy}px) scale(${sx},${sy})`, "important");
        st.setProperty("clip-path", cutX > 0.5 || cutY > 0.5 ? `inset(${cutY}px ${cutX}px ${cutY}px 0)` : "none", "important");
      }
    };
    const direct = (goal) => {
      const free = new Set(cast.keys()), target = now.map(([x, y, w, h]) => [x + w / 2, y + h / 2, 0, 0]);
      for (const g of goal) {
        let best = Infinity, who = -1;
        for (const i of free) {
          const n = now[i], b = base[i], dx = n[0] + n[2] / 2 - g[0] - g[2] / 2, dy = n[1] + n[3] / 2 - g[1] - g[3] / 2;
          const shape = Math.log((b[2] / b[3]) / (g[2] / g[3]));
          const cost = (dx * dx + dy * dy) / (cell * cell * 16) + 1.5 * shape * shape + (on[i] ? 0 : 2);
          if (cost < best) { best = cost; who = i; }
        }
        free.delete(who);
        if (!on[who]) { now[who] = [g[0] + g[2] / 2, g[1] + g[3] / 2, 0, 0]; on[who] = true; }
        target[who] = g;
      }
      for (const i of free) if (on[i] && now[i][2] < 3) on[i] = false;
      return target;
    };
    const glide = (target, k) => now.forEach((n, i) => { for (let j = 0; j < 4; j++) n[j] += (target[i][j] - n[j]) * k; });

    let last = -1;
    show.stats = { pieces: cast.length, frames: 0, ms: 0, get second() { return seconds(); }, get sound() { return !!source; } };
    await new Promise((done) => {
      const tick = () => {
        const f = Math.floor(seconds() * FPS);
        if (show.stopped || f >= total) return done();
        if (f !== last) {
          const t = performance.now();
          last = f; glide(direct(blocks(f)), 0.5); draw();
          show.stats.frames++; show.stats.ms += performance.now() - t;
        }
        requestAnimationFrame(tick);
      };
      tick();
    });
    if (!show.stopped) for (let k = 1; k <= 24; k++) { glide(base, Math.max(0.25, k / 24)); draw(); await new Promise(requestAnimationFrame); }
  } finally { restore(); }
})();
