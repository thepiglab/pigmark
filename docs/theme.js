/* PigMark — light/dark button. Runs before app.js, which repaints its charts on 'pigmark:theme'. */
(() => {
  'use strict';
  const root = document.documentElement;
  const $ = (s) => document.querySelector(s);
  const PALETTES = { light: 'pink', dark: 'soil' };
  const state = { mode: root.dataset.mode };
  const save = () => { try { localStorage.setItem('pigmark-mode', state.mode); } catch (e) { /* private mode */ } };
  function sync() {
    modeBtn.setAttribute('aria-label', `Switch to ${state.mode === 'dark' ? 'light' : 'dark'} mode`);
    $('meta[name="theme-color"]').content = getComputedStyle(root).getPropertyValue('--bg').trim();
  }
  // ── light and dark change in place, the new look spreading as a circle from (x, y) ──
  // One view transition holds two layers: the page as it was (old) and the live page (new). A mask on the
  // new layer decides which shows where. Each extra click on the light/dark button adds another wavefront
  // to the same mask, so rings of light and dark chase each other out and no click has to wait.
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
  const WAVE_MS = 750;
  const maskRule = (() => {
    const st = document.head.appendChild(document.createElement('style'));
    st.sheet.insertRule('::view-transition-new(root) {}');
    return st.sheet.cssRules[0].style;
  })();
  const setMask = (v) => { maskRule.setProperty('-webkit-mask-image', v); maskRule.setProperty('mask-image', v); };
  let burst = null;

  function paint(patch = {}) { // bring the page in line with `state`
    root.classList.add('theming'); // no per-element colour fades underneath the reveal
    root.dataset.mode = state.mode;
    root.dataset.palette = PALETTES[state.mode];
    sync();
    document.dispatchEvent(new Event('pigmark:theme'));
    void root.offsetWidth;
    root.classList.remove('theming');
  }
  function settle(b) {
    if (burst !== b) return;
    burst = null;
    cancelAnimationFrame(b.raf);
    if (root.dataset.mode !== state.mode) paint(); // an even number of clicks ends on the old look
    if (b.hold) b.hold.cancel();
    setMask('none');
    root.style.cursor = '';
    modeBtn.style.color = '';
    b.vt.skipTransition();
  }
  function frame(b) {
    if (burst !== b) return;
    const now = performance.now();
    let onNew = b.base;
    const radii = [];
    b.waves = b.waves.filter((t0) => {
      const t = Math.max(0, (now - t0) / WAVE_MS);
      if (t >= 1) { b.base = !b.base; onNew = b.base; return false; } // past the corners: it is the backdrop now
      radii.push(b.reach * t * (1.4 - 0.4 * t)); // quick off the mark, then nearly constant speed
      return true;
    });
    if (!b.waves.length) { settle(b); return; }
    const stops = []; // outermost wave first; the layer flips at every wavefront
    const ink = (on) => (on ? '#000' : 'transparent');
    radii.forEach((r) => { stops.unshift(`${ink(!onNew)} ${Math.max(0, r - 0.5).toFixed(1)}px`, `${ink(onNew)} ${(r + 0.5).toFixed(1)}px`); onNew = !onNew; });
    setMask(`radial-gradient(circle at ${b.x}px ${b.y}px, ${stops.join(', ')})`);
    b.raf = requestAnimationFrame(() => frame(b));
  }
  function restyle(patch, x, y, kind) {
    if (burst && (kind !== 'mode' || burst.kind !== 'mode')) settle(burst);
    Object.assign(state, patch);
    save();
    modeBtn.dataset.icon = state.mode; // the icon answers straight away, whatever the page is doing
    if (burst) { // another click while rings are still travelling
      burst.waves.push(performance.now());
      modeBtn.style.color = burst.inks[state.mode] || '';
      return;
    }
    if (!document.startViewTransition || calm.matches) { paint(patch); return; }
    const inkNow = () => getComputedStyle(root).getPropertyValue('--ink-2').trim();
    const b = { kind, x, y, waves: [performance.now()], base: false, raf: 0, inks: {} };
    b.reach = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y)) + 2;
    burst = b;
    if (kind === 'mode') root.style.cursor = 'pointer'; // the button itself gets no hover while the rings run
    b.inks[root.dataset.mode] = inkNow();
    const target = state.mode;
    setMask('linear-gradient(transparent, transparent)'); // first frame: old look everywhere
    b.vt = document.startViewTransition(() => {
      if (burst !== b) return;
      const latest = state.mode;
      state.mode = target; // clicks may already have flipped it back; this layer is the first click's look
      paint(patch);
      state.mode = latest;
      sync();
      b.inks[target] = inkNow();
      if (kind === 'mode') modeBtn.style.color = b.inks[latest];
    });
    b.vt.ready.then(() => {
      if (burst !== b) return;
      // keeps the transition open until the last ring has left the screen
      b.hold = root.animate({ opacity: [1, 1] }, { duration: 1000, iterations: Infinity, pseudoElement: '::view-transition-new(root)' });
      // the browser needs a moment to photograph the page: start the first ring already on its way
      const lag = Math.max(0, performance.now() - b.waves[0] - 70);
      b.waves = b.waves.map((t) => t + lag);
      frame(b);
    }).catch(() => settle(b));
    b.vt.finished.then(() => settle(b), () => settle(b)); // cut short by the browser, e.g. a window resize
  }

  // the panel summary is only filler at the top level; keep it once a field or benchmark is open
  const kicker = $('#focus-kicker');
  const mark = () => $('#focus').toggleAttribute('data-root', /^Suite/.test(kicker.textContent));
  new MutationObserver(mark).observe(kicker, { childList: true, characterData: true, subtree: true });
  mark();

  // ── light / dark toggle: a moon by day, a sun by night ──
  const modeBtn = document.createElement('button');
  modeBtn.type = 'button';
  modeBtn.className = 'nav-mode';
  modeBtn.dataset.icon = state.mode;
  modeBtn.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">
    <g class="nm-moon"><path d="M20 14.2A8.2 8.2 0 0 1 9.8 4 8.2 8.2 0 1 0 20 14.200Z"/></g>
    <g class="nm-sun"><circle cx="12" cy="12" r="4"/><path class="nm-rays" d="M12 2.800v2M12 19.200v2M2.800 12h2M19.200 12h2M5.500 5.500l1.400 1.400M17.100 17.100l1.400 1.400M5.500 18.500l1.400-1.400M17.100 6.900l1.400-1.400"/></g></svg>`;
  const flip = (x, y) => restyle({ mode: state.mode === 'dark' ? 'light' : 'dark' }, x, y, 'mode');
  // While a transition runs the browser may hand clicks to <html> instead of the button, so go by position then.
  const onBtn = (e) => {
    if (modeBtn.contains(e.target)) return true;
    if (!burst) return false;
    const r = modeBtn.getBoundingClientRect();
    return e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
  };
  let pressed = false;
  document.addEventListener('pointerdown', (e) => { // a mouse toggles on press, not release
    pressed = e.pointerType === 'mouse' && e.button === 0 && onBtn(e);
    if (pressed) flip(e.clientX, e.clientY);
  }, true);
  document.addEventListener('click', (e) => {
    const was = pressed;
    pressed = false;
    if (!was && !onBtn(e)) return;
    e.stopPropagation(); // not a click-away: keep the selected model and benchmark
    if (was) return;
    const r = modeBtn.getBoundingClientRect(); // touch, pen or keyboard
    if (e.detail > 0) flip(e.clientX, e.clientY); else flip(r.left + r.width / 2, r.top + r.height / 2);
  }, true);
  $('.nav-gh').before(modeBtn);

  sync();
})();
