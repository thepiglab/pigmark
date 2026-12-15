/* ==========================================================================
   PigMark · static site
   Zoomable 4-level sunburst · annotated EEG explorer · task table
   Pure vanilla JS. No build step. All colours are read from CSS custom props.
   ========================================================================== */
(() => {
  'use strict';

  // ───────────────────────── constants & helpers ─────────────────────────
  const DATA_URL = './data/benchmarks.json';
  const REPO = 'https://github.com/thepiglab/pigmark';
  const docUrl = (id) => `${REPO}/blob/main/docs/tasks/${encodeURIComponent(id)}.md`;
  const TAU = Math.PI * 2;
  const SVGNS = 'http://www.w3.org/2000/svg';
  const R_OUT = 304;
  const MIN_FONT = 7.5;
  const REDUCED = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // fingers: no hover, so the copy says "tap" and highlights don't stick to the last thing touched
  const TOUCH = !!(window.matchMedia && window.matchMedia('(hover: none)').matches);
  const CLICK = TOUCH ? 'Tap' : 'Click';

  const FIELD_ORDER = ['Clinical & ICU', 'Sleep & Vigilance', 'BCI & Neurotech', 'Cognitive & Biomarkers'];
  const FIELD_VAR = {
    'Clinical & ICU': '--f-clin',
    'Sleep & Vigilance': '--f-sleep',
    'BCI & Neurotech': '--f-bci',
    'Cognitive & Biomarkers': '--f-cog',
  };
  const FIELD_FALLBACK = ['#B4283C', '#2340A8', '#0B7A5C', '#C98A0B'];
  // what each suite is, under the suite name and on its button
  const SUITE_ABOUT = {
    full: 'All 26 tasks across the 4 fields. The PigMark score is the average over these.',
    open: 'The 19 tasks whose data anyone can download without a data-use agreement, so results can be reproduced end to end.',
    clinical: 'The 10 Clinical & ICU tasks: seizures, abnormal EEG, ICU patterns and neonatal monitoring.',
    lite: '8 openly downloadable tasks, 2 from each field, for a quick run. R² vs Full shows how closely it ranks models like the full score.',
  };
  const SUITE_NOTE = {
    lite: '2 open tasks per field',
    open: 'every openly downloadable dataset',
    clinical: 'every clinical & ICU task',
    full: 'every task in the benchmark',
  };
  const AREA_UNIT = { count: 'tasks', hours: 'h', subjects: 'subjects', channels: 'ch' };
  const GAINS = [0.5, 1, 2, 4];
  const RAMP = { 1: 1, 2: 0.78, 3: 0.56, 4: 0.36 }; // share of field pigment per depth

  const $ = (id) => document.getElementById(id);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const ease = (t) => 1 - Math.pow(1 - t, 3); // cubic-out
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const uniq = (arr) => [...new Set(arr)];
  const titleCase = (s) => s.charAt(0).toUpperCase() + s.slice(1);

  function fmtNum(v) {
    if (v == null || !isFinite(v)) return '—';
    if (Math.abs(v) >= 10000) return Math.round(v / 1000) + 'k';
    if (Math.abs(v) >= 1000) return (v / 1000).toFixed(1).replace(/\.0$/, '') + 'k';
    if (Math.abs(v) < 10 && v % 1 !== 0) return v.toFixed(1);
    return String(Math.round(v));
  }
  const fmtFull = (v) => (v % 1 !== 0 ? v.toLocaleString('en-US', { maximumFractionDigits: 1 }) : v.toLocaleString('en-US'));
  const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;

  // colour utils (hex / rgb[a])
  function parseColor(c) {
    c = String(c || '').trim();
    if (c[0] === '#') {
      let h = c.slice(1);
      if (h.length === 3 || h.length === 4) h = h.split('').map((x) => x + x).join('');
      const n = parseInt(h.slice(0, 6), 16);
      if (isNaN(n)) return null;
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    const m = c.match(/rgba?\(([^)]+)\)/i);
    if (m) {
      const p = m[1].split(/[\s,/]+/).filter(Boolean).map(parseFloat);
      if (p.length >= 3) return [p[0], p[1], p[2]];
    }
    return null;
  }
  const toRgb = (a) => `rgb(${a.map((v) => Math.round(v)).join(',')})`;
  function mix(c1, c2, t) {
    const a = parseColor(c1) || [128, 128, 128];
    const b = parseColor(c2) || [128, 128, 128];
    return toRgb(a.map((v, i) => v + (b[i] - v) * t));
  }
  function alpha(c, al) {
    const a = parseColor(c) || [128, 128, 128];
    return `rgba(${a[0]},${a[1]},${a[2]},${al})`;
  }
  function luminance(c) {
    const a = parseColor(c);
    if (!a) return 0.5;
    const [r, g, b] = a.map((v) => {
      v /= 255;
      return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }

  // ───────────────────────── theme (from CSS) ─────────────────────────
  let T = {};
  function readTheme() {
    const cs = getComputedStyle(document.documentElement);
    const v = (n, f) => cs.getPropertyValue(n).trim() || f;
    T = {
      bg: v('--bg', '#F4EFE4'),
      surface: v('--surface', '#FBF8F1'),
      surface2: v('--surface-2', '#EDE7D9'),
      ink: v('--ink', '#17150F'),
      ink2: v('--ink-2', '#45413A'),
      ink3: v('--ink-3', '#6E685B'),
      ink4: v('--ink-4', '#A9A397'),
      rule2: v('--rule-2', 'rgba(23,21,15,.18)'),
      rule3: v('--rule-3', 'rgba(23,21,15,.08)'),
      accent: v('--accent', '#E34A1E'),
      fields: {},
      cogText: v('--f-cog-text', '#8A5E00'),
      sbMix: v('--sb-mix', v('--bg', '#F4EFE4')),
      sbLabel: v('--sb-label', '#17150F'),
      sbLabelInv: v('--sb-label-inv', '#FFFDF7'),
      sbCenter: v('--sb-center', v('--bg', '#F4EFE4')),
      real: v('--real', '#0B5E47'),
      synth: v('--synth', '#7A5200'),
      plotBg: v('--plot-bg', '#FBF8F1'),
      gridMinor: v('--grid-minor', 'rgba(180,40,60,.07)'),
      gridMajor: v('--grid-major', 'rgba(180,40,60,.20)'),
      traceInk: v('--trace-ink', '#1B1A17'),
      traceBase: v('--trace-baseline', 'rgba(23,21,15,.10)'),
      cursor: v('--cursor', '#E34A1E'),
      psdLine: v('--psd-line', '#17150F'),
      psdFill: v('--psd-fill', 'rgba(23,21,15,.06)'),
      bandAlpha: parseFloat(v('--band-alpha', '0.13')) || 0.13,
      ui: v('--font-ui', 'system-ui, sans-serif'),
      mono: v('--font-mono', 'ui-monospace, monospace'),
      serif: v('--font-serif', 'Georgia, serif'),
    };
    FIELD_ORDER.forEach((f, i) => { T.fields[f] = v(FIELD_VAR[f], FIELD_FALLBACK[i]); });
  }
  const fieldColor = (f) => T.fields[f] || FIELD_FALLBACK[Math.max(0, FIELD_ORDER.indexOf(f)) % 4];
  const fieldTextColor = (f) => (f === 'Cognitive & Biomarkers' ? T.cogText : fieldColor(f));
  // same colours as CSS references, for markup: these follow a theme switch by themselves
  const fieldVar = (f) => (FIELD_VAR[f] ? `var(${FIELD_VAR[f]})` : fieldColor(f));
  const fieldTextVar = (f) => (f === 'Cognitive & Biomarkers' ? 'var(--f-cog-text)' : fieldVar(f));
  const labelColor = (fill) => (luminance(fill) < 0.18 ? T.sbLabelInv : T.sbLabel);

  // Re-read the CSS and repaint whatever has colours or fonts baked in (canvases, SVG, glyphs).
  // Synchronous, so it can run inside a view transition; keeps zoom, selection, sort and scroll.
  let redrawHero = () => {};
  document.addEventListener('pigmark:theme', () => {
    readTheme();
    mcache.clear();
    hatchCache.clear();
    redrawHero();
    if (CL.built) { CL.geo = null; renderClinical(false); } // label widths follow the font
    if (!S.root) return;
    colorize();
    renderSunburst();
    drawTrace();
    drawPsd();
    if (!LB.built) return;
    renderLegend();
    renderPareto(false);
    renderScaling();
    renderLbTable();
    renderMatrix();
    renderRadar(false);
  });

  // text measurement for SVG label fitting
  const mctx = document.createElement('canvas').getContext('2d');
  const mcache = new Map();
  function textW(s, size, weight) {
    const k = `${weight}|${size}|${s}`;
    let w = mcache.get(k);
    if (w === undefined) {
      mctx.font = `${weight} ${size}px ${T.ui}`;
      w = mctx.measureText(s).width * 1.08; // safety margin for variable-axis rendering differences
      mcache.set(k, w);
    }
    return w;
  }
  // inked height of a label above and below its centre line (SVG dominant-baseline="central"), so p and g tails count
  function textInk(s, size, weight) {
    const k = `ink|${weight}|${size}|${s}`;
    let v = mcache.get(k);
    if (v === undefined) {
      mctx.font = `${weight} ${size}px ${T.ui}`;
      mctx.textBaseline = 'middle';
      const mt = mctx.measureText(s);
      mctx.textBaseline = 'alphabetic';
      v = { up: Math.max(mt.actualBoundingBoxAscent || 0, size * 0.42), dn: Math.max(mt.actualBoundingBoxDescent || 0, size * 0.3) };
      mcache.set(k, v);
    }
    return v;
  }

  // ───────────────────────── state ─────────────────────────
  const S = {
    data: null,
    benches: [],
    byId: new Map(),
    order: [], // bench ids in tree order
    suites: {},
    suiteKeys: [],
    suite: 'full',
    area: 'count',
    root: null,
    nodes: [],
    focus: null,
    hover: null,
    anim: 0,
    task: null,
    picked: null, // task the user selected (S.task is merely the one on display)
    wf: null,
    wfCache: new Map(),
    wfToken: 0,
    example: 0,
    gain: 1,
    hl: -1,
    draw: { prog: 1, raf: 0, start: 0 },
    hoverPt: null,
    psdHover: null,
    psd: null,
    sort: { key: null, dir: 1 },
    filter: { q: '', fields: new Set() },
    r2m: null,
  };

  function pearsonR(xs, ys) {
    const n = xs.length;
    if (n < 3) return null;
    let mx = 0, my = 0;
    for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
    mx /= n; my /= n;
    let num = 0, dx = 0, dy = 0;
    for (let i = 0; i < n; i++) {
      const a = xs[i] - mx, b = ys[i] - my;
      num += a * b; dx += a * a; dy += b * b;
    }
    const den = Math.sqrt(dx * dy);
    return den > 1e-12 ? clamp(num / den, -1, 1) : null;
  }

  function buildR2Model() {
    const allIds = (S.suites.full || S.order || []).slice();
    if (!allIds.length || !LB.models.length) return;
    const track = 'T3_finetune_e2e';
    const complete = LB.models.filter((mm) => allIds.every((id) => mm.per_task && mm.per_task[id] && mm.per_task[id][track] && mm.per_task[id][track].mean != null));
    if (complete.length < 3) return;
    const n = complete.length;
    const byTask = new Map(allIds.map((id) => [id, complete.map((mm) => mm.per_task[id][track].mean)]));
    const fullMean = new Array(n).fill(0);
    allIds.forEach((id) => {
      const col = byTask.get(id);
      for (let i = 0; i < n; i++) fullMean[i] += col[i];
    });
    for (let i = 0; i < n; i++) fullMean[i] /= allIds.length;
    S.r2m = { allIds, byTask, fullMean, n, cache: new Map() };
  }

  function subsetR2(ids) {
    const m = S.r2m;
    if (!m || !ids || !ids.length) return null;
    const uniqIds = uniq(ids).filter((id) => m.byTask.has(id)).sort();
    const k = uniqIds.length;
    if (!k) return null;
    const key = uniqIds.join(',');
    if (m.cache.has(key)) return m.cache.get(key);
    const n = m.n, N = m.allIds.length;
    if (k === N) {
      const res = { r2: 1, r: 1, r2Out: null, rOut: null, k, kOut: 0, n };
      m.cache.set(key, res);
      return res;
    }
    const sub = new Array(n).fill(0);
    uniqIds.forEach((id) => {
      const col = m.byTask.get(id);
      for (let i = 0; i < n; i++) sub[i] += col[i];
    });
    for (let i = 0; i < n; i++) sub[i] /= k;
    const r = pearsonR(sub, m.fullMean);
    const kOut = N - k;
    let rOut = null;
    if (kOut > 0) {
      const set = new Set(uniqIds);
      const out = new Array(n).fill(0);
      m.allIds.forEach((id) => {
        if (set.has(id)) return;
        const col = m.byTask.get(id);
        for (let i = 0; i < n; i++) out[i] += col[i];
      });
      for (let i = 0; i < n; i++) out[i] /= kOut;
      rOut = pearsonR(sub, out);
    }
    const res = { r2: r == null ? null : r * r, r, r2Out: rOut == null ? null : rOut * rOut, rOut, k, kOut, n };
    m.cache.set(key, res);
    return res;
  }

  const fmtR2 = (v) => (v == null || !isFinite(v) ? '—' : v.toFixed(2));
  function r2Tip(st, label) {
    if (!st || st.r2 == null) return 'Variance in the full 26-task benchmark explained by the current subset (fine-tuned T3).';
    if (st.kOut === 0) return `All ${st.k} tasks — this is the full benchmark (R² = 1.00). Pick a suite or click any slice to see how closely a subset tracks it.`;
    const out = st.r2Out != null ? ` Against the ${st.kOut} other tasks alone: R² = ${st.r2Out.toFixed(3)}.` : '';
    return `How closely ${label} (${plural(st.k, 'task')}) tracks the full ${st.k + st.kOut}-task benchmark across ${st.n} fine-tuned (T3) models: R² = ${st.r2.toFixed(3)} (r = ${st.r.toFixed(3)}).${out}`;
  }

  // ───────────────────────── boot ─────────────────────────
  document.addEventListener('DOMContentLoaded', init);

  async function init() {
    readTheme();
    heroTrace();
    let data;
    try {
      const res = await fetch(DATA_URL, { cache: 'no-cache' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      data = await res.json();
    } catch (err) {
      showFatal(err);
      return;
    }
    S.data = data;
    S.benches = Array.isArray(data.benchmarks) ? data.benchmarks : [];
    S.benches.forEach((b) => S.byId.set(b.id, b));
    S.suites = data.suites || { full: S.benches.map((b) => b.id) };
    const SUITE_ORDER = ['full', 'open', 'clinical', 'lite']; // default first, then each one narrower
    S.suiteKeys = Object.keys(S.suites).sort((a, b) => (SUITE_ORDER.indexOf(a) + 1 || 99) - (SUITE_ORDER.indexOf(b) + 1 || 99));
    S.suite = S.suiteKeys[0];

    buildTree();
    buildSunburst();
    buildToolbar();
    buildExplorerChrome();
    buildTable();
    const chartsIn = Promise.allSettled([initLeaderboard(), initClinical()]);

    measureStage();
    computeLayout();
    S.focus = S.root;
    applyTargets(true);
    updateAtlasChrome();

    if (!route(true)) openTask(S.byId.has('siena') ? 'siena' : S.order[0], { sync: false });
    // A link to a section below the charts jumps before they have loaded; once they are in, they push the target
    // down, so jump again, unless the reader has already started moving
    let moved = false;
    ['wheel', 'touchstart', 'keydown', 'pointerdown'].forEach((ev) => window.addEventListener(ev, () => { moved = true; }, { once: true, passive: true }));
    chartsIn.then(() => {
      const h = location.hash.slice(1);
      const id = /^task\//.test(h) ? 'signals' : h === 'clinical' ? 'stress' : ['stress', 'method', 'signals', 'tasks'].includes(h) ? h : null;
      if (id && !moved) scrollToId(id, true);
    });

    window.addEventListener('hashchange', () => route(false));
    document.addEventListener('keydown', onKey);
    document.addEventListener('click', onBlankClick);
    // a button row that scrolls sideways brings the chosen button into view
    document.addEventListener('click', (e) => {
      const b = e.target.closest && e.target.closest('.seg button');
      const row = b && b.parentNode;
      if (!row || row.scrollWidth <= row.clientWidth + 1) return;
      const r = row.getBoundingClientRect(), q = b.getBoundingClientRect();
      row.scrollBy({ left: q.left + q.width / 2 - r.left - r.width / 2, behavior: REDUCED ? 'auto' : 'smooth' });
    });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => { mcache.clear(); renderSunburst(); requestDraw(); });
    }
    if ('ResizeObserver' in window) {
      const ro = new ResizeObserver(() => requestDraw());
      ro.observe($('trace-wrap'));
      ro.observe($('psd-wrap'));
      new ResizeObserver(() => { if (measureStage()) applyTargets(true); }).observe(stage);
    } else {
      window.addEventListener('resize', requestDraw);
    }
  }

  function showFatal(err) {
    const stage = $('sb-stage');
    const msg = location.protocol === 'file:'
      ? 'Open this page through a local web server (e.g. <code>python3 -m http.server</code> in <code>docs/</code>) so it can load <code>data/benchmarks.json</code>.'
      : `Could not load <code>data/benchmarks.json</code> (${esc(err && err.message)}).`;
    if (stage) stage.insertAdjacentHTML('beforeend', `<div class="fatal">${msg}</div>`);
  }

  // ───────────────────────── dropdowns ─────────────────────────
  // The <select> stays in the page, hidden, as the value and the source of 'change' events;
  // the button and list in front of it carry the site's own styling.
  function syncDropdown(sel) {
    const v = sel.parentNode.querySelector('.dd-val');
    if (v) v.textContent = sel.selectedIndex >= 0 ? sel.options[sel.selectedIndex].text : '';
  }
  function dropdown(sel) {
    const box = sel.parentNode;
    const opts = [...sel.options];
    const btn = document.createElement('button');
    const list = document.createElement('div');
    const lab = document.querySelector(`label[for="${sel.id}"]`);
    const name = (lab || sel.closest('label').querySelector('.vh')).textContent.trim();
    btn.type = 'button'; btn.className = 'dd-btn'; btn.id = `${sel.id}-btn`;
    btn.setAttribute('role', 'combobox');
    btn.setAttribute('aria-haspopup', 'listbox');
    btn.setAttribute('aria-expanded', 'false');
    btn.setAttribute('aria-controls', `${sel.id}-list`);
    btn.setAttribute('aria-label', name);
    // every option is laid out at zero height, so the button is as wide as the longest and never changes size
    btn.innerHTML = `<span class="dd-val"></span><span class="dd-size" aria-hidden="true">${opts.map((o) => `<span>${esc(o.text)}</span>`).join('')}</span><svg class="dd-chev" viewBox="0 0 10 6" aria-hidden="true"><path d="M1 1l4 4 4-4"/></svg>`;
    list.className = 'dd-list'; list.id = `${sel.id}-list`; list.hidden = true;
    list.setAttribute('role', 'listbox');
    list.setAttribute('aria-label', name);
    const head = (o, i) => { const g = o.parentNode; return g.nodeName === 'OPTGROUP' && (!i || opts[i - 1].parentNode !== g) ? `<div class="dd-grp" style="${esc(g.getAttribute('style') || '')}"><i></i>${esc(g.label)}</div>` : ''; };
    list.innerHTML = opts.map((o, i) => `${head(o, i)}<div class="dd-opt" role="option" id="${sel.id}-o${i}" data-i="${i}"><svg viewBox="0 0 12 10" aria-hidden="true"><path d="M1 5l3.5 3.5L11 1"/></svg><span>${esc(o.text)}</span></div>`).join('');
    const els = [...list.querySelectorAll('.dd-opt')];
    sel.hidden = true;
    if (lab) lab.htmlFor = btn.id;
    box.insertBefore(btn, sel);
    box.appendChild(list);
    syncDropdown(sel);

    let at = -1, typed = '', typedAt = 0;
    const isOpen = () => !list.hidden;
    const move = (i, scroll) => {
      at = clamp(i, 0, opts.length - 1);
      els.forEach((el, k) => el.classList.toggle('on', k === at));
      btn.setAttribute('aria-activedescendant', `${sel.id}-o${at}`);
      if (!scroll) return;
      const el = els[at]; // scroll the list only, never the page
      if (el.offsetTop < list.scrollTop) list.scrollTop = el.offsetTop - 4;
      else if (el.offsetTop + el.offsetHeight > list.scrollTop + list.clientHeight) list.scrollTop = el.offsetTop + el.offsetHeight + 4 - list.clientHeight;
    };
    const away = (e) => { if (!box.contains(e.target)) close(); };
    const open = () => {
      els.forEach((el, k) => el.setAttribute('aria-selected', String(k === sel.selectedIndex)));
      list.hidden = false;
      list.classList.remove('up', 'end');
      const b = btn.getBoundingClientRect(), h = list.offsetHeight + 8;
      list.classList.toggle('up', innerHeight - b.bottom < h && b.top - 60 > h); // 60: the sticky header
      list.classList.toggle('end', b.left + list.offsetWidth > document.documentElement.clientWidth - 8);
      btn.setAttribute('aria-expanded', 'true');
      move(Math.max(0, sel.selectedIndex), true);
      document.addEventListener('pointerdown', away, true);
    };
    function close() {
      list.hidden = true;
      btn.setAttribute('aria-expanded', 'false');
      btn.removeAttribute('aria-activedescendant');
      document.removeEventListener('pointerdown', away, true);
    }
    const choose = (i) => {
      close();
      if (i === sel.selectedIndex) return;
      sel.selectedIndex = i;
      syncDropdown(sel);
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    };
    btn.addEventListener('click', () => { if (isOpen()) close(); else open(); });
    btn.addEventListener('blur', close);
    list.addEventListener('pointerdown', (e) => e.preventDefault()); // keep focus on the button
    list.addEventListener('mousedown', (e) => e.preventDefault());
    list.addEventListener('pointermove', (e) => { const o = e.target.closest('.dd-opt'); if (o && +o.dataset.i !== at) move(+o.dataset.i); });
    list.addEventListener('click', (e) => {
      e.preventDefault(); // a wrapping <label> would pass the click to the button and reopen the list
      const o = e.target.closest('.dd-opt');
      if (o) choose(+o.dataset.i);
    });
    btn.addEventListener('keydown', (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key, was = isOpen();
      const steps = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: opts.length - 1, PageDown: at + 8, PageUp: at - 8 };
      if (k === 'Tab') { if (was) choose(at); return; }
      if (k === 'Escape') { if (!was) return; close(); } else if (k === 'Enter' || (k === ' ' && !(typed && e.timeStamp - typedAt < 600))) { if (was) choose(at); else open(); } else if (k in steps) { if (was) move(steps[k], true); else if (/^Arrow/.test(k)) open(); else return; } else if (k.length === 1) {
        typed = e.timeStamp - typedAt < 600 ? typed + k.toLowerCase() : k.toLowerCase();
        typedAt = e.timeStamp;
        if (!was) open();
        const n = opts.length, from = typed.length > 1 ? at : at + 1;
        for (let j = 0; j < n; j++) { const c = (from + j) % n; if (opts[c].text.toLowerCase().startsWith(typed)) { move(c, true); break; } }
      } else if (k !== 'ArrowLeft' && k !== 'ArrowRight') return;
      e.preventDefault();
      e.stopPropagation(); // the page's own arrow and Escape shortcuts
    });
  }

  // ───────────────────────── routing ─────────────────────────
  function route(initial) {
    let h = location.hash.slice(1);
    try { h = decodeURIComponent(h); } catch (e) { /* keep raw */ }
    let m = h.match(/^task\/(.+)$/);
    if (m && S.byId.has(m[1])) {
      openTask(m[1], { scroll: true, instant: initial, sync: true });
      return true;
    }
    m = h.match(/^suite\/(.+)$/);
    if (m && S.suites[m[1]]) {
      setSuite(m[1], initial);
      if (!initial) scrollToId('atlas');
      return true;
    }
    return false;
  }
  function setHash(h) {
    if (location.hash !== h) {
      try { history.replaceState(null, '', h); } catch (e) { /* ignore */ }
    }
  }
  function scrollToId(id, instant) {
    const sec = $(id);
    if (!sec) return;
    const el = sec.querySelector('.sec-head') || sec;
    requestAnimationFrame(() => el.scrollIntoView({ behavior: instant || REDUCED ? 'auto' : 'smooth', block: 'start' }));
  }

  function onKey(e) {
    const tag = (e.target && e.target.tagName) || '';
    if (/INPUT|TEXTAREA|SELECT/.test(tag)) return;
    if (e.key === 'Escape') {
      if (S.focus && S.focus.parent) {
        zoomTo(S.focus.parent);
        if (S.focus === S.root) clearTask();
        e.preventDefault();
      }
      return;
    }
    if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && !e.metaKey && !e.ctrlKey && !e.altKey && !e.shiftKey && signalsInView()) {
      stepTask(e.key === 'ArrowLeft' ? -1 : 1);
      e.preventDefault();
    }
  }
  // ← / → belong to §05 (examples) only while it covers the middle of the window
  function signalsInView() {
    const r = $('signals').getBoundingClientRect();
    const mid = window.innerHeight / 2;
    return r.top < mid && r.bottom > mid;
  }

  // run fn without letting a height change further up the page move what the reader is looking at
  function keepPut(el, fn) {
    const y = el.getBoundingClientRect().top;
    fn();
    const dy = el.getBoundingClientRect().top - y;
    if (Math.abs(dy) > 0.5) window.scrollBy({ top: dy, behavior: 'instant' });
  }

  // phones: .m-tog opens the block after it, .m-all shows the rest of the table before it (hidden on wider screens)
  document.querySelectorAll('.m-tog, .m-all').forEach((b) => b.addEventListener('click', () => {
    const open = b.getAttribute('aria-expanded') !== 'true';
    const set = () => b.setAttribute('aria-expanded', String(open));
    const tbl = b.previousElementSibling;
    if (b.matches('.m-tog')) { set(); if (b.parentNode.matches('.wf-grid')) b.parentNode.classList.toggle('more', open); return; }
    const all = () => { set(); tbl.classList.toggle('all', open); tbl.parentNode.classList.toggle('m-open', open); };
    keepPut(open ? tbl : b, all); // opening leaves the rows where they are, closing leaves the button
  }));

  // clicking empty page deselects the benchmark
  const KEEP_SEL = '.dd-list, a, button, input, select, label, th, tr[data-id], .pt, .arc, #focus, #signals';
  function onBlankClick(e) {
    if (e.defaultPrevented || !e.target.closest || e.target.closest(KEEP_SEL)) return;
    if (String(window.getSelection && window.getSelection())) return; // finishing a text selection
    if (!e.target.closest('#leaderboard')) keepPut(e.target, clearTask);
  }
  function clearTask() {
    if (S.focus && S.focus !== S.root) zoomTo(S.root);
    S.picked = null;
    markPickedRow();
    if (/^#task\//.test(location.hash)) setHash(location.pathname + location.search);
  }
  function markPickedRow() {
    document.querySelectorAll('#task-rows tr').forEach((tr) => tr.classList.toggle('active', tr.dataset.id === S.picked));
  }

  // ═════════════════════════ SUNBURST ═════════════════════════
  function mkNode(o) {
    const n = Object.assign({ children: [], parent: null, value: 0, x0: 0, x1: 0, benches: [] }, o);
    n.cur = { a0: 0, a1: 0, r0: 0, r1: 0, op: 0, c: 0 };
    n.idx = S.nodes.length;
    S.nodes.push(n);
    if (n.parent) n.parent.children.push(n);
    return n;
  }

  function buildTree() {
    S.nodes = [];
    S.order = [];
    const root = mkNode({ key: 'root', kind: 'root', name: 'PigMark', depth: 0 });
    const fields = [
      ...FIELD_ORDER.filter((f) => S.benches.some((b) => b.field === f)),
      ...uniq(S.benches.map((b) => b.field)).filter((f) => !FIELD_ORDER.includes(f)),
    ];
    fields.forEach((f) => {
      const fn = mkNode({ key: `f:${f}`, kind: 'field', name: f, depth: 1, parent: root, field: f });
      const inField = S.benches.filter((b) => b.field === f);
      uniq(inField.map((b) => b.subdomain)).forEach((s) => {
        const sn = mkNode({ key: `s:${f}/${s}`, kind: 'sub', name: s, depth: 2, parent: fn, field: f });
        inField.filter((b) => b.subdomain === s).forEach((b) => {
          const bn = mkNode({ key: `b:${b.id}`, kind: 'bench', name: b.short_name || b.id, depth: 3, parent: sn, field: f, b });
          S.order.push(b.id);
          const classes = Array.isArray(b.classes) && b.classes.length ? b.classes : [b.classes_label || b.task_type || 'target'];
          classes.forEach((c, ci) => mkNode({ key: `c:${b.id}/${ci}`, kind: 'class', name: String(c), depth: 4, parent: bn, field: f, b }));
        });
      });
    });
    // bench lists per node
    S.nodes.forEach((n) => {
      if (n.kind === 'bench' || n.kind === 'class') n.benches = [n.b];
    });
    const collect = (n) => {
      if (n.kind === 'bench') return n.benches;
      if (n.kind === 'class') return [];
      n.benches = n.children.flatMap(collect);
      return n.benches;
    };
    collect(root);
    S.root = root;
    colorize();
  }

  function colorize() {
    S.nodes.forEach((n) => {
      if (n.kind === 'root') n.color = T.sbCenter;
      else n.color = mix(T.sbMix, fieldColor(n.field), RAMP[n.depth] || 0.5);
    });
  }

  function leafValue(b) {
    const ids = S.suites[S.suite] || [];
    if (!ids.includes(b.id)) return 0;
    switch (S.area) {
      case 'hours': return Math.max(0, +b.approx_hours || +b.hours || 0);
      case 'subjects': return Math.max(0, +b.subjects || 0);
      case 'channels': return Math.max(0, +b.channels || 0);
      default: return 1;
    }
  }
  function computeLayout() {
    const val = (n) => {
      if (n.kind === 'bench') {
        n.value = leafValue(n.b);
        const k = n.children.length;
        n.children.forEach((c) => { c.value = k ? n.value / k : 0; });
        return n.value;
      }
      n.value = n.children.reduce((s, c) => s + val(c), 0);
      return n.value;
    };
    val(S.root);
    const part = (n, x0, x1) => {
      n.x0 = x0; n.x1 = x1;
      let x = x0;
      n.children.forEach((c) => {
        const w = n.value > 0 ? ((x1 - x0) * c.value) / n.value : 0;
        part(c, x, x + w);
        x += w;
      });
    };
    part(S.root, 0, 1);
  }
  const inSuite = (b) => (S.suites[S.suite] || []).includes(b.id);
  const isAncestor = (a, n) => { for (let p = n.parent; p; p = p.parent) if (p === a) return true; return false; };
  const ringsFor = (f) => Math.min(2, 4 - f.depth);

  // The atlas is drawn 640 units wide whatever its size on screen; U is units per pixel.
  let U = 1;
  const isSmall = () => U > 1.6; // under 400px
  function measureStage() {
    const u = 640 / (svg.getBoundingClientRect().width || 640);
    if (Math.abs(u - U) < 0.005) return false;
    U = u;
    return true;
  }

  function geom(f) {
    const rings = ringsFor(f);
    const R0 = rings === 2 ? (isSmall() ? 86 : 106) : rings === 1 ? 150 : R_OUT;
    // ring edges from the centre out; small charts give the outer ring, with its longer names, more room
    const edges = rings === 2 ? [R0, isSmall() ? R0 + 88 : (R0 + R_OUT) / 2, R_OUT] : rings === 1 ? [R0, R_OUT] : [R0];
    return { rings, R0, edges };
  }
  function targetFor(n, f, g) {
    if (n === f) return { a0: 0, a1: TAU, r0: 0, r1: g.R0, op: 1, c: 1 };
    const k = n.depth - f.depth;
    const span = f.x1 - f.x0 || 1;
    const a0 = clamp((n.x0 - f.x0) / span, 0, 1) * TAU;
    const a1 = clamp((n.x1 - f.x0) / span, 0, 1) * TAU;
    if (k <= 0) return { a0: 0, a1: TAU, r0: 0, r1: 0, op: 0, c: 1 };
    if (k > g.rings) return { a0, a1, r0: R_OUT, r1: R_OUT, op: 0, c: 0 };
    const desc = isAncestor(f, n);
    return { a0, a1, r0: g.edges[k - 1], r1: g.edges[k], op: desc && n.value > 0 ? 1 : 0, c: 0 };
  }

  function applyTargets(instant) {
    const f = S.focus;
    const g = geom(f);
    const targets = S.nodes.map((n) => targetFor(n, f, g));
    cancelAnimationFrame(S.anim);
    if (instant || REDUCED) {
      S.nodes.forEach((n, i) => { n.cur = targets[i]; });
      renderSunburst();
      return;
    }
    const from = S.nodes.map((n) => Object.assign({}, n.cur));
    const t0 = performance.now();
    const dur = 650;
    const step = (now) => {
      const t = Math.min(1, (now - t0) / dur);
      const e = ease(t);
      S.nodes.forEach((n, i) => {
        const a = from[i], b = targets[i];
        n.cur = { a0: lerp(a.a0, b.a0, e), a1: lerp(a.a1, b.a1, e), r0: lerp(a.r0, b.r0, e), r1: lerp(a.r1, b.r1, e), op: lerp(a.op, b.op, e), c: lerp(a.c, b.c, e) };
      });
      renderSunburst();
      if (t < 1) S.anim = requestAnimationFrame(step);
      else S.anim = 0;
    };
    S.anim = requestAnimationFrame(step);
  }

  let svg, gArcs, gLbls, tip, stage;
  function buildSunburst() {
    svg = $('sunburst');
    stage = $('sb-stage');
    tip = $('sb-tip');
    svg.innerHTML = '';
    const guide = document.createElementNS(SVGNS, 'circle');
    guide.setAttribute('class', 'ring-guide');
    guide.setAttribute('r', String(R_OUT + 9));
    svg.appendChild(guide);
    gArcs = document.createElementNS(SVGNS, 'g');
    gLbls = document.createElementNS(SVGNS, 'g');
    gArcs.setAttribute('class', 'arcs');
    gLbls.setAttribute('class', 'lbls');
    svg.appendChild(gArcs);
    svg.appendChild(gLbls);
    S.nodes.forEach((n) => {
      const p = document.createElementNS(SVGNS, 'path');
      p.setAttribute('class', `arc k-${n.kind}`);
      p.setAttribute('fill-rule', 'evenodd');
      p.setAttribute('data-key', n.key);
      p.addEventListener('click', (e) => { e.stopPropagation(); onArcClick(n); });
      p.addEventListener('pointerenter', (e) => { if (e.pointerType === 'touch') return; setHover(n); moveTip(e); }); // a tap zooms straight away
      p.addEventListener('pointermove', (e) => moveTip(e));
      p.addEventListener('pointerleave', () => setHover(null));
      n.el = p;
      gArcs.appendChild(p);
      const t = document.createElementNS(SVGNS, 'text');
      n.tel = t;
      n.tkey = '';
      gLbls.appendChild(t);
    });
    svg.addEventListener('pointerleave', () => setHover(null));
  }

  function arcPath(a0, a1, r0, r1) {
    const P = (r, a) => `${(r * Math.sin(a)).toFixed(2)},${(-r * Math.cos(a)).toFixed(2)}`;
    if (a1 - a0 >= TAU - 1e-4) {
      const outer = `M0,${(-r1).toFixed(2)}A${r1},${r1} 0 1 1 0,${r1.toFixed(2)}A${r1},${r1} 0 1 1 0,${(-r1).toFixed(2)}Z`;
      if (r0 <= 0.05) return outer;
      return `${outer}M0,${(-r0).toFixed(2)}A${r0},${r0} 0 1 0 0,${r0.toFixed(2)}A${r0},${r0} 0 1 0 0,${(-r0).toFixed(2)}Z`;
    }
    const large = a1 - a0 > Math.PI ? 1 : 0;
    if (r0 <= 0.05) return `M0,0L${P(r1, a0)}A${r1},${r1} 0 ${large} 1 ${P(r1, a1)}Z`;
    return `M${P(r1, a0)}A${r1},${r1} 0 ${large} 1 ${P(r1, a1)}L${P(r0, a1)}A${r0},${r0} 0 ${large} 0 ${P(r0, a0)}Z`;
  }

  function renderSunburst() {
    if (!gArcs) return;
    const f = S.focus;
    S.nodes.forEach((n) => {
      const g = n.cur;
      const visible = g.op > 0.01 && g.a1 - g.a0 > 1e-4 && g.r1 - g.r0 > 0.25;
      if (!visible) {
        if (n.el.style.display !== 'none') n.el.style.display = 'none';
        if (n.tel.style.display !== 'none') n.tel.style.display = 'none';
        return;
      }
      n.el.style.display = '';
      n.el.setAttribute('d', arcPath(g.a0, g.a1, g.r0, g.r1));
      const fill = g.c > 0.001 ? mix(n.color, T.sbCenter, g.c) : n.color;
      n.el.setAttribute('fill', fill);
      n.el.setAttribute('fill-opacity', g.op.toFixed(3));
      n.el.style.pointerEvents = g.op > 0.6 ? '' : 'none';
      const isCenter = n === f;
      n.el.classList.toggle('center', isCenter);
      n.el.classList.toggle('is-root', isCenter && !n.parent);
      renderLabel(n, g, fill, isCenter);
    });
  }

  // ── label fitting ──
  function split2(text, size, weight) {
    const words = text.split(/\s+/);
    if (words.length < 2) return null;
    let best = null, bestW = Infinity;
    for (let i = 1; i < words.length; i++) {
      const a = words.slice(0, i).join(' '), b = words.slice(i).join(' ');
      const w = Math.max(textW(a, size, weight), textW(b, size, weight));
      if (w < bestW) { bestW = w; best = [a, b]; }
    }
    return best;
  }
  function wrapLines(text, size, weight, maxW) {
    const words = text.split(/\s+/);
    const lines = [];
    let line = '';
    words.forEach((w) => {
      const t = line ? `${line} ${w}` : w;
      if (textW(t, size, weight) <= maxW || !line) line = t;
      else { lines.push(line); line = w; }
    });
    if (line) lines.push(line);
    return lines;
  }
  function truncate(text, size, weight, maxW) {
    if (textW(text, size, weight) <= maxW) return text;
    for (let k = text.length - 1; k >= 4; k--) {
      const t = `${text.slice(0, k).trimEnd()}…`;
      if (textW(t, size, weight) <= maxW) return t;
    }
    return null;
  }

  function fitRing(text, base, weight, g) {
    const span = g.a1 - g.a0, th = g.r1 - g.r0;
    if (span <= 0.002 || th < 7) return null;
    const rm = (g.r0 + g.r1) / 2;
    const am = span > TAU - 1e-3 ? 0 : (g.a0 + g.a1) / 2;
    const PAD = 6;
    const arcW = span * rm;
    const order = arcW > th * 1.05 ? ['tan', 'rad'] : ['rad', 'tan'];

    const place = (mode, lines, size) => {
      let deg = (am * 180) / Math.PI;
      if (mode === 'rad') { deg -= 90; if (am > Math.PI) deg += 180; }
      else if (am > Math.PI / 2 && am < (3 * Math.PI) / 2) deg += 180;
      return { x: rm * Math.sin(am), y: -rm * Math.cos(am), deg, lines, size, weight };
    };

    // small charts try every way to fit the whole name, then a size smaller, before cutting it short
    const tries = isSmall() ? [[8, false], [7, false], [8, true]].flatMap(([px, cut]) => order.map((o) => [o, cut, px * U])) : order.map((o) => [o, true, MIN_FONT]);
    for (const [mode, cut, minS] of tries) {
      let hLim, lenFor;
      if (mode === 'rad') {
        hLim = span > Math.PI / 2 ? th : span * (g.r0 + PAD) - 2;
        lenFor = () => th - 2 * PAD;
      } else {
        hLim = th - 2 * PAD;
        lenFor = (size, nl) => {
          const half = (nl * size * 1.12) / 2;
          const rin = Math.max(1, rm - half), rout = rm + half;
          const ang = span / 2 - PAD / rin;
          if (ang <= 0) return 0;
          const h1 = ang >= Math.PI / 2 - 0.02 ? Infinity : rin * Math.tan(ang);
          const h2 = Math.sqrt(Math.max(0, (g.r1 - 3) * (g.r1 - 3) - rout * rout));
          return 2 * Math.min(h1, h2);
        };
      }
      let size = Math.round(Math.min(base, hLim * 0.78) * 2) / 2;
      if (size < minS) continue;
      if (textW(text, size, weight) <= lenFor(size, 1)) return place(mode, [text], size);
      if (hLim >= size * 2.3) {
        const two = split2(text, size, weight);
        if (two && Math.max(textW(two[0], size, weight), textW(two[1], size, weight)) <= lenFor(size, 2)) return place(mode, two, size);
      }
      for (let s = size - 0.5; s >= (isSmall() ? minS : Math.max(minS, base * 0.8)); s -= 0.5) {
        if (textW(text, s, weight) <= lenFor(s, 1)) return place(mode, [text], s);
        if (!isSmall() || hLim < s * 2.2) continue;
        const two = split2(text, s, weight);
        if (two && Math.max(textW(two[0], s, weight), textW(two[1], s, weight)) <= lenFor(s, 2)) return place(mode, two, s);
      }
      if (!cut) continue;
      const t = truncate(text, size, weight, lenFor(size, 1));
      if (t) return place(mode, [t], size);
    }
    return null;
  }

  function centerInfo(n) {
    const tasks = n.benches.filter(inSuite).length;
    if (n.kind === 'root') return { name: (S.suiteKeys.length ? titleCase(S.suite) : 'PigMark'), big: String(tasks), small: 'TASKS' };
    if (n.kind === 'bench') {
      const k = n.children.length;
      const reg = n.b.task_type === 'regression';
      return { name: n.name, big: reg ? '∿' : String(k), small: reg ? 'REGRESSION' : (k === 1 ? 'CLASS' : 'CLASSES') };
    }
    return { name: n.name, big: String(tasks), small: tasks === 1 ? 'TASK' : 'TASKS' };
  }

  function renderLabel(n, g, fill, isCenter) {
    const t = n.tel;
    let key, html, transform, cls;
    const centerish = g.a1 - g.a0 > TAU - 1e-3 && g.r0 < 0.5;
    if ((isCenter && g.c > 0.85) || (!isCenter && centerish && g.c > 0.5)) {
      const r = g.r1;
      if (r < 40) { t.style.display = 'none'; return; }
      const info = centerInfo(n);
      const maxW = r * 1.32;
      const nsMin = Math.max(9, isSmall() ? 8.5 * U : 0);
      let ns = isSmall() ? 10.5 * U : 14;
      let lines = wrapLines(info.name, ns, 620, maxW);
      while ((lines.length > 2 || lines.some((l) => textW(l, ns, 620) > maxW)) && ns > nsMin) { ns -= 1; lines = wrapLines(info.name, ns, 620, maxW); }
      if (lines.length > 2) lines = [lines[0], truncate(lines.slice(1).join(' '), ns, 620, maxW) || ''];
      lines = lines.map((l) => (textW(l, ns, 620) > maxW ? truncate(l, ns, 620, maxW) || l : l));
      const big = Math.min(58, r * 0.46);
      const smallS = Math.max(10, isSmall() ? 8 * U : 0);
      const gap = 6;
      const hTot = lines.length * ns * 1.15 + gap + big + gap * 0.6 + smallS;
      let y = -hTot / 2;
      const parts = [];
      lines.forEach((l) => { parts.push(`<tspan class="c-name" x="0" y="${(y + ns * 0.575).toFixed(1)}" font-size="${ns}">${esc(l)}</tspan>`); y += ns * 1.15; });
      y += gap;
      parts.push(`<tspan class="c-big" x="0" y="${(y + big * 0.5).toFixed(1)}" font-size="${big.toFixed(1)}">${esc(info.big)}</tspan>`);
      y += big + gap * 0.6;
      parts.push(`<tspan class="c-small" x="0" y="${(y + smallS * 0.5).toFixed(1)}" font-size="${smallS}">${esc(info.small)}</tspan>`);
      html = parts.join('');
      key = `c|${html}`;
      transform = '';
      cls = 'lbl lbl-center';
    } else {
      const k = n.depth - S.focus.depth;
      const base = (k <= 1 ? (isSmall() ? 10.5 * U : 12) : (isSmall() ? 9 * U : 11));
      const weight = k <= 1 ? 640 : 560;
      const fit = fitRing(n.name, base, weight, g);
      if (!fit) { t.style.display = 'none'; return; }
      const lh = fit.size * 1.12;
      html = fit.lines.map((l, i) => `<tspan x="0" y="${((i - (fit.lines.length - 1) / 2) * lh).toFixed(1)}">${esc(l)}</tspan>`).join('');
      key = `r|${fit.size}|${weight}|${html}`;
      transform = `translate(${fit.x.toFixed(2)},${fit.y.toFixed(2)}) rotate(${fit.deg.toFixed(2)})`;
      cls = 'lbl lbl-ring';
      if (t.getAttribute('font-size') !== String(fit.size)) t.setAttribute('font-size', String(fit.size));
      t.setAttribute('font-weight', String(weight));
    }
    t.style.display = '';
    if (n.tkey !== key) {
      t.innerHTML = html;
      n.tkey = key;
      t.setAttribute('class', cls);
    }
    if (transform) t.setAttribute('transform', transform); else t.removeAttribute('transform');
    t.setAttribute('fill', isCenter ? T.ink : labelColor(fill));
    t.setAttribute('opacity', clamp(g.op * 1.15 - 0.15, 0, 1).toFixed(3));
    t.classList.toggle('dim', n.el.classList.contains('dim'));
  }

  // ── interaction ──
  function onArcClick(n) {
    hideTip();
    if (n === S.focus) {
      if (n.parent) zoomTo(n.parent);
      return;
    }
    if (n.kind === 'class') {
      const bn = n.parent;
      if (S.focus !== bn) zoomTo(bn);
      openTask(bn.b.id, { hash: true });
      return;
    }
    zoomTo(n);
    if (n.kind === 'bench') openTask(n.b.id, { hash: true });
  }

  function zoomTo(n, instant) {
    if (!n) return;
    S.focus = n;
    setHover(null);
    applyTargets(instant);
    updateAtlasChrome();
  }

  function setHover(n) {
    if (S.hover === n) return;
    S.hover = n;
    const h = n && n !== S.focus ? n : null;
    S.nodes.forEach((m) => {
      const on = !h || m === h || isAncestor(h, m) || isAncestor(m, h) || m === S.focus;
      m.el.classList.toggle('dim', !on);
      m.el.classList.toggle('hover', m === h);
      m.tel.classList.toggle('dim', !on);
    });
    document.querySelectorAll('#focus-list .fl-btn').forEach((b) => b.classList.toggle('hl', !!h && b.dataset.key === h.key));
    if (!n) hideTip();
    else showTip(n);
  }

  function aggregate(n) {
    const bs = n.benches.filter(inSuite);
    const chs = bs.map((b) => +b.channels || 0);
    return {
      ids: bs.map((b) => b.id),
      tasks: bs.length,
      hours: bs.reduce((s, b) => s + (+b.approx_hours || 0), 0),
      subjects: bs.reduce((s, b) => s + (+b.subjects || 0), 0),
      chMin: chs.length ? Math.min(...chs) : 0,
      chMax: chs.length ? Math.max(...chs) : 0,
      real: bs.filter((b) => b.data_origin === 'real' || b.waveform_is_real).length,
    };
  }
  const chRange = (a) => (a.tasks ? (a.chMin === a.chMax ? String(a.chMin) : `${a.chMin}–${a.chMax}`) : '—');
  const KIND_LABEL = { root: 'Suite', field: 'Field', sub: 'Sub-domain', bench: 'Benchmark', class: 'Class' };

  function showTip(n) {
    let html;
    const sw = n.kind === 'root' ? T.ink : fieldColor(n.field);
    if (n.kind === 'class') {
      html = `<div class="t-k">Class · ${esc(n.b.short_name)}</div><div class="t-n"><i style="background:${sw}"></i>${esc(n.name)}</div><div class="t-h">${CLICK} to see examples</div>`;
    } else if (n.kind === 'bench') {
      const b = n.b;
      const real = b.data_origin === 'real';
      const st = subsetR2([b.id]);
      html = `<div class="t-k">${esc(b.subdomain)}</div><div class="t-n"><i style="background:${sw}"></i>${esc(b.short_name)}</div>
        <div class="t-g"><span>channels</span><span>${esc(b.channels)}</span><span>hours</span><span>${esc(fmtFull(+b.approx_hours || 0))}</span><span>subjects</span><span>${esc(fmtFull(+b.subjects || 0))}</span><span>window</span><span>${esc(b.horizon_label || '')}</span>${st && st.r2 != null ? `<span>R² vs full</span><span>${fmtR2(st.r2)}</span>` : ''}<span>signal</span><span class="${real ? 'c-real' : 'c-synth'}">${real ? 'real excerpt' : 'synthetic'}</span></div>
        <div class="t-h">${CLICK} to ${n === S.focus ? 'zoom out' : 'zoom · see examples'}</div>`;
    } else {
      const a = aggregate(n);
      const st = subsetR2(a.ids);
      const share = S.focus && S.focus.value ? Math.round((100 * n.value) / S.focus.value) : 100;
      html = `<div class="t-k">${KIND_LABEL[n.kind]}</div><div class="t-n"><i style="background:${sw}"></i>${esc(n.kind === 'root' ? 'PigMark' : n.name)}</div>
        <div class="t-g"><span>tasks</span><span>${a.tasks}</span><span>hours</span><span>${esc(fmtFull(a.hours))}</span><span>subjects</span><span>${esc(fmtFull(a.subjects))}</span><span>channels</span><span>${chRange(a)}</span>${st && st.r2 != null ? `<span>R² vs full</span><span>${fmtR2(st.r2)}</span>` : ''}${n !== S.focus ? `<span>area</span><span>${share}%</span>` : ''}</div>
        <div class="t-h">${CLICK} ${n === S.focus ? (n.parent ? 'to zoom out' : 'a slice to zoom in') : 'to zoom in'}</div>`;
    }
    tip.innerHTML = html;
    tip.hidden = false;
  }
  function moveTip(e) {
    if (tip.hidden) return;
    const r = stage.getBoundingClientRect();
    let x = e.clientX - r.left, y = e.clientY - r.top;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    x = clamp(x, w / 2 + 4, r.width - w / 2 - 4);
    if (y - h - 16 < 0) y = y + h + 32;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }
  function hideTip() { if (tip) tip.hidden = true; }

  // ── toolbar, crumbs, focus panel ──
  function buildToolbar() {
    const pills = $('suite-pills');
    pills.innerHTML = S.suiteKeys.map((k) => `<button type="button" role="radio" data-suite="${esc(k)}" aria-checked="${k === S.suite}"${SUITE_ABOUT[k] ? ` data-tip="${esc(SUITE_ABOUT[k])}"` : ''}>${esc(titleCase(k))}<span class="n">${(S.suites[k] || []).length}</span></button>`).join('');
    pills.addEventListener('click', (e) => {
      const b = e.target.closest('button[data-suite]');
      if (b) setSuite(b.dataset.suite);
    });
    dropdown($('area-select'));
    $('area-select').addEventListener('change', (e) => {
      S.area = e.target.value;
      computeLayout();
      applyTargets(false);
      updateAtlasChrome();
    });
  }

  function setSuite(k, instant) {
    if (!S.suites[k]) return;
    S.suite = k;
    document.querySelectorAll('#suite-pills button').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.suite === k)));
    computeLayout();
    let f = S.focus || S.root;
    while (f.parent && f.value <= 0) f = f.parent;
    S.focus = f;
    applyTargets(instant);
    updateAtlasChrome();
  }

  function animateNumber(el, to, fmt, continuous = false) {
    const from = el._v == null ? (continuous ? to : 0) : el._v;
    el._v = to;
    el.title = continuous ? fmt(to) : fmtFull(to);
    if (REDUCED || from === to) { cancelAnimationFrame(el._raf); clearTimeout(el._to); el.textContent = fmt(to); return; }
    const t0 = performance.now();
    const dur = 600;
    cancelAnimationFrame(el._raf);
    const step = (now) => {
      const t = Math.min(1, (now - t0) / dur);
      const v = lerp(from, to, ease(t));
      el.textContent = fmt(t < 1 ? (!continuous && to % 1 === 0 ? Math.round(v) : v) : to);
      if (t < 1) el._raf = requestAnimationFrame(step);
    };
    el._raf = requestAnimationFrame(step);
    clearTimeout(el._to);
    el._to = setTimeout(() => { cancelAnimationFrame(el._raf); el.textContent = fmt(to); }, dur + 150);
  }

  function updateAtlasChrome() {
    const f = S.focus;
    // suite note
    const ids = S.suites[S.suite] || [];
    const fieldsIn = uniq(S.benches.filter((b) => ids.includes(b.id)).map((b) => b.field)).length;
    const suiteSt = subsetR2(ids);
    const suiteR2Bit = suiteSt && suiteSt.r2 != null && suiteSt.kOut > 0 ? ` · R² ${fmtR2(suiteSt.r2)} vs. full` : '';
    $('suite-note').innerHTML = `<b>${esc(titleCase(S.suite))}</b> · ${plural(ids.length, 'task')} · ${plural(fieldsIn, 'field')} · ${esc(SUITE_NOTE[S.suite] || '')}${esc(suiteR2Bit)}`;

    // crumbs
    const chain = [];
    for (let p = f; p; p = p.parent) chain.unshift(p);
    $('crumbs').innerHTML = chain.map((n, i) => {
      const last = i === chain.length - 1;
      const sw = n.kind === 'root' ? '' : `<i class="sw" style="background:${fieldVar(n.field)}"></i>`;
      return `${i ? '<span class="sep" aria-hidden="true">→</span>' : ''}<button type="button" data-key="${esc(n.key)}"${last ? ' aria-current="true"' : ''}>${sw}${esc(n.kind === 'root' ? 'PigMark' : n.name)}</button>`;
    }).join('');
    $('crumbs').onclick = (e) => {
      const b = e.target.closest('button[data-key]');
      if (!b || b.getAttribute('aria-current')) return;
      const n = S.nodes.find((x) => x.key === b.dataset.key);
      if (n) zoomTo(n);
    };

    // focus panel
    const color = f.kind === 'root' ? 'var(--ink)' : fieldVar(f.field);
    $('focus').style.setProperty('--fc', color);
    $('focus-kicker').textContent = f.kind === 'root' ? `Suite · ${titleCase(S.suite)}`
      : f.kind === 'field' ? 'Field'
        : f.kind === 'sub' ? `Sub-domain · ${f.field}`
          : `Benchmark · ${f.b.subdomain}`;
    $('focus-dot').style.background = color;
    $('focus-title').textContent = f.kind === 'root' ? 'PigMark' : f.kind === 'bench' ? f.b.name : f.name;

    const kids = f.children.filter((c) => c.value > 0);
    let summary = '';
    if (f.kind === 'root') summary = esc(SUITE_ABOUT[S.suite] || '');
    else if (f.kind === 'field' || f.kind === 'sub') summary = `<span class="b-x">${kids.map((c) => esc(c.name)).join(' · ')}</span>`;
    else summary = esc(f.b.what_models_look_for || f.b.what_it_measures || f.b.paradigm || '');
    $('focus-summary').innerHTML = summary;

    const act = $('focus-actions');
    if (f.kind === 'bench') {
      const real = f.b.data_origin === 'real';
      act.innerHTML = `<button type="button" class="link-down" id="focus-inspect">See examples ↓</button>
        <a class="link-arrow" href="${docUrl(f.b.id)}" target="_blank" rel="noopener">Task card</a>
        <span class="tag ${real ? 'real' : 'synth'}">${real ? 'REAL EXCERPT' : 'SYNTHETIC'}</span>`;
      $('focus-inspect').addEventListener('click', () => { openTask(f.b.id, { hash: true, scroll: true }); });
    } else {
      act.innerHTML = f.parent ? `<button type="button" class="link-down" id="focus-up">← ${esc(f.parent.kind === 'root' ? 'PigMark' : f.parent.name)}</button>` : `<span class="hint">${CLICK} any slice to zoom in.</span>`;
      const up = $('focus-up');
      if (up) up.addEventListener('click', () => zoomTo(f.parent));
    }

    const a = aggregate(f);
    animateNumber($('kpi-tasks'), a.tasks, fmtNum);
    animateNumber($('kpi-datasets'), a.tasks, fmtNum);
    animateNumber($('kpi-hours'), a.hours, fmtNum);
    animateNumber($('kpi-subjects'), a.subjects, fmtNum);
    const chEl = $('kpi-channels');
    chEl.textContent = chRange(a);
    chEl.title = `${chRange(a)} channels`;
    const r2St = subsetR2(a.ids);
    const r2El = $('kpi-r2');
    const r2Box = $('kpi-r2-box');
    const focusLabel = f.kind === 'root' ? `${titleCase(S.suite)} suite` : (f.kind === 'bench' ? f.b.short_name : `${titleCase(S.suite)} › ${f.name}`);
    if (r2El) {
      if (r2St && r2St.r2 != null) animateNumber(r2El, r2St.r2, fmtR2, true);
      else { r2El._v = null; r2El.textContent = '—'; }
      r2El.removeAttribute('title');
    }
    if (r2Box) r2Box.dataset.tip = r2Tip(r2St, focusLabel);

    // list
    const list = $('focus-list');
    const head = $('focus-list-head');
    if (f.kind === 'bench') {
      head.textContent = 'Protocol';
      const b = f.b;
      const cls = (b.classes || []).map((c) => `<span>${esc(c)}</span>`).join('');
      const rows = [
        ['Paradigm', esc(b.paradigm)],
        ['Classes', `<div class="cls">${cls}</div>`],
        ['Window', esc(b.horizon_label)],
        ['Channels', `${esc(b.channels)} · ${esc(b.montage)}`],
        ['Rate', `${esc(b.sfreq_hz || b.sfreq)} Hz`],
        ['Protocol', esc((b.protocols || [b.protocol]).join(' · '))],
        ['Metric', esc(b.primary_metric)],
        ...(r2St && r2St.r2 != null ? [['R² vs full', `${fmtR2(r2St.r2)} · r = ${r2St.r.toFixed(2)}${r2St.r2Out != null ? ` (other ${r2St.kOut}: R² ${fmtR2(r2St.r2Out)})` : ''}`]] : []),
        ['License', `${esc(b.license)} · ${esc(b.access)}`],
        ['Suites', esc((b.suites || []).map(titleCase).join(' · '))],
      ];
      list.innerHTML = `<li class="facts-li"><dl class="facts">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl></li>`;
    } else {
      head.textContent = f.kind === 'root' ? 'Fields' : f.kind === 'field' ? 'Sub-domains' : 'Benchmarks';
      const max = Math.max(...kids.map((c) => c.value), 1);
      list.innerHTML = kids.map((c) => {
        const ca = aggregate(c);
        const cst = subsetR2(ca.ids);
        const r2Sub = cst && cst.r2 != null ? ` · R² ${fmtR2(cst.r2)}` : '';
        const sub = (c.kind === 'bench' ? `${esc(c.b.channels)} ch` : plural(ca.tasks, 'task')) + r2Sub;
        const val = S.area === 'count' ? `${Math.round((100 * c.value) / (f.value || 1))}%` : `${fmtNum(c.value)} ${AREA_UNIT[S.area]}`;
        return `<li><button type="button" class="fl-btn" data-key="${esc(c.key)}">
          <i class="sw" style="background:color-mix(in srgb, ${fieldVar(c.field)} ${100 * (RAMP[c.depth] || 0.5)}%, var(--sb-mix))"></i>
          <span class="nm">${esc(c.kind === 'bench' ? c.b.short_name : c.name)}<small>${sub}</small></span>
          <span class="bar"><i style="width:${((100 * c.value) / max).toFixed(1)}%;background:${fieldVar(c.field)}"></i></span>
          <span class="val">${esc(val)}</span></button></li>`;
      }).join('');
    }
    list.onclick = (e) => {
      const b = e.target.closest('.fl-btn');
      if (!b) return;
      const n = S.nodes.find((x) => x.key === b.dataset.key);
      if (!n) return;
      zoomTo(n);
      if (n.kind === 'bench') openTask(n.b.id, { hash: true });
    };
    list.onmouseover = (e) => {
      const b = e.target.closest('.fl-btn');
      const n = b ? S.nodes.find((x) => x.key === b.dataset.key) : null;
      if (n && n !== S.hover) { setHover(n); hideTip(); }
    };
    list.onmouseleave = () => setHover(null);
  }

  // ═════════════════════════ WAVEFORM EXPLORER ═════════════════════════
  function buildExplorerChrome() {
    // task switcher: every task by name, one row per field
    const strip = $('task-strip');
    const fields = uniq(S.order.map((id) => S.byId.get(id).field));
    strip.innerHTML = fields.map((f) => `<div class="tg" role="group" aria-label="${esc(f)}" style="--c:${fieldVar(f)};--ct:${fieldTextVar(f)}">
      <span class="tg-h"><i></i>${esc(f)}</span>
      <div class="tg-b">${S.order.filter((id) => S.byId.get(id).field === f).map((id) => `<button type="button" role="option" data-id="${esc(id)}" aria-selected="false">${esc(S.byId.get(id).short_name)}</button>`).join('')}</div></div>`).join('');
    strip.addEventListener('click', (e) => {
      const b = e.target.closest('button[data-id]');
      if (b) openTask(b.dataset.id, { hash: true, sync: true });
    });
    // phones get one grouped dropdown in place of the list
    const pick = $('task-pick');
    pick.innerHTML = fields.map((f) => `<optgroup label="${esc(f)}" style="--c:${fieldVar(f)}">${S.order.filter((id) => S.byId.get(id).field === f).map((id) => `<option value="${esc(id)}">${esc(S.byId.get(id).name)}</option>`).join('')}</optgroup>`).join('');
    dropdown(pick);
    pick.addEventListener('change', () => openTask(pick.value, { hash: true, sync: true }));
    $('task-prev').addEventListener('click', () => stepTask(-1));
    $('task-next').addEventListener('click', () => stepTask(1));

    // gain
    const gain = $('wf-gain');
    gain.innerHTML = GAINS.map((g) => `<button type="button" role="radio" data-g="${g}" aria-checked="${g === S.gain}">×${g}</button>`).join('');
    gain.addEventListener('click', (e) => {
      const b = e.target.closest('button[data-g]');
      if (!b) return;
      S.gain = +b.dataset.g;
      gain.querySelectorAll('button').forEach((x) => x.setAttribute('aria-checked', String(+x.dataset.g === S.gain)));
      requestDraw();
    });

    // examples
    $('wf-examples').addEventListener('click', (e) => {
      const b = e.target.closest('button[data-ex]');
      if (b) setExample(+b.dataset.ex);
    });

    // annotation cards hover
    const ann = $('wf-annots');
    ann.addEventListener('mouseover', (e) => {
      const li = e.target.closest('.annot');
      setHl(li ? +li.dataset.i : -1);
    });
    ann.addEventListener('mouseleave', () => setHl(-1));

    // canvas hover
    const cv = $('wf-canvas');
    const scrub = (el, set, clear) => {
      const at = (e) => {
        const r = el.getBoundingClientRect();
        set({ x: e.clientX - r.left, y: e.clientY - r.top, touch: e.pointerType === 'touch' });
        requestDraw();
      };
      const off = () => { clear(); requestDraw(); };
      el.addEventListener('pointerdown', at);
      el.addEventListener('pointermove', at);
      el.addEventListener('pointercancel', off);
      el.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') off(); });
      document.addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch' && e.target !== el) off(); });
    };
    scrub(cv, (p) => { S.hoverPt = p; }, () => {
      if (!S.hoverPt) return;
      S.hoverPt = null; $('wf-readout').hidden = true; setHl(-1);
    });
    const pc = $('psd-canvas');
    scrub(pc, (p) => { S.psdHover = p; }, () => { S.psdHover = null; $('psd-readout').hidden = true; });
  }

  function stepTask(d) {
    const i = S.order.indexOf(S.task);
    openTask(S.order[(i + d + S.order.length) % S.order.length], { hash: true, sync: true });
  }

  function syncAtlasTo(id, instant) {
    const b = S.byId.get(id);
    if (!b) return;
    if (!inSuite(b)) setSuite(S.suites.full ? 'full' : S.suiteKeys.find((k) => S.suites[k].includes(id)), true);
    const n = S.nodes.find((x) => x.kind === 'bench' && x.b.id === id);
    if (n && S.focus !== n) zoomTo(n, instant);
  }

  async function openTask(id, opts = {}) {
    const b = S.byId.get(id);
    if (!b) return;
    if (opts.sync) keepPut($('signals'), () => syncAtlasTo(id, opts.instant));
    if (opts.sync || opts.hash) { S.picked = id; markPickedRow(); }
    if (opts.hash) setHash(`#task/${id}`);
    if (opts.scroll) scrollToId('signals', opts.instant);
    if (S.task === id && S.wf) return;
    S.task = id;
    S.example = 0;
    S.hl = -1;
    renderTaskHeader(b, null);
    markActiveTask(id);

    const token = ++S.wfToken;
    let wf = S.wfCache.get(id);
    if (!wf) {
      $('wf-loading-text').textContent = `Loading ${b.short_name}`;
      $('wf-loading').hidden = false;
      try {
        const res = await fetch(b.waveform_file ? `./${b.waveform_file.replace(/^\.?\//, '')}` : `./data/waveforms/${id}.json`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        wf = normalizeWf(await res.json(), b);
        S.wfCache.set(id, wf);
      } catch (err) {
        if (token !== S.wfToken) return;
        $('wf-loading-text').textContent = `Could not load waveform for ${b.short_name}`;
        $('wf-loading').querySelector('.spinner').style.display = 'none';
        return;
      }
    }
    if (token !== S.wfToken) return;
    $('wf-loading').hidden = true;
    $('wf-loading').querySelector('.spinner').style.display = '';
    S.wf = wf;
    renderTaskHeader(b, wf);
    renderExamplePills();
    setExample(0, true);
  }

  function normalizeWf(raw, b) {
    const sf = +raw.sfreq_display_hz || +raw.sfreq || 100;
    const examples = (raw.examples || []).map((ex) => {
      const sig = (ex.signals || []).map((s) => (s || []).map(Number));
      const means = sig.map((s) => (s.length ? s.reduce((a, v) => a + v, 0) / s.length : 0));
      const t0 = (a) => +(a.t_start_s != null ? a.t_start_s : a.start_s) || 0;
      const annotations = (ex.annotations || []).slice().sort((x, y) => t0(x) - t0(y)); // the notes follow the trace, left to right
      return Object.assign({}, ex, { signals: sig, means, annotations });
    });
    const N = Math.max(1, ...examples.flatMap((e) => e.signals.map((s) => s.length)));
    // task-level robust amplitude (98th percentile of |x - mean|)
    const dev = [];
    examples.forEach((e) => e.signals.forEach((s, i) => s.forEach((v) => dev.push(Math.abs(v - e.means[i])))));
    dev.sort((x, y) => x - y);
    const amp = dev.length ? dev[Math.floor(dev.length * 0.98)] || dev[dev.length - 1] : 50;
    return {
      raw,
      id: raw.task_id || b.id,
      channels: raw.channels || [],
      sf,
      dur: +raw.duration_s || +raw.duration_sec || N / sf,
      units: raw.units === 'uV' ? 'µV' : raw.units || 'µV',
      real: raw.is_real_data === true || raw.data_origin === 'real',
      license: raw.license || b.license || '',
      note: raw.provenance_note || raw.origin_note || '',
      attribution: raw.attribution || b.citation || '',
      sigs: raw.target_signatures || b.target_signatures || [],
      examples,
      amp: Math.max(amp, 1),
    };
  }

  function renderTaskHeader(b, wf) {
    const fc = fieldVar(b.field);
    $('signals').style.setProperty('--fc', fc);
    $('wf-kicker').innerHTML = `<i style="background:${fc}"></i>${esc(b.field)} · ${esc(b.subdomain)}`;
    $('wf-title').textContent = b.name;
    const chips = [
      `${b.channels} ch`, b.montage, b.horizon_label, `${b.sfreq_hz || b.sfreq} Hz`,
      b.task_type === 'regression' ? 'regression' : `${b.n_classes || (b.classes || []).length} classes`,
      b.primary_metric,
      +b.approx_hours ? `${fmtFull(+b.approx_hours)} h` : '', +b.subjects ? `${fmtFull(+b.subjects)} subjects` : '',
    ].filter(Boolean);
    $('wf-meta').innerHTML = chips.map((c) => `<span>${esc(c)}</span>`).join('');
    const real = wf ? wf.real : b.data_origin === 'real';
    const lic = wf ? wf.license : b.license;
    const badge = $('wf-badge');
    badge.className = `badge ${real ? 'real' : 'synth'}`;
    badge.innerHTML = real ? `<span><b>REAL EXCERPT</b><span class="b-x"> · train split</span> · ${esc(lic)}</span>` : `<span><b>SYNTHETIC ILLUSTRATION</b> · ${esc(lic)}</span>`;
    badge.title = (wf && wf.note) || b.origin_note || '';
    const doc = $('wf-doc');
    doc.href = docUrl(b.id);
    doc.innerHTML = `Task card<span class="b-x"> · ${esc(b.id)}</span>`;
    $('wf-sigs').innerHTML = ((wf && wf.sigs) || b.target_signatures || []).map((s) => `<li>${esc(s)}</li>`).join('');
    const src = b.source_url ? `<a href="${esc(b.source_url)}" target="_blank" rel="noopener">${esc(b.source || 'Source')}</a>` : esc(b.source || '');
    $('wf-attrib').innerHTML = `${src}${src ? ' · ' : ''}${esc((wf && wf.note) || b.origin_note || '')}`;
    if (!wf) {
      $('wf-examples').innerHTML = '';
      $('wf-annots').innerHTML = '';
      $('psd-note').innerHTML = '';
      $('psd-src').textContent = '';
    }
  }

  function markActiveTask(id) {
    document.querySelectorAll('#task-strip button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.id === id)));
    $('task-pick').value = id;
    syncDropdown($('task-pick'));
  }

  const shortLabel = (l) => String(l || '').split(/\s[—–-]\s|\s\(/)[0];
  function renderExamplePills() {
    const wf = S.wf;
    $('wf-examples').innerHTML = wf.examples.map((ex, i) => `<button type="button" role="tab" data-ex="${i}" aria-selected="${i === S.example}" title="${esc(ex.label)}"><span class="k">${String(i + 1).padStart(2, '0')}</span><span>${esc(shortLabel(ex.label) || ex.class_name || `Example ${i + 1}`)}</span></button>`).join('');
  }

  // every annotation uses the task's own field pigment; annotations differ by texture (j % 3)
  function annotColor() { return fieldColor(S.byId.get(S.task).field); }
  function annotTextColor() { return fieldTextColor(S.byId.get(S.task).field); }
  const RULE_DASH = [[], [4, 3], [1, 2]];
  const hatchCache = new Map();
  function hatch(ctx, color, al) {
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const key = `${color}|${al}|${dpr}`;
    let pat = hatchCache.get(key);
    if (!pat) {
      const c = document.createElement('canvas');
      const n = Math.round(6 * dpr);
      c.width = n; c.height = n;
      const x = c.getContext('2d');
      x.strokeStyle = alpha(color, al);
      x.lineWidth = dpr;
      x.beginPath();
      x.moveTo(-1, n + 1); x.lineTo(n + 1, -1);
      x.moveTo(-1, 1); x.lineTo(1, -1);
      x.moveTo(n - 1, n + 1); x.lineTo(n + 1, n - 1);
      x.stroke();
      pat = { c, dpr };
      hatchCache.set(key, pat);
    }
    const p = ctx.createPattern(pat.c, 'repeat');
    if (p && p.setTransform && window.DOMMatrix) p.setTransform(new DOMMatrix().scale(1 / pat.dpr));
    return p;
  }

  function setExample(i, fresh) {
    const wf = S.wf;
    if (!wf || !wf.examples.length) return;
    S.example = clamp(i, 0, wf.examples.length - 1);
    S.hl = -1;
    document.querySelectorAll('#wf-examples button').forEach((b) => b.setAttribute('aria-selected', String(+b.dataset.ex === S.example)));
    const ex = wf.examples[S.example];
    const anns = ex.annotations || [];
    $('wf-annots').innerHTML = anns.map((a, j) => {
      const t0 = +(a.t_start_s != null ? a.t_start_s : a.start_s), t1 = +(a.t_end_s != null ? a.t_end_s : a.end_s);
      return `<li class="annot" data-i="${j}" style="--c:${fieldVar(S.byId.get(S.task).field)};--ct:${fieldTextVar(S.byId.get(S.task).field)}">
        <div class="annot-h">${anns.length > 1 ? `<i class="annot-k s${j % 3}"></i>` : ''}${esc(a.title || a.label || '')}</div>
        <p class="annot-d">${esc(a.detail || a.note || '')}</p>
        <div class="annot-m">${esc((a.channels || []).join(' · '))} · ${t0.toFixed(2)}–${t1.toFixed(2)} s</div></li>`;
    }).join('');
    S.psd = buildPsd(wf, ex);
    const hl = ex.psd_highlight;
    $('psd-src').textContent = S.psd.src;
    $('psd-note').innerHTML = hl ? `<b>${esc(hl.label || '')}</b>${hl.note ? ` · ${esc(hl.note)}` : ''}` : (S.psd.note || '');
    startDrawIn();
  }

  function setHl(j) {
    if (S.hl === j) return;
    S.hl = j;
    document.querySelectorAll('#wf-annots .annot').forEach((li) => li.classList.toggle('hl', +li.dataset.i === j));
    requestDraw();
  }

  // ── PSD ──
  function buildPsd(wf, ex) {
    if (ex.psd && Array.isArray(ex.psd.freqs) && Array.isArray(ex.psd.power_db) && ex.psd.freqs.length > 2) {
      return { f: ex.psd.freqs.map(Number), db: ex.psd.power_db.map(Number), src: 'from data file' };
    }
    // compute: Hann-windowed DFT averaged over annotated channels (or all)
    const anns = ex.annotations || [];
    const want = uniq(anns.flatMap((a) => a.channels || []).map((c) => String(c).toUpperCase()));
    let idx = wf.channels.map((c, i) => (want.includes(String(c).toUpperCase()) ? i : -1)).filter((i) => i >= 0);
    if (!idx.length) idx = wf.channels.map((c, i) => i);
    const sf = wf.sf;
    const N = Math.min(...idx.map((i) => (ex.signals[i] || []).length));
    if (!N || N < 8) return { f: [], db: [], src: '' };
    let Np = 1;
    while (Np < N * 4 && Np < 4096) Np *= 2;
    const w = new Float64Array(N);
    let wss = 0;
    for (let n = 0; n < N; n++) { w[n] = 0.5 - 0.5 * Math.cos((TAU * n) / (N - 1)); wss += w[n] * w[n]; }
    const df = sf / Np;
    const fmax = Math.min(45, sf / 2);
    const f = [], db = [];
    for (let k = 1; k * df <= fmax; k++) {
      const fr = k * df;
      if (fr < 0.5) continue;
      let p = 0;
      const ang = (TAU * k) / Np;
      idx.forEach((ci) => {
        const s = ex.signals[ci];
        const m = ex.means[ci];
        let re = 0, im = 0;
        for (let n = 0; n < N; n++) {
          const v = (s[n] - m) * w[n];
          re += v * Math.cos(ang * n);
          im -= v * Math.sin(ang * n);
        }
        p += (2 * (re * re + im * im)) / (sf * wss);
      });
      f.push(fr);
      db.push(10 * Math.log10(p / idx.length + 1e-12));
    }
    return { f, db, src: `computed · Hann DFT · ${idx.map((i) => wf.channels[i]).join(', ')}`, note: 'Spectrum computed in the browser from the trace above.' };
  }

  // ── draw scheduling ──
  let drawQueued = false;
  function requestDraw() {
    if (drawQueued) return;
    drawQueued = true;
    requestAnimationFrame(() => {
      drawQueued = false;
      drawTrace();
      drawPsd();
    });
  }
  function startDrawIn() {
    cancelAnimationFrame(S.draw.raf);
    if (REDUCED) { S.draw.prog = 1; requestDraw(); return; }
    S.draw.prog = 0;
    S.draw.start = performance.now();
    const dur = 900;
    const step = (now) => {
      const t = Math.min(1, (now - S.draw.start) / dur);
      S.draw.prog = 1 - Math.pow(1 - t, 2);
      drawTrace();
      if (t < 1) S.draw.raf = requestAnimationFrame(step);
      else { S.draw.prog = 1; drawTrace(); }
    };
    drawTrace(); // sets the row's height, which the spectrum fills
    drawPsd();
    S.draw.raf = requestAnimationFrame(step);
    clearTimeout(S.draw.to);
    S.draw.to = setTimeout(() => {
      if (S.draw.prog < 1) { cancelAnimationFrame(S.draw.raf); S.draw.prog = 1; drawTrace(); }
    }, dur + 200);
  }

  function setupCanvas(cv, W, H) {
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const pw = Math.round(W * dpr), ph = Math.round(H * dpr);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
    if (cv.style.height !== `${H}px`) cv.style.height = `${H}px`;
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    return ctx;
  }
  function niceTimeStep(dur) {
    const cands = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5];
    for (const c of cands) if (dur / c <= 10) return c;
    return 10;
  }
  const MINOR_DIV = { 0.05: 5, 0.1: 5, 0.2: 4, 0.25: 5, 0.5: 5, 1: 5, 2: 4, 5: 5, 10: 5 };
  function niceNum(x) {
    const p = Math.pow(10, Math.floor(Math.log10(x)));
    const m = x / p;
    const s = m < 1.5 ? 1 : m < 2.25 ? 2 : m < 3.5 ? 2.5 : m < 7.5 ? 5 : 10;
    return s * p;
  }
  const fmtT = (t) => (Math.abs(t - Math.round(t)) < 1e-6 ? String(Math.round(t)) : t.toFixed(t * 100 % 10 === 0 ? 1 : 2).replace(/0+$/, '').replace(/\.$/, ''));

  // ── annotation names: each starts over its region, and drops to a second row only when two would collide
  const TAG_H = 19, TAG_SW = 17;
  const TAG_FONT = () => `600 12.5px ${T.ui}`;
  function layoutTags(ctx, annotations, xOf, l, r) {
    ctx.font = TAG_FONT();
    const ends = [], sw = annotations.length > 1 ? TAG_SW : 0;
    const tags = annotations.map((a, j) => ({ j, sw, t0: +(a.t_start_s != null ? a.t_start_s : a.start_s) || 0, w: sw + ctx.measureText(a.title || a.label || '').width }))
      .sort((a, b) => a.t0 - b.t0 || a.j - b.j)
      .map((g) => {
        const x = Math.max(l, Math.min(xOf(g.t0), r - g.w));
        let row = ends.findIndex((e) => e + 14 <= x);
        if (row < 0) row = ends.length;
        ends[row] = x + g.w;
        return { ...g, x, row };
      });
    return { tags, rows: ends.length };
  }
  const tagAt = (p) => (p && S.tags || []).find((g) => p.x >= g.x - 5 && p.x <= g.x + g.w + 5 && p.y >= g.y && p.y < g.y + TAG_H);

  // ── trace ──
  function drawTrace() {
    const wf = S.wf;
    const cv = $('wf-canvas');
    const wrap = $('trace-wrap');
    if (!wf || !wf.examples.length) return;
    const ex = wf.examples[S.example] || wf.examples[0];
    const chs = wf.channels;
    const n = Math.max(1, chs.length);
    const W = Math.max(280, wrap.clientWidth);
    const small = W < 480;
    const laneH = n <= 2 ? (small ? 104 : 124) : n <= 4 ? (small ? 74 : 90) : small ? 58 : 68;
    const anns = (ex.annotations || []).map((a, j) => ({
      j,
      t0: +(a.t_start_s != null ? a.t_start_s : a.start_s) || 0,
      t1: +(a.t_end_s != null ? a.t_end_s : a.end_s) || 0,
      chs: (a.channels || []).map((c) => chs.findIndex((x) => String(x).toUpperCase() === String(c).toUpperCase())).filter((i) => i >= 0),
      title: a.title || a.label || '',
      detail: a.detail || a.note || '',
      color: annotColor(j),
      tcolor: annotTextColor(j),
    }));
    const m = { l: 84, r: 18, t: 0, b: 40 };
    if (small) { // a gutter only as wide as the longest channel name
      m.l = clamp(Math.ceil(Math.max(...chs.map((c) => String(c).length)) * 6.7) + 20, 32, 84);
      m.r = 10;
    }
    const pw = W - m.l - m.r, ph = n * laneH;
    const dur = wf.dur;
    const xOf = (t) => m.l + (t / dur) * pw;
    const lays = wf.examples.map((e) => layoutTags(cv.getContext('2d'), e.annotations || [], xOf, m.l, W - m.r));
    const lay = lays[wf.examples.indexOf(ex)];
    m.t = 14 + Math.max(...lays.map((q) => q.rows)) * TAG_H; // one height for all of a task's examples
    const H = m.t + ph + m.b;
    const ctx = setupCanvas(cv, W, H);

    ctx.fillStyle = T.plotBg;
    ctx.fillRect(0, 0, W, H);

    // grid
    const major = niceTimeStep(dur);
    const minor = major / (MINOR_DIV[major] || 5);
    const minorPx = (minor / dur) * pw;
    const nMinor = Math.round(dur / minor);
    ctx.lineWidth = 1;
    ctx.strokeStyle = T.gridMinor;
    ctx.beginPath();
    for (let i = 0; i <= nMinor; i++) {
      const x = Math.round(xOf(i * minor)) + 0.5;
      ctx.moveTo(x, m.t); ctx.lineTo(x, m.t + ph);
    }
    for (let c = 0; c < n; c++) {
      const cy = m.t + (c + 0.5) * laneH;
      for (let k = 1; k * minorPx < laneH / 2 - 1; k++) {
        [cy - k * minorPx, cy + k * minorPx].forEach((y) => { const yy = Math.round(y) + 0.5; ctx.moveTo(m.l, yy); ctx.lineTo(m.l + pw, yy); });
      }
    }
    ctx.stroke();
    ctx.strokeStyle = T.gridMajor;
    ctx.beginPath();
    const nMajor = Math.round(dur / major + 1e-6);
    for (let i = 0; i <= nMajor; i++) {
      const t = i * major;
      if (t > dur + 1e-6) break;
      const x = Math.round(xOf(t)) + 0.5;
      ctx.moveTo(x, m.t); ctx.lineTo(x, m.t + ph);
    }
    for (let c = 0; c <= n; c++) { const y = Math.round(m.t + c * laneH) + 0.5; ctx.moveTo(m.l, y); ctx.lineTo(m.l + pw, y); }
    ctx.stroke();
    // baselines
    ctx.strokeStyle = T.traceBase;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    for (let c = 0; c < n; c++) { const y = Math.round(m.t + (c + 0.5) * laneH) + 0.5; ctx.moveTo(m.l, y); ctx.lineTo(m.l + pw, y); }
    ctx.stroke();
    ctx.setLineDash([]);

    // scale
    const pxPerUv0 = (0.4 * laneH) / wf.amp;
    const uvDiv = niceNum(minorPx / pxPerUv0) / S.gain;
    const pxPerUv = minorPx / uvDiv;

    // annotation bands
    anns.forEach((a) => {
      const dim = S.hl >= 0 && S.hl !== a.j;
      const al = T.bandAlpha * (S.hl === a.j ? 1.8 : dim ? 0.45 : 1);
      const x0 = xOf(a.t0), x1 = xOf(a.t1);
      const st = a.j % 3;
      const k = al / T.bandAlpha;
      ctx.fillStyle = st === 0 ? alpha(a.color, al) : st === 1 ? hatch(ctx, a.color, +(0.38 * Math.min(k, 1.4)).toFixed(2)) : alpha(T.ink, 0.06 * k);
      a.chs.forEach((ci) => ctx.fillRect(x0, m.t + ci * laneH, x1 - x0, laneH));
      ctx.strokeStyle = alpha(a.color, dim ? 0.35 : 0.9);
      ctx.lineWidth = 1.5;
      ctx.setLineDash(RULE_DASH[st]);
      ctx.beginPath();
      a.chs.forEach((ci) => { const y = m.t + ci * laneH + 0.75; ctx.moveTo(x0, y); ctx.lineTo(x1, y); });
      ctx.stroke();
      ctx.setLineDash([]);
    });

    // traces
    const N = Math.max(...ex.signals.map((s) => s.length));
    const last = Math.max(1, Math.floor(S.draw.prog * (N - 1)));
    ctx.save();
    ctx.beginPath();
    ctx.rect(m.l, m.t - 10, pw, ph + 20);
    ctx.clip();
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    const yOf = (c, v) => m.t + (c + 0.5) * laneH - (v - ex.means[c]) * pxPerUv;
    const tOfI = (i) => i / wf.sf;
    for (let c = 0; c < n; c++) {
      const s = ex.signals[c];
      if (!s || !s.length) continue;
      ctx.save();
      ctx.beginPath();
      ctx.rect(m.l, m.t + c * laneH - laneH * 0.35, pw, laneH * 1.7);
      ctx.clip();
      ctx.strokeStyle = T.traceInk;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      const L = Math.min(last, s.length - 1);
      for (let i = 0; i <= L; i++) {
        const x = xOf(tOfI(i)), y = yOf(c, s[i]);
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      }
      ctx.stroke();
      // highlighted segments
      anns.forEach((a) => {
        if (!a.chs.includes(c)) return;
        if (S.hl >= 0 && S.hl !== a.j) return;
        const i0 = Math.max(0, Math.ceil(a.t0 * wf.sf)), i1 = Math.min(L, Math.floor(a.t1 * wf.sf));
        if (i1 <= i0) return;
        ctx.strokeStyle = a.color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let i = i0; i <= i1; i++) {
          const x = xOf(tOfI(i)), y = yOf(c, s[i]);
          if (i > i0) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        }
        ctx.stroke();
      });
      ctx.restore();
    }
    ctx.restore();

    // pen head during draw-in
    if (S.draw.prog < 1) {
      const x = xOf(tOfI(last));
      ctx.strokeStyle = alpha(T.cursor, 0.5);
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, m.t); ctx.lineTo(Math.round(x) + 0.5, m.t + ph); ctx.stroke();
      ctx.fillStyle = T.cursor;
      for (let c = 0; c < n; c++) {
        const s = ex.signals[c];
        if (!s || last >= s.length) continue;
        ctx.beginPath(); ctx.arc(x, yOf(c, s[last]), 2.2, 0, TAU); ctx.fill();
      }
    }

    // annotation names (above plot), starting where their region starts
    S.tags = lay.tags.map((g) => ({ ...g, y: m.t - 7 - (lay.rows - g.row) * TAG_H }));
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    S.tags.forEach((g) => {
      const a = anns[g.j], cy = g.y + TAG_H / 2;
      ctx.globalAlpha = S.hl >= 0 && S.hl !== a.j ? 0.4 : 1;
      if (g.sw) { // the region's own fill, so the name can be matched to it
        ctx.fillStyle = a.j % 3 === 0 ? alpha(a.color, 0.4) : a.j % 3 === 1 ? hatch(ctx, a.color, 0.9) : alpha(T.ink, 0.15);
        ctx.fillRect(g.x, cy - 5.5, 11, 11);
        ctx.strokeStyle = a.color;
        ctx.lineWidth = 1;
        ctx.strokeRect(g.x + 0.5, cy - 5, 10, 10);
      }
      ctx.font = TAG_FONT();
      ctx.fillStyle = a.tcolor;
      ctx.fillText(a.title, g.x + g.sw, cy + 0.5);
      ctx.globalAlpha = 1;
    });

    // channel labels
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let c = 0; c < n; c++) {
      const cy = m.t + (c + 0.5) * laneH;
      const marked = anns.find((a) => a.chs.includes(c));
      ctx.font = `500 11px ${T.mono}`;
      ctx.fillStyle = marked ? T.ink : T.ink2;
      ctx.fillText(String(chs[c] || `ch${c + 1}`), m.l - 12, cy);
      if (marked) {
        ctx.fillStyle = marked.color;
        ctx.fillRect(m.l - 5, cy - 9, 2, 18);
      }
    }

    // time axis
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.font = `400 10.5px ${T.mono}`;
    ctx.fillStyle = T.ink3;
    for (let i = 0; i <= nMajor; i++) {
      const t = i * major;
      if (t > dur + 1e-6) break;
      if (small && nMajor > 6 && i < nMajor && (i % 2 || nMajor - i < 2)) continue; // every other label
      const x = xOf(t);
      ctx.fillText(i === nMajor || t + major > dur + 1e-6 ? `${fmtT(t)} s` : fmtT(t), clamp(x, m.l + 6, W - m.r - 10), m.t + ph + 8);
    }
    // scale legend
    ctx.textAlign = 'left';
    ctx.fillStyle = T.ink3;
    if (small) ctx.fillText(`${fmtT(uvDiv)} µV/div · ${fmtT(minor)} s/div`, m.l, m.t + ph + 23);
    else {
      ctx.fillText(`${fmtT(uvDiv)} µV/div`, 10, m.t + ph + 8);
      ctx.fillText(`${fmtT(minor)} s/div`, 10, m.t + ph + 22);
    }

    // hover crosshair
    const ro = $('wf-readout');
    const hp = S.hoverPt;
    const tag = tagAt(hp);
    cv.style.cursor = tag ? 'help' : '';
    ro.classList.toggle('note', !!tag);
    if (tag) {
      setHlSilently(tag.j);
      ro.textContent = anns[tag.j].detail;
      ro.hidden = !anns[tag.j].detail;
      ro.style.left = '0';
      ro.style.left = `${clamp(tag.x, 4, Math.max(4, W - ro.offsetWidth - 4))}px`;
      ro.style.top = `${m.t - 3}px`; // under every name, so it never covers the other one
    } else if (hp && hp.x >= m.l && hp.x <= m.l + pw && hp.y >= m.t && hp.y <= m.t + ph) {
      const t = ((hp.x - m.l) / pw) * dur;
      const c = clamp(Math.floor((hp.y - m.t) / laneH), 0, n - 1);
      const s = ex.signals[c] || [];
      const i = clamp(Math.round(t * wf.sf), 0, s.length - 1);
      const x = xOf(i / wf.sf);
      ctx.strokeStyle = T.cursor;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, m.t); ctx.lineTo(Math.round(x) + 0.5, m.t + ph); ctx.stroke();
      if (s.length) {
        const y = yOf(c, s[i]);
        ctx.fillStyle = T.plotBg;
        ctx.beginPath(); ctx.arc(x, y, 3.6, 0, TAU); ctx.fill();
        ctx.strokeStyle = T.cursor; ctx.lineWidth = 1.5; ctx.stroke();
      }
      const inside = anns.find((a) => a.chs.includes(c) && t >= a.t0 && t <= a.t1);
      setHlSilently(inside ? inside.j : -1);
      ro.innerHTML = `<b>${(i / wf.sf).toFixed(2)} s</b><span class="r-d"> · </span>${esc(chs[c])} <b>${s.length ? s[i].toFixed(1) : '—'} ${esc(wf.units)}</b>${inside ? `<div class="r-a"><i style="background:${inside.color}"></i>${esc(inside.title)}</div>` : ''}`;
      ro.hidden = false;
      const rw = ro.offsetWidth;
      let lx = hp.x + 14;
      if (lx + rw > W - 6) lx = hp.x - rw - 14;
      ro.style.left = `${clamp(lx, 4, Math.max(4, W - rw - 4))}px`;
      ro.style.top = `${clamp(hp.y - (hp.touch ? 76 : 44), 4, H - 50)}px`; // clear of the finger
    } else if (hp) {
      ro.hidden = true;
      setHlSilently(-1);
    }
  }
  function setHlSilently(j) {
    if (S.hl === j) return;
    S.hl = j;
    document.querySelectorAll('#wf-annots .annot').forEach((li) => li.classList.toggle('hl', +li.dataset.i === j));
    requestDraw();
  }

  // ── PSD inset ──
  function drawPsd() {
    const cv = $('psd-canvas');
    const wrap = $('psd-wrap');
    const ps = S.psd;
    const W = Math.max(200, wrap.clientWidth);
    const H = Math.max(188, wrap.clientHeight); // the card is stretched to the trace's height (styles.css)
    const ctx = setupCanvas(cv, W, H);
    if (!ps || !ps.f.length) return;
    const ex = S.wf && S.wf.examples[S.example];
    const m = { l: 34, r: 10, t: 22, b: 24 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const fmax = Math.min(45, Math.max(...ps.f));
    const pts = ps.f.map((f, i) => [f, ps.db[i]]).filter((p) => p[0] <= fmax + 1e-9 && isFinite(p[1]));
    let lo = Math.min(...pts.map((p) => p[1])), hi = Math.max(...pts.map((p) => p[1]));
    const step = hi - lo > 30 ? 10 : 5;
    lo = Math.floor((lo - 2) / step) * step;
    hi = Math.ceil((hi + 2) / step) * step;
    const xOf = (f) => m.l + (f / fmax) * pw;
    const yOf = (d) => m.t + (1 - (d - lo) / (hi - lo)) * ph;

    // band stripes
    const bands = [['δ', 0.5, 4], ['θ', 4, 8], ['α', 8, 13], ['β', 13, 30], ['γ', 30, 45]];
    bands.forEach(([g, a, b], i) => {
      if (a >= fmax) return;
      const x0 = xOf(a), x1 = xOf(Math.min(b, fmax));
      if (i % 2 === 0) { ctx.fillStyle = alpha(T.surface2, 0.75); ctx.fillRect(x0, m.t, x1 - x0, ph); }
      ctx.fillStyle = T.ink3;
      ctx.font = '400 13px Georgia, "Times New Roman", serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      if (x1 - x0 > 9) ctx.fillText(g, (x0 + x1) / 2, m.t - 10);
    });
    // grid
    ctx.strokeStyle = T.rule3;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let d = lo; d <= hi + 1e-6; d += step) { const y = Math.round(yOf(d)) + 0.5; ctx.moveTo(m.l, y); ctx.lineTo(m.l + pw, y); }
    ctx.stroke();
    ctx.fillStyle = T.ink4;
    ctx.font = `400 9.5px ${T.mono}`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let d = lo; d <= hi + 1e-6; d += step) ctx.fillText(String(d), m.l - 6, yOf(d));
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let f = 0; f <= fmax + 1e-6; f += 10) ctx.fillText(f === 0 ? '0' : String(f), xOf(f), m.t + ph + 7);
    ctx.textAlign = 'right';
    ctx.fillText('Hz', W - 2, m.t + ph + 7);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText('dB', m.l - 6, m.t - 10);

    // highlight band
    const hl = ex && ex.psd_highlight;
    const hc = annotColor(0);
    if (hl && isFinite(+hl.fmin) && isFinite(+hl.fmax)) {
      const x0 = xOf(clamp(+hl.fmin, 0, fmax)), x1 = xOf(clamp(+hl.fmax, 0, fmax));
      ctx.fillStyle = alpha(hc, T.bandAlpha * 1.4);
      ctx.fillRect(x0, m.t, x1 - x0, ph);
      ctx.fillStyle = hc;
      ctx.fillRect(x0, m.t, x1 - x0, 2);
    }
    // area + line
    const grad = ctx.createLinearGradient(0, m.t, 0, m.t + ph);
    grad.addColorStop(0, T.psdFill);
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.beginPath();
    pts.forEach((p, i) => { const x = xOf(p[0]), y = yOf(p[1]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
    ctx.lineTo(xOf(pts[pts.length - 1][0]), m.t + ph);
    ctx.lineTo(xOf(pts[0][0]), m.t + ph);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.beginPath();
    pts.forEach((p, i) => { const x = xOf(p[0]), y = yOf(p[1]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
    ctx.strokeStyle = T.psdLine;
    ctx.lineWidth = 1.25;
    ctx.lineJoin = 'round';
    ctx.stroke();
    // peak marker within highlight
    if (hl) {
      const inBand = pts.filter((p) => p[0] >= +hl.fmin && p[0] <= +hl.fmax);
      if (inBand.length) {
        const pk = inBand.reduce((a, b) => (b[1] > a[1] ? b : a));
        const x = xOf(pk[0]), y = yOf(pk[1]);
        ctx.fillStyle = hc;
        ctx.beginPath(); ctx.arc(x, y, 3.4, 0, TAU); ctx.fill();
        ctx.font = `500 10px ${T.mono}`;
        ctx.textBaseline = 'bottom';
        const lbl = `${pk[0].toFixed(pk[0] % 1 ? 1 : 0)} Hz`;
        const right = x + ctx.measureText(lbl).width + 10 < W - m.r;
        ctx.textAlign = right ? 'left' : 'right';
        ctx.fillStyle = T.ink;
        ctx.fillText(lbl, right ? x + 6 : x - 6, y - 3);
      }
    }
    // hover
    const ro = $('psd-readout');
    const hp = S.psdHover;
    if (hp && hp.x >= m.l && hp.x <= m.l + pw) {
      const f = ((hp.x - m.l) / pw) * fmax;
      const p = pts.reduce((a, b) => (Math.abs(b[0] - f) < Math.abs(a[0] - f) ? b : a));
      const x = xOf(p[0]), y = yOf(p[1]);
      ctx.strokeStyle = T.cursor;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, m.t); ctx.lineTo(Math.round(x) + 0.5, m.t + ph); ctx.stroke();
      ctx.fillStyle = T.cursor;
      ctx.beginPath(); ctx.arc(x, y, 3, 0, TAU); ctx.fill();
      ro.innerHTML = `<b>${p[0].toFixed(1)} Hz</b> · ${p[1].toFixed(1)} dB`;
      ro.hidden = false;
      const rw = ro.offsetWidth;
      ro.style.left = `${clamp(x + 10, 4, W - rw - 4)}px`;
      ro.style.top = `${m.t + 4}px`;
    } else if (hp) ro.hidden = true;
  }

  // ═════════════════════════ TASK TABLE ═════════════════════════
  function buildTable() {
    const chips = $('field-chips');
    const fields = uniq(S.order.map((id) => S.byId.get(id).field));
    chips.innerHTML = fields.map((f) => `<button type="button" data-f="${esc(f)}" aria-pressed="false" style="--c:${fieldVar(f)}"><i></i>${esc(f)}</button>`).join('');
    chips.addEventListener('click', (e) => {
      const b = e.target.closest('button[data-f]');
      if (!b) return;
      const f = b.dataset.f;
      if (S.filter.fields.has(f)) S.filter.fields.delete(f); else S.filter.fields.add(f);
      b.setAttribute('aria-pressed', String(S.filter.fields.has(f)));
      renderRows();
    });
    $('task-search').addEventListener('input', (e) => { S.filter.q = e.target.value.trim().toLowerCase(); renderRows(); });
    $('task-head').addEventListener('click', (e) => {
      const th = e.target.closest('th[data-sort]');
      if (!th) return;
      const k = th.dataset.sort;
      if (S.sort.key === k) {
        if (S.sort.dir === 1) S.sort.dir = -1; else { S.sort.key = null; S.sort.dir = 1; }
      } else { S.sort.key = k; S.sort.dir = ['hours', 'subjects', 'channels', 'r2'].includes(k) ? -1 : 1; }
      document.querySelectorAll('#task-head th').forEach((x) => {
        if (x.dataset.sort === S.sort.key) x.setAttribute('aria-sort', S.sort.dir === 1 ? 'ascending' : 'descending');
        else x.removeAttribute('aria-sort');
      });
      renderRows();
    });
    const rows = $('task-rows');
    rows.addEventListener('click', (e) => {
      if (e.target.closest('a')) return;
      const tr = e.target.closest('tr[data-id]');
      if (!tr) return;
      if (tr.dataset.id === S.picked) keepPut(tr, clearTask);
      else openTask(tr.dataset.id, { hash: true, scroll: true, sync: true });
    });
    rows.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const tr = e.target.closest('tr[data-id]');
      if (tr && e.target === tr) { e.preventDefault(); openTask(tr.dataset.id, { hash: true, scroll: true, sync: true }); }
    });
    renderRows();

    // the table sits folded under the viewer
    const tog = $('t-tog'), all = $('t-all');
    $('t-n').textContent = S.order.length;
    const fold = (open) => {
      tog.setAttribute('aria-expanded', String(open));
      all.classList.toggle('open', open);
      all.inert = !open;
    };
    tog.addEventListener('click', () => fold(tog.getAttribute('aria-expanded') !== 'true'));
    const viaHash = () => { if (location.hash === '#tasks') fold(true); };
    window.addEventListener('hashchange', viaHash);
    viaHash();
  }

  // ── sliding pill: each .seg gets an inverted copy of its labels, clipped to the chosen button.
  // The clip's edges ride on springs; the edge facing the travel is stiffer, so the pill stretches and catches up.
  function slideSeg(seg) {
    let ink = null, cur = null, to = null, vel = [0, 0, 0, 0], raf = 0, last = 0, spring = null, late = 0;
    const LEAD = [680, 45], TRAIL = [300, 27], EVEN = [460, 36]; // stiffness, damping
    const draw = () => {
      const w = ink.offsetWidth, h = ink.offsetHeight, pad = 2; // edges: left, top, right, bottom
      const l = Math.max(pad, cur[0]), t = Math.max(pad, cur[1]), r = Math.min(w - pad, cur[2]), b = Math.min(h - pad, cur[3]);
      ink.style.clipPath = `inset(${t}px ${w - r}px ${h - b}px ${l}px round 18px)`;
    };
    const measure = () => {
      const b = seg.querySelector('button[aria-checked="true"]');
      if (!b || !ink || !b.offsetWidth) return null;
      const o = ink.getBoundingClientRect(), q = b.getBoundingClientRect();
      return [q.left - o.left, q.top - o.top, q.right - o.left, q.bottom - o.top];
    };
    const snap = () => { cancelAnimationFrame(raf); clearTimeout(late); raf = 0; vel = [0, 0, 0, 0]; if (to) { cur = to.slice(); draw(); } };
    const step = (now) => {
      let dt = Math.min(0.034, (now - last) / 1000); // a slow frame pauses the pill rather than making it jump
      last = now;
      for (; dt > 0; dt -= 0.004) {
        const h = Math.min(dt, 0.004);
        for (let i = 0; i < 4; i++) { vel[i] += (spring[i][0] * (to[i] - cur[i]) - spring[i][1] * vel[i]) * h; cur[i] += vel[i] * h; }
      }
      if (cur.every((v, i) => Math.abs(v - to[i]) < 0.2 && Math.abs(vel[i]) < 6)) { snap(); return; }
      draw();
      raf = requestAnimationFrame(step);
    };
    const go = (animate) => {
      const next = measure();
      ink && (ink.hidden = !next);
      if (!next) { cur = null; return; }
      to = next;
      if (!cur || !animate || REDUCED || document.hidden) { snap(); return; }
      const dx = to[0] + to[2] - cur[0] - cur[2], row = Math.abs(to[1] - cur[1]) > 4;
      spring = row ? [EVEN, EVEN, EVEN, EVEN] : dx > 0 ? [TRAIL, EVEN, LEAD, EVEN] : [LEAD, EVEN, TRAIL, EVEN];
      if (!raf) { last = performance.now(); raf = requestAnimationFrame(step); }
      clearTimeout(late);
      late = setTimeout(snap, 1200); // frames can stall in a background window
    };
    const ro = 'ResizeObserver' in window ? new ResizeObserver(() => go(!!raf)) : null;
    const build = () => {
      const btns = [...seg.querySelectorAll('button')];
      if (ink) ink.remove();
      if (ro) { ro.disconnect(); ro.observe(seg); btns.forEach((b) => ro.observe(b)); }
      ink = document.createElement('div');
      ink.className = 'seg-ink';
      ink.setAttribute('aria-hidden', 'true');
      ink.innerHTML = btns.map((b) => `<seg-b>${b.innerHTML}</seg-b>`).join('');
      seg.append(ink);
      seg.classList.add('slides');
      cur = null;
      go(false);
    };
    new MutationObserver((ms) => {
      if (ms.some((m) => m.type === 'childList' && [...m.addedNodes].some((n) => n.nodeName === 'BUTTON'))) build();
      else if (ms.some((m) => m.type === 'attributes')) go(true);
    }).observe(seg, { childList: true, subtree: true, attributes: true, attributeFilter: ['aria-checked'] });
    if (seg.querySelector('button')) build();
  }
  document.querySelectorAll('.seg').forEach(slideSeg);

  function sortVal(b, k) {
    switch (k) {
      case 'name': return (b.short_name || b.id).toLowerCase();
      case 'subdomain': return `${b.field}|${b.subdomain}`.toLowerCase();
      case 'channels': return +b.channels || 0;
      case 'window': return +b.window_s || 0;
      case 'hours': return +b.approx_hours || 0;
      case 'subjects': return +b.subjects || 0;
      case 'metric': return String(b.primary_metric || '').toLowerCase();
      case 'r2': { const st = subsetR2([b.id]); return st && st.r2 != null ? st.r2 : -1; }
      default: return 0;
    }
  }

  function renderRows() {
    const q = S.filter.q;
    let list = S.order.map((id) => S.byId.get(id)).filter((b) => {
      if (S.filter.fields.size && !S.filter.fields.has(b.field)) return false;
      if (q) {
        const hay = [b.id, b.name, b.short_name, b.field, b.subdomain, b.paradigm, b.primary_metric, b.license, b.montage, (b.suites || []).join(' ')].join(' ').toLowerCase();
        if (!q.split(/\s+/).every((w) => hay.includes(w))) return false;
      }
      return true;
    });
    if (S.sort.key) {
      const k = S.sort.key, d = S.sort.dir;
      list = list.slice().sort((a, b) => { const x = sortVal(a, k), y = sortVal(b, k); return x < y ? -d : x > y ? d : 0; });
    }
    const keys = S.suiteKeys;
    $('task-rows').innerHTML = list.map((b) => {
      const suites = keys.map((k) => `<span class="${(S.suites[k] || []).includes(b.id) ? 'on' : ''}" title="${esc(titleCase(k))}">${esc(k.charAt(0).toUpperCase())}</span>`).join('');
      const st = subsetR2([b.id]);
      return `<tr data-id="${esc(b.id)}" tabindex="0" class="${b.id === S.picked ? 'active' : ''}">
        <td><div class="tn"><i style="background:${fieldVar(b.field)}"></i><b>${esc(b.short_name)}</b><code>${esc(b.id)}</code></div></td>
        <td>${esc(b.subdomain)}</td>
        <td class="num">${esc(b.channels)}</td>
        <td class="mono-s">${esc(b.horizon_label)}</td>
        <td class="num">${esc(fmtFull(+b.approx_hours || 0))}</td>
        <td class="num">${esc(fmtFull(+b.subjects || 0))}</td>
        <td class="metric" title="${esc(b.primary_metric)}">${esc(b.primary_metric)}</td>
        <td class="num mono-s"${st && st.r2 != null ? ` data-tip="${esc(r2Tip(st, b.short_name))}"` : ''}>${fmtR2(st && st.r2)}</td>
        <td><span class="suites">${suites}</span></td>
        <td><a class="doc link-arrow" href="${docUrl(b.id)}" target="_blank" rel="noopener" aria-label="Task card for ${esc(b.short_name)}">card</a></td>
      </tr>`;
    }).join('');
    $('task-empty').hidden = list.length > 0;
    const fltSt = subsetR2(list.map((b) => b.id));
    const tc = $('task-count');
    tc.textContent = fltSt && fltSt.r2 != null ? `${list.length} / ${S.order.length} · R² ${fmtR2(fltSt.r2)}` : `${list.length} / ${S.order.length}`;
    if (fltSt && fltSt.r2 != null) tc.dataset.tip = r2Tip(fltSt, 'this filtered subset');
    else delete tc.dataset.tip;
  }

  // ═════════════════════════ LEADERBOARD (§02) ═════════════════════════
  const LB_URL = './data/leaderboard.json';
  const LB_TRACKS = [
    ['T3_finetune_e2e', 'T3 5-Fold E2E', 'T3 E2E'],
    ['T1_frozen_linear', 'T1 Frozen Linear', 'T1 Linear'],
    ['T2_frozen_rich', 'T2 Attentive+SPD', 'T2 SPD'],
    ['T4_deploy_causal', 'T4 Causal Online', 'T4 Causal'],
  ];
  const LB_SCOPES = [['all', 'All tasks'], ['clean_core', 'Clean-Core']];
  const LB_X = [
    { k: 'params', label: 'Params', axis: 'Parameters (M, log)', get: (s) => s.param_count_m, log: true, higher: false, fmt: (v) => fmtAxis(v), unit: 'M' },
    { k: 'hours', label: 'Wall-hours', short: 'Hours', axis: 'Benchmark wall-hours', get: (s) => s.total_bench_wall_hours, log: false, higher: false, fmt: (v) => fmtAxis(v), unit: 'h' },
    { k: 'vram', label: 'Train VRAM', short: 'VRAM', axis: 'Peak train VRAM (GB)', get: (s) => (s.max_vram_train_mb != null ? s.max_vram_train_mb / 1024 : null), log: false, higher: false, fmt: (v) => fmtAxis(v), unit: 'GB' },
    { k: 'lat', label: 'Batch-1 latency', short: 'Latency', axis: 'Batch-1 latency (ms, log)', get: (s) => s.median_lat_b1_p50_ms, log: true, higher: false, fmt: (v) => fmtAxis(v), unit: 'ms' },
    { k: 'tput', label: 'Throughput', axis: 'Throughput (EEG-h / GPU-min, log)', get: (s) => s.mean_eeg_hours_per_gpu_min, log: true, higher: true, fmt: (v) => fmtAxis(v), unit: 'EEG-h/min' },
  ];
  const FAMILY_SHAPE = { 'pEEG-Omni': 'dot', 'pEEG-v9.4-Omni': 'dot', 'pEEG-SSL': 'ring', 'pEEG-Sphere': 'diamond', 'External-FM': 'square', Classical: 'triangle' };
  const REF_ID = 'reve_large';
  // one-line explanations, shown on hover (bindTips)
  const LB_TIPS = {
    score: 'Average score across tasks (dot) with its 95% confidence interval (bar). Further right is better.',
    mean: 'Average score across tasks, out of 100: AUROC for two-class tasks, balanced accuracy for the rest.',
    ci: 'The range the true average most likely falls in, based on the spread between cross-validation folds.',
    p: 'Paired Wilcoxon test against REVE-Large across tasks. Below 0.05, the difference is unlikely to be chance.',
    fields: 'Average score in each of the four fields. Hover a bar for its value.',
    params: 'Size of the model, in millions of parameters.',
    hours: 'Wall-clock time to run the whole benchmark on an NVIDIA B200. Models still waiting on T3 count only the tracks finished so far.',
    vram: 'Most GPU memory used at any point while fine-tuning (T3).',
    lat: 'Median time to process a single EEG window on its own, as in live use. Lower is faster.',
    tput: 'Hours of EEG processed per minute of GPU time. Higher is faster.',
    T1_frozen_linear: 'The model stays frozen. Its embeddings are averaged into one vector per window, and a single linear layer is trained to classify them.',
    T2_frozen_rich: 'The model stays frozen. A small trained network picks out the most useful parts of each window (attention) and also sees how much each feature varies across it (SPD).',
    T3_finetune_e2e: 'E2E means end to end: every weight in the model is trained on the task, along with a new output layer.',
    T4_deploy_causal: "Nothing is masked: the frozen model sees each window whole. Windows come in time order, and each one is normalized using only that person's data so far, never later windows.",
    all: 'Average over every task.',
    clean_core: 'Only tasks with no known overlap with the data a model was pretrained on, so the number of tasks varies by model.',
  };
  const BASE_ID = 'classical_bandpower'; // the no-learning baseline; with no parameters it has no place on the Params axis, so there it is a line
  const LB = { data: null, models: [], track: 'T3_finetune_e2e', scope: 'all', x: 'params', suite: 'full', mxSort: null, scale: null, hover: null, sort: { key: 'mean', dir: -1 }, pos: new Map(), anim: 0, built: false };

  function fmtAxis(v) {
    if (v == null || !isFinite(v)) return '—';
    if (v >= 1000) return `${(v / 1000).toFixed(v >= 10000 ? 0 : 1).replace(/\.0$/, '')}k`;
    if (v >= 100) return String(Math.round(v));
    if (v >= 10) return v.toFixed(v % 1 ? 1 : 0).replace(/\.0$/, '');
    if (v >= 1) return v.toFixed(1).replace(/\.0$/, '');
    return v.toPrecision(1);
  }
  const fmtP = (p) => {
    if (p == null || !isFinite(p)) return '—';
    if (p <= 0) return '<10⁻⁶';
    if (p < 0.001) {
      const e = Math.floor(Math.log10(p));
      const sup = String(e).replace('-', '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);
      return `${(p / Math.pow(10, e)).toFixed(0)}×10${sup}`;
    }
    return p < 0.01 ? p.toFixed(3) : p.toFixed(2);
  };

  const isOurs = (family) => /^pEEG/.test(family || ''); // the lab's own models are drawn in pink

  function glyph(family, r, extra = '', colOverride = null) {
    const shape = FAMILY_SHAPE[family] || 'cross';
    if (isOurs(family)) {
      if (shape === 'diamond') { const d = r * 1.22; return `<path class="ours" d="M0 ${-d}L${d} 0L0 ${d}L${-d} 0Z" ${extra}/>`; }
      return `<circle class="ours" r="${r}" ${extra}/>${shape === 'ring' ? `<circle class="hole" r="${r * 0.45}"/>` : ''}`;
    }
    const stone = shape === 'triangle';
    const col = colOverride || (stone ? T.ink3 : T.ink);
    const sw = 1.5;
    switch (shape) {
      case 'dot': return `<circle r="${r}" fill="${col}" ${extra}/>`;
      case 'ring': return `<circle r="${r - sw / 2}" fill="${T.plotBg}" stroke="${col}" stroke-width="${sw}" ${extra}/>`;
      case 'diamond': { const d = r * 1.18; return `<path d="M0 ${-d}L${d} 0L0 ${d}L${-d} 0Z" fill="${T.plotBg}" stroke="${col}" stroke-width="${sw}" stroke-linejoin="miter" ${extra}/>`; }
      case 'square': { const q = r * 0.86; return `<rect x="${-q}" y="${-q}" width="${2 * q}" height="${2 * q}" fill="${col}" ${extra}/>`; }
      case 'triangle': { const t = r * 1.12; return `<path d="M0 ${-t}L${t * 0.95} ${t * 0.72}L${-t * 0.95} ${t * 0.72}Z" fill="${T.plotBg}" stroke="${col}" stroke-width="${sw}" stroke-linejoin="miter" ${extra}/>`; }
      default: return `<path d="M${-r} 0H${r}M0 ${-r}V${r}" stroke="${col}" stroke-width="${sw}" ${extra}/>`;
    }
  }
  const glyphSvg = (family, size = 11) => `<svg class="gl" width="${size}" height="${size}" viewBox="${-size / 2} ${-size / 2} ${size} ${size}" aria-hidden="true">${glyph(family, size / 2 - 1)}</svg>`;

  // any element with data-tip explains itself on hover, on keyboard focus, or for a moment after a tap
  function bindTips() {
    const tip = document.body.appendChild(document.createElement('div'));
    tip.className = 'tip'; tip.setAttribute('role', 'tooltip'); tip.hidden = true;
    document.querySelectorAll('[data-tip-of]').forEach((el) => { el.dataset.tip = LB_TIPS[el.dataset.tipOf]; }); // How we test and the leaderboard share their wording
    let cur = null, to = 0, off = 0, last = 0, touch = false;
    const hide = () => { clearTimeout(to); clearTimeout(off); if (!tip.hidden) last = performance.now(); tip.hidden = true; cur = null; };
    const show = (text, r) => {
      tip.textContent = text;
      tip.hidden = false;
      const w = tip.offsetWidth, h = tip.offsetHeight, vw = document.documentElement.clientWidth;
      const above = r.top - h - 8 > 8;
      tip.style.left = `${clamp(r.left + r.width / 2 - w / 2, 8, vw - w - 8)}px`;
      tip.style.top = `${above ? r.top - h - 8 : r.bottom + 8}px`;
    };
    const textBox = (el) => { // the words themselves, not the padding of the cell around them
      if (el.tagName !== 'TH') return el.getBoundingClientRect();
      const g = document.createRange(); g.selectNodeContents(el);
      const r = g.getBoundingClientRect();
      return r.width ? r : el.getBoundingClientRect();
    };
    const enter = (el) => {
      if (el === cur) return;
      hide();
      if (!el || !el.dataset.tip) return;
      cur = el;
      to = setTimeout(() => { if (cur === el && el.isConnected) show(el.dataset.tip, textBox(el)); }, performance.now() - last < 250 ? 0 : 90);
    };
    document.addEventListener('pointerover', (e) => { if (e.pointerType !== 'touch') enter(e.target.closest ? e.target.closest('[data-tip]') : null); });
    document.documentElement.addEventListener('pointerleave', hide);
    document.addEventListener('focusin', (e) => { if (!touch && e.target.matches('[data-tip]:focus-visible')) enter(e.target); });
    document.addEventListener('focusout', hide);
    document.addEventListener('pointerdown', (e) => { touch = e.pointerType === 'touch'; hide(); }, true);
    document.addEventListener('click', (e) => { // before the click re-draws the header
      const el = touch && e.target.closest && e.target.closest('[data-tip]');
      if (!el || !el.dataset.tip) return;
      show(el.dataset.tip, textBox(el));
      off = setTimeout(hide, Math.max(3500, el.dataset.tip.length * 50)); // long notes need longer to read
    }, true);
    window.addEventListener('scroll', hide, { passive: true, capture: true });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hide(); });
  }

  async function initLeaderboard() {
    const sec = $('leaderboard');
    if (!sec) return;
    let data;
    try {
      const res = await fetch(LB_URL, { cache: 'no-cache' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      data = await res.json();
    } catch (e) {
      $('lb-sub').textContent = 'leaderboard pending';
      sec.classList.add('lb-empty');
      return;
    }
    if (!data || !Array.isArray(data.models) || !data.models.length) { sec.classList.add('lb-empty'); return; }
    LB.data = data;
    LB.models = data.models;
    buildR2Model();
    updateAtlasChrome();
    renderRows();
    const m0 = LB.models[0];

    // controls
    const segHtml = (items, cur, attr) => items.map(([k, l, sh]) => `<button type="button" role="radio" data-${attr}="${esc(k)}" data-tip="${esc(LB_TIPS[k] || '')}" aria-checked="${k === cur}">${sh ? `<span class="l-w">${esc(l)}</span><span class="l-n">${esc(sh)}</span>` : esc(l)}</button>`).join('');
    const tracks = LB_TRACKS.filter(([k]) => m0.tracks && m0.tracks[k]);
    if (!tracks.find(([k]) => k === LB.track) && tracks.length) LB.track = tracks[0][0];
    $('lb-track').innerHTML = segHtml(tracks, LB.track, 't');
    const allN = Math.max(...LB.models.map((m) => (m.tracks[LB.track] && m.tracks[LB.track].all ? m.tracks[LB.track].all.n_tasks : 0)));
    $('lb-scope').innerHTML = segHtml(LB_SCOPES.map(([k, l]) => [k, k === 'all' ? `All ${allN || ''}`.trim() : l, k === 'all' ? '' : 'Clean']), LB.scope, 's');
    $('lb-x').innerHTML = segHtml(LB_X.map((x) => [x.k, x.label, x.short]), LB.x, 'x');
    const bindSeg = (id, attr, fn) => $(id).addEventListener('click', (e) => {
      const b = e.target.closest(`button[data-${attr}]`);
      if (!b) return;
      $(id).querySelectorAll('button').forEach((x) => x.setAttribute('aria-checked', String(x === b)));
      fn(b.dataset[attr]);
    });
    bindSeg('lb-track', 't', (v) => { LB.track = v; lbUpdate(true); });
    bindSeg('lb-scope', 's', (v) => { LB.scope = v; lbUpdate(true); });
    bindSeg('lb-x', 'x', (v) => { LB.x = v; renderPareto(true); });

    $('lb-n').textContent = LB.models.length;

    // legend
    renderLegend();

    buildMatrix();
    buildRadar();
    bindScaling();
    bindTips();

    // table interactions
    $('lb-head').addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const i = [...$('lb-head').children].indexOf(e.target);
      if (i < 0) return;
      e.preventDefault();
      e.target.click();
      $('lb-head').children[i].focus();
    });
    $('lb-head').addEventListener('click', (e) => {
      const th = e.target.closest('th[data-sort]');
      if (!th) return;
      const k = th.dataset.sort;
      if (LB.sort.key === k) LB.sort.dir *= -1;
      else LB.sort = { key: k, dir: k === 'name' || k === 'lat' || k === 'vram' || k === 'hours' || k === 'params' ? 1 : -1 };
      renderLbTable();
    });
    const rows = $('lb-rows');
    rows.addEventListener('mouseover', (e) => {
      const tr = e.target.closest('tr[data-id]');
      lbHover(tr && !TOUCH ? tr.dataset.id : null, false);
    });
    rows.addEventListener('mouseleave', () => lbHover(null, false));
    // a tapped point or line stays highlighted until the next tap somewhere else
    document.addEventListener('pointerdown', (e) => {
      if (e.pointerType === 'touch' && !(e.target.closest && e.target.closest('#pareto .pt, #scaling'))) { lbHover(null, true); hideLbTip(); }
    });

    if ('ResizeObserver' in window) {
      let raf = 0;
      const ro = new ResizeObserver(() => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => { renderPareto(false); renderScaling(); }); });
      ro.observe($('pareto-wrap'));
      ro.observe($('scaling-wrap'));
      let rdW = 0; // width only: the chart sets its own height
      new ResizeObserver(() => { const w = $('radar-wrap').clientWidth; if (w !== rdW) { rdW = w; requestAnimationFrame(() => renderRadar(false)); } }).observe($('radar-wrap'));
    } else window.addEventListener('resize', () => { renderPareto(false); renderScaling(); renderRadar(false); });

    const notes = Array.isArray(data.protocol_notes) ? data.protocol_notes : [];
    $('lb-notes').innerHTML = notes.map((n) => `<li>${esc(n)}</li>`).join('');
    LB.built = true;
    lbUpdate(false);
  }

  function renderLegend() {
    const fams = uniq(LB.models.map((m) => m.model_family));
    $('lb-legend').innerHTML = fams.map((f) => `<span>${glyphSvg(f)}${esc(f)}</span>`).join('');
  }

  function lbScore(m) {
    const t = m.tracks && m.tracks[LB.track];
    const s = t && t[LB.scope];
    if (!s || s.mean == null) return null;
    return { mean: s.mean * 100, lo: (s.ci95_low != null ? s.ci95_low : s.mean) * 100, hi: (s.ci95_high != null ? s.ci95_high : s.mean) * 100, n: s.n_tasks };
  }
  const fullN = () => Math.max(...LB.models.map((m) => { const t = m.tracks[LB.track]; return t && t.all ? t.all.n_tasks || 0 : 0; }));

  function lbUpdate(animate) {
    renderPareto(animate);
    renderScaling();
    renderLbTable();
    renderMatrix();
    renderRadar(animate);
  }

  function lbHover(id, fromPlot) {
    if (LB.hover === id) return;
    LB.hover = id;
    applyLbHighlight();
    if (!fromPlot) hideLbTip();
  }
  function applyLbHighlight() {
    const focus = LB.hover || null;
    document.querySelectorAll('#pareto .pt').forEach((g) => {
      const id = g.dataset.id;
      g.classList.toggle('is-hover', id === focus);
      g.classList.toggle('dim', !!focus && id !== focus);
    });
    document.querySelectorAll('#pareto .base').forEach((g) => g.classList.toggle('on', focus === BASE_ID));
    document.querySelectorAll('#pareto :is(.pt-lbl, .leader)').forEach((t) => t.classList.toggle('dim', !!focus && t.dataset.id !== focus));
    document.querySelectorAll('#lb-rows tr, #mx-rows tr').forEach((tr) => {
      tr.classList.toggle('hover', tr.dataset.id === focus);
    });
    highlightScaling();
  }

  // ── scales ──
  function niceTicksLin(lo, hi, n = 5) {
    const span = hi - lo || 1;
    const step = niceNum(span / n);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function niceTicksLog(lo, hi) {
    const out = [];
    const e0 = Math.floor(Math.log10(lo)), e1 = Math.ceil(Math.log10(hi));
    const span = e1 - e0;
    const mult = span <= 3 ? [1, 2, 5] : [1];
    for (let e = e0; e <= e1; e++) mult.forEach((mm) => { const v = mm * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); });
    return out;
  }

  function paretoFrontier(pts, higher) {
    // pts: [{id, x, y}] in data units; better = higher y; cost = lower x (or higher x if `higher`)
    const sorted = pts.slice().sort((a, b) => (higher ? b.x - a.x : a.x - b.x) || b.y - a.y);
    const out = [];
    let best = -Infinity;
    sorted.forEach((p) => { if (p.y > best + 1e-9) { out.push(p); best = p.y; } });
    return out;
  }

  // ── Fig. 3 ──
  const paretoH = (W) => Math.round(W < 480 ? clamp(W * 0.9, 280, 380) : clamp(W * 0.625, 280, 560));
  function renderPareto(animate) {
    if (!LB.built) return;
    const svgEl = $('pareto');
    const wrap = $('pareto-wrap');
    const W = Math.max(300, wrap.clientWidth);
    const H = paretoH(W);
    svgEl.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const xd = LB_X.find((x) => x.k === LB.x) || LB_X[0];
    const m = { l: 46, r: 18, t: 22, b: 44 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;

    const pts = LB.models.map((mm) => {
      const sc = lbScore(mm);
      const xv = xd.get(mm.systems || {});
      if (!sc) return null;
      const off = xv == null || !isFinite(xv) || (xd.log && xv <= 0);
      if (off && mm.model_id !== BASE_ID) return null;
      return { id: mm.model_id, m: mm, x: xv, y: sc.mean, lo: sc.lo, hi: sc.hi, n: sc.n, off }; // off: no place on this axis (0 params on a log scale)
    }).filter(Boolean).sort((a, b) => isOurs(a.m.model_family) - isOurs(b.m.model_family)); // ours drawn on top
    const onAxis = pts.filter((p) => !p.off);
    const base = pts.find((p) => p.off) || null; // set only where the baseline is drawn as a line
    const slide = !!(base && LB.basePos); // the line is already up: move it, rather than draw it in again
    if (!onAxis.length) { svgEl.innerHTML = ''; return; }

    // x scale
    let x0 = Math.min(...onAxis.map((p) => p.x)), x1 = Math.max(...onAxis.map((p) => p.x));
    let xOf, xTicks;
    if (xd.log) {
      const l0 = Math.log10(x0), l1 = Math.log10(x1);
      const pad = (l1 - l0 || 1) * 0.07;
      const a = l0 - pad, b = l1 + pad;
      xOf = (v) => m.l + ((Math.log10(v) - a) / (b - a)) * pw;
      xTicks = niceTicksLog(Math.pow(10, a), Math.pow(10, b));
    } else {
      const pad = (x1 - x0 || 1) * 0.07;
      const a = Math.max(0, x0 - pad), b = x1 + pad;
      xOf = (v) => m.l + ((v - a) / (b - a)) * pw;
      xTicks = niceTicksLin(a, b, 6).filter((v) => v >= a && v <= b);
    }
    // y scale
    let y0 = Math.min(...pts.map((p) => p.lo)), y1 = Math.max(...pts.map((p) => p.hi));
    const yp = (y1 - y0 || 1) * 0.08;
    y0 -= yp; y1 += yp;
    // keep room above the best score for its label, however short the chart is
    const head = 24 / ph;
    y1 = Math.max(y1, (y1 - yp - head * y0) / (1 - head));
    const yOf = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * ph;
    const yTicks = niceTicksLin(y0, y1, 5).filter((v) => v >= y0 && v <= y1);

    // build static layers
    const front = paretoFrontier(onAxis, xd.higher);
    const frontIds = new Set(front.map((p) => p.id));
    const fx = front.map((p) => [xOf(p.x), yOf(p.y)]);
    const edge = xd.higher ? m.l : m.l + pw;
    let stair = '';
    let area = '';
    if (fx.length) {
      stair = `M${fx[0][0].toFixed(1)} ${fx[0][1].toFixed(1)}`;
      for (let i = 1; i < fx.length; i++) stair += `H${fx[i][0].toFixed(1)}V${fx[i][1].toFixed(1)}`;
      stair += `H${edge.toFixed(1)}`;
      area = `M${fx[0][0].toFixed(1)} ${(m.t + ph).toFixed(1)}V${fx[0][1].toFixed(1)}`;
      for (let i = 1; i < fx.length; i++) area += `H${fx[i][0].toFixed(1)}V${fx[i][1].toFixed(1)}`;
      area += `H${edge.toFixed(1)}V${(m.t + ph).toFixed(1)}Z`;
    }

    const grid = [];
    xTicks.forEach((v) => { const x = Math.round(xOf(v)) + 0.5; grid.push(`<line x1="${x}" x2="${x}" y1="${m.t}" y2="${m.t + ph}" class="g"/>`, `<line x1="${x}" x2="${x}" y1="${m.t + ph - 4}" y2="${m.t + ph}" class="tk"/>`, `<text x="${x}" y="${m.t + ph + 15}" class="tl" text-anchor="middle">${esc(xd.fmt(v))}</text>`); });
    yTicks.forEach((v) => { const y = Math.round(yOf(v)) + 0.5; grid.push(`<line x1="${m.l}" x2="${m.l + pw}" y1="${y}" y2="${y}" class="g"/>`, `<line x1="${m.l}" x2="${m.l + 4}" y1="${y}" y2="${y}" class="tk"/>`, `<text x="${m.l - 7}" y="${y}" class="tl" text-anchor="end" dominant-baseline="central">${esc(fmtT(v))}</text>`); });
    const compact = pw < 480;
    const cueL = xd.higher ? 'faster →' : '← cheaper';
    const axis = `
      <rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" class="frame"/>
      <text x="${compact ? (xd.higher ? m.l : m.l + pw) : m.l + pw / 2}" y="${H - 8}" class="al" text-anchor="${compact ? (xd.higher ? 'start' : 'end') : 'middle'}">${esc(xd.axis)}</text>
      <text x="${xd.higher ? m.l + pw : m.l}" y="${H - 8}" class="cue" text-anchor="${xd.higher ? 'end' : 'start'}">${cueL}</text>
      <text x="${m.l + 6}" y="${m.t + 12}" class="cue">better ↑</text>
      <text x="${12}" y="${m.t + ph / 2}" class="al" text-anchor="middle" transform="rotate(-90 12 ${m.t + ph / 2})">Score ×100</text>`;

    const clipW = REDUCED || !animate ? pw + 2 : 0;
    svgEl.innerHTML = `
      <defs><clipPath id="front-clip"><rect id="front-clip-r" x="${xd.higher ? m.l + pw - clipW : m.l - 1}" y="${m.t - 4}" width="${clipW}" height="${ph + 8}"/></clipPath></defs>
      <g class="grid">${grid.join('')}</g>
      <g clip-path="url(#front-clip)"><path class="dom" d="${area}"/><path class="front" d="${stair}"/></g>
      ${base ? `<g class="base"${slide ? '' : ' clip-path="url(#front-clip)"'}><line x1="${m.l}" x2="${m.l + pw}"/><text class="base-lbl" dominant-baseline="central"></text></g>` : ''}
      ${axis}
      <g class="pts"></g><g class="lbls"></g>`;
    const gPts = svgEl.querySelector('.pts');
    const gLbl = svgEl.querySelector('.lbls');

    // targets
    const R = 4.5;
    const targets = new Map(pts.map((p) => [p.id, { x: p.off ? (xd.higher ? m.l + pw : m.l) : xOf(p.x), y: yOf(p.y), lo: yOf(p.lo), hi: yOf(p.hi) }]));
    // labels: greedy candidate placement avoiding other labels, every marker and the frontier path
    // a marker's outer edge: frontier points wear a ring (r R+3, 1px stroke); the rest are about R+1 across
    const ringOf = (p) => (frontIds.has(p.id) ? R + 3.5 : R + 1.5);
    const boxes = pts.map((p) => { const t = targets.get(p.id), e = ringOf(p) + 1; return { x0: t.x - e, x1: t.x + e, y0: t.y - e, y1: t.y + e }; });
    const bars = pts.map((p) => { const t = targets.get(p.id); return { x0: t.x - 4, x1: t.x + 4, y0: Math.min(t.hi, t.y), y1: Math.max(t.lo, t.y) }; });
    const segs = [];
    for (let i = 0; i < fx.length; i++) {
      const xEnd = i + 1 < fx.length ? fx[i + 1][0] : edge;
      segs.push({ x0: Math.min(fx[i][0], xEnd), x1: Math.max(fx[i][0], xEnd), y0: fx[i][1] - 1.5, y1: fx[i][1] + 1.5 });
      if (i + 1 < fx.length) segs.push({ x0: fx[i + 1][0] - 1.5, x1: fx[i + 1][0] + 1.5, y0: Math.min(fx[i][1], fx[i + 1][1]), y1: Math.max(fx[i][1], fx[i + 1][1]) });
    }
    const placed = [{ x0: m.l, x1: m.l + 62, y0: m.t, y1: m.t + 19 }]; // the "better" cue
    const hit = (r, q) => !(r.x1 < q.x0 || q.x1 < r.x0 || r.y1 < q.y0 || q.y1 < r.y0);
    // the baseline's label sits on its line, at whichever end is clearest; the rest then keep off both
    let baseTo = null;
    if (base) {
      const t = targets.get(base.id), text = 'Bandpower', w = textW(text, 11, 600) / 1.08, inner = pw - w - 16;
      let bestScore = Infinity, x = 0, y = 0;
      [1, 0, 0.75, 0.5, 0.25].forEach((f, fi) => [-11, 11].forEach((dy, di) => {
        const cx = m.l + 8 + f * inner, cy = t.y + dy;
        const r = { x0: cx - 3, x1: cx + w + 3, y0: cy - 7, y1: cy + 7 };
        let score = fi * 4 + di * 2;
        if (r.y0 < m.t + 2 || r.y1 > m.t + ph - 2) score += 1000;
        boxes.forEach((q) => { if (hit(r, q)) score += 60; });
        pts.forEach((q) => { const z = targets.get(q.id); if (q !== base && hit(r, { x0: z.x - 4, x1: z.x + 4, y0: z.hi, y1: z.lo })) score += 15; });
        segs.forEach((q) => { if (hit(r, q)) score += 25; });
        if (score < bestScore) { bestScore = score; x = cx; y = cy; }
      }));
      baseTo = { y: t.y, lx: x, ly: y };
      svgEl.querySelector('.base-lbl').textContent = text;
      placed.push({ x0: x - 3, x1: x + w + 3, y0: y - 7, y1: y + 7 });
      segs.push({ x0: m.l, x1: m.l + pw, y0: t.y - 1, y1: t.y + 1 });
    }
    const placeBase = (s) => {
      const ln = svgEl.querySelector('.base line'), tx = svgEl.querySelector('.base-lbl');
      ln.setAttribute('y1', s.y.toFixed(2)); ln.setAttribute('y2', s.y.toFixed(2));
      tx.setAttribute('x', s.lx.toFixed(2)); tx.setAttribute('y', s.ly.toFixed(2));
    };
    const labelled = (p) => p !== base && (!compact || p.id === BASE_ID || frontIds.has(p.id));
    // [anchor, dx, dy] — E (default), N, NE, SE, S, W, NW, SW, then wider fallbacks
    const CANDS = [['start', 8, 0], ['middle', 0, -14], ['start', 6, -12], ['start', 6, 12], ['middle', 0, 15], ['end', -8, 0], ['end', -6, -12], ['end', -6, 12],
      ['start', 10, -24], ['start', 10, 24], ['end', -10, -24], ['end', -10, 24], ['middle', 0, -28], ['middle', 0, 29],
      ['start', 26, 0], ['end', -26, 0], ['start', 14, -38], ['start', 14, 38], ['end', -14, -38], ['end', -14, 38], ['middle', 0, -44], ['middle', 0, 44],
      ['start', 16, -56], ['middle', 0, -60], ['end', -16, -56], ['start', 18, -74], ['middle', 0, -78], ['start', 40, -30], ['start', 40, 30]];
    // nothing may sit on a marker: a label's outline keeps clear of every other point's edge too
    const onMarker = (r, q) => { const z = targets.get(q.id); return Math.hypot(clamp(z.x, r.x0, r.x1) - z.x, clamp(z.y, r.y0, r.y1) - z.y) < ringOf(q) + 2.5; };
    // a label's ink plus its 2px plot-coloured outline keeps this far off its own marker's edge, and off its error bar
    const GAP = 3.5;
    const lbls = pts.slice().sort((p1, p2) => ((frontIds.has(p2.id) ? 1 : 0) - (frontIds.has(p1.id) ? 1 : 0)) || (p2.y - p1.y)).map((p) => {
      const t = targets.get(p.id);
      const name = p.id === BASE_ID ? 'Bandpower' : p.m.model_name || p.id;
      const wt = p.id === BASE_ID ? 600 : isOurs(p.m.model_family) ? 650 : 520;
      const w = textW(name, 11, wt);
      const ink = textInk(name, 11, wt);
      const h = ink.up + ink.dn;
      const ring = ringOf(p) + GAP;
      const bar = { x0: t.x - 4 - GAP, x1: t.x + 4 + GAP, y0: Math.min(t.hi, t.y) - 0.5 - GAP, y1: Math.max(t.lo, t.y) + 0.5 + GAP };
      const rectAt = (anchor, x, y) => { const x0 = anchor === 'start' ? x : anchor === 'end' ? x - w : x - w / 2; return { x0, x1: x0 + w, y0: y - ink.up, y1: y + ink.dn }; };
      const clear = (r) => Math.hypot(clamp(t.x, r.x0, r.x1) - t.x, clamp(t.y, r.y0, r.y1) - t.y) >= ring && !hit(r, bar);
      let best = null, bestScore = Infinity;
      CANDS.forEach(([anchor, dx, dy], ci) => {
        // slide the label straight out along its direction until it clears the marker's ring and the error bar
        const d = Math.hypot(dx, dy) || 1, ux = dx / d, uy = dy / d;
        let x = t.x + dx, y = t.y + dy, r = rectAt(anchor, x, y);
        for (let k = 0; k < 80 && !clear(r); k++) { x += ux; y += uy; r = rectAt(anchor, x, y); }
        let score = ci * 0.6 + Math.max(0, Math.hypot(x - t.x, y - t.y) - d) * 0.15;
        if (r.x0 < m.l + 2 || r.x1 > m.l + pw - 2 || r.y0 < m.t + 2 || r.y1 > m.t + ph - 2) score += 1000;
        const pad = { x0: r.x0 - 1.5, x1: r.x1 + 1.5, y0: r.y0 - 1.5, y1: r.y1 + 1.5 };
        placed.forEach((q) => { if (hit(pad, q)) score += 100; });
        // and it should read as belonging to its own point: nearer to it than to any other marker
        const dOwn = Math.hypot(clamp(t.x, r.x0, r.x1) - t.x, clamp(t.y, r.y0, r.y1) - t.y);
        let amb = 0;
        pts.forEach((q) => {
          if (q === p) return;
          if (onMarker(r, q)) score += 100;
          const z = targets.get(q.id);
          const dq = Math.hypot(clamp(z.x, r.x0, r.x1) - z.x, clamp(z.y, r.y0, r.y1) - z.y);
          amb = Math.max(amb, dq < dOwn + 1 ? 45 : dq < dOwn * 1.5 + 4 ? 8 : 0);
        });
        score += amb;
        bars.forEach((q, qi) => { if (pts[qi] !== p && hit(r, q)) score += 12; });
        segs.forEach((q) => { if (hit(r, q)) score += 25; });
        if (score < bestScore) { bestScore = score; best = { id: p.id, name, w, anchor, x, y, h, r, ring: ringOf(p) }; }
      });
      const mustShow = frontIds.has(p.id) && !compact; // on phones a label that would overlap is dropped
      best.show = labelled(p) && (mustShow || bestScore < 60); // the rest name themselves on hover
      if (best.show) placed.push(best.r);
      return best;
    });
    const lblMap = new Map(lbls.map((l) => [l.id, l]));

    pts.forEach((p) => {
      const g = document.createElementNS(SVGNS, 'g');
      g.setAttribute('class', `pt${p.id === BASE_ID ? ' is-base' : ''}${frontIds.has(p.id) ? ' on-front' : ''}${(LB.scope === 'all' && p.n < fullN()) ? ' partial' : ''}`);
      g.dataset.id = p.id;
      g.setAttribute('role', 'img');
      g.setAttribute('aria-label', `${p.m.model_name}: ${p.y.toFixed(1)}`);
      g.innerHTML = `<line class="wh" x1="0" x2="0"/><line class="cap c1" x1="-4" x2="4"/><line class="cap c2" x1="-4" x2="4"/>
        <circle class="halo" r="${R + 3}"/><g class="gly">${glyph(p.m.model_family, isOurs(p.m.model_family) ? R + 0.75 : R)}</g><circle class="hit" r="${R + (TOUCH ? 10 : 6)}"/>`;
      g.addEventListener('pointerenter', (e) => { lbHover(p.id, true); showLbTip(p, xd, e); });
      g.addEventListener('pointermove', (e) => moveLbTip(e));
      g.addEventListener('pointerleave', (e) => { if (e.pointerType === 'touch') return; lbHover(null, true); hideLbTip(); });
      gPts.appendChild(g);
      const l = lblMap.get(p.id);
      const t = document.createElementNS(SVGNS, 'text');
      t.setAttribute('class', `pt-lbl${p.id === BASE_ID ? ' is-base' : isOurs(p.m.model_family) ? ' is-ours' : ''}${l.show ? '' : ' off'}`);
      t.dataset.id = p.id;
      t.setAttribute('text-anchor', l.anchor);
      t.setAttribute('dominant-baseline', 'central');
      t.textContent = l.name;
      gLbl.appendChild(t);
      p.g = g; p.t = t;
    });

    const place = (p, s, lab, a) => {
      p.g.setAttribute('transform', `translate(${s.x.toFixed(2)},${s.y.toFixed(2)})`);
      const wh = p.g.querySelector('.wh');
      wh.setAttribute('y1', (s.lo - s.y).toFixed(2)); wh.setAttribute('y2', (s.hi - s.y).toFixed(2));
      p.g.querySelector('.c1').setAttribute('y1', (s.lo - s.y).toFixed(2)); p.g.querySelector('.c1').setAttribute('y2', (s.lo - s.y).toFixed(2));
      p.g.querySelector('.c2').setAttribute('y1', (s.hi - s.y).toFixed(2)); p.g.querySelector('.c2').setAttribute('y2', (s.hi - s.y).toFixed(2));
      p.t.setAttribute('x', lab.x.toFixed(2)); p.t.setAttribute('y', lab.y.toFixed(2));
      p.t.setAttribute('opacity', a.toFixed(2));
    };
    const prev = LB.pos;
    const next = new Map();
    cancelAnimationFrame(LB.anim);
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      pts.forEach((p) => place(p, targets.get(p.id), lblMap.get(p.id), 1));
      if (baseTo) placeBase(baseTo);
      gLbl.querySelectorAll('.leader').forEach((n) => n.remove());
      pts.forEach((p) => {
        const l = lblMap.get(p.id), t = targets.get(p.id);
        if (!l || !l.show) return;
        const nx = clamp(t.x, l.r.x0, l.r.x1), ny = clamp(t.y, l.r.y0, l.r.y1);
        const d = Math.hypot(nx - t.x, ny - t.y);
        if (d <= l.ring + 9) return;
        const ux = (nx - t.x) / d, uy = (ny - t.y) / d;
        const ln = document.createElementNS(SVGNS, 'line');
        ln.setAttribute('class', 'leader');
        ln.dataset.id = p.id;
        ln.setAttribute('x1', (t.x + ux * (l.ring + 1.5)).toFixed(1)); ln.setAttribute('y1', (t.y + uy * (l.ring + 1.5)).toFixed(1));
        ln.setAttribute('x2', (nx - ux * 1.5).toFixed(1)); ln.setAttribute('y2', (ny - uy * 1.5).toFixed(1));
        gLbl.insertBefore(ln, gLbl.firstChild);
      });
      const r = $('front-clip-r');
      if (!r) return;
      if (REDUCED || !animate) { r.setAttribute('width', pw + 2); return; }
      const t0 = performance.now();
      const step = (now) => {
        const k = ease(Math.min(1, (now - t0) / 450));
        const w = k * (pw + 2);
        r.setAttribute('width', w.toFixed(1));
        if (xd.higher) r.setAttribute('x', (m.l + pw + 1 - w).toFixed(1));
        if (k < 1) LB.anim = requestAnimationFrame(step);
      };
      LB.anim = requestAnimationFrame(step);
      clearTimeout(LB.to2);
      LB.to2 = setTimeout(() => { const rr = $('front-clip-r'); if (rr) { rr.setAttribute('width', pw + 2); if (xd.higher) rr.setAttribute('x', m.l - 1); } }, 700);
    };
    pts.forEach((p) => next.set(p.id, { s: targets.get(p.id), l: lblMap.get(p.id) }));
    LB.pos = next;
    const baseFrom = LB.basePos || baseTo;
    LB.basePos = baseTo;
    if (animate && !REDUCED && prev.size) {
      const t0 = performance.now();
      const step = (now) => {
        const k = ease(Math.min(1, (now - t0) / 600));
        pts.forEach((p) => {
          const to = next.get(p.id), from = prev.get(p.id) || to;
          const s = { x: lerp(from.s.x, to.s.x, k), y: lerp(from.s.y, to.s.y, k), lo: lerp(from.s.lo, to.s.lo, k), hi: lerp(from.s.hi, to.s.hi, k) };
          const lab = { x: lerp(from.l.x, to.l.x, k), y: lerp(from.l.y, to.l.y, k) };
          place(p, s, lab, from.l.anchor === to.l.anchor ? 1 : Math.abs(1 - 2 * k));
          if (k > 0.5 && from.l.anchor !== to.l.anchor) p.t.setAttribute('text-anchor', to.l.anchor); else if (k <= 0.5) p.t.setAttribute('text-anchor', from.l.anchor || to.l.anchor);
        });
        if (baseTo) placeBase(Object.fromEntries(Object.keys(baseTo).map((q) => [q, lerp(baseFrom[q], baseTo[q], k)])));
        if (k < 1) LB.anim = requestAnimationFrame(step); else finish();
      };
      pts.forEach((p) => { const f = prev.get(p.id) || next.get(p.id); place(p, f.s, f.l, 1); });
      if (baseTo) placeBase(baseFrom);
      LB.anim = requestAnimationFrame(step);
      clearTimeout(LB.to);
      LB.to = setTimeout(() => { if (!done) { cancelAnimationFrame(LB.anim); finish(); } }, 900);
    } else finish();
    applyLbHighlight();
  }

  function showLbTip(p, xd, e) {
    const tip = $('lb-tip');
    const s = p.m.systems || {};
    const b = p.id !== BASE_ID && LB.models.find((mm) => mm.model_id === BASE_ID), bs = b && lbScore(b);
    const gap = bs ? p.y - bs.mean : null;
    tip.innerHTML = `<div class="t-k">${esc(p.m.model_family)} · ${esc(p.m.arch_type || '')}</div>
      <div class="t-n">${glyphSvg(p.m.model_family, 10)}${esc(p.m.model_name)}</div>
      <div class="t-g"><span>score</span><span>${p.y.toFixed(1)} [${p.lo.toFixed(1)}–${p.hi.toFixed(1)}]</span>
      ${gap != null ? `<span>vs bandpower</span><span>${gap < 0 ? '−' : '+'}${Math.abs(gap).toFixed(1)}</span>` : ''}
      <span>${esc(xd.label.toLowerCase())}</span><span>${esc(fmtAxis(p.x))} ${esc(xd.unit)}</span>
      <span>params</span><span>${esc(fmtAxis(s.param_count_m))} M</span>
      <span>tasks</span><span>${p.n}</span></div>`;
    tip.hidden = false;
    moveLbTip(e);
  }
  function moveLbTip(e) {
    const tip = $('lb-tip');
    if (tip.hidden) return;
    const r = $('pareto-wrap').getBoundingClientRect();
    let x = e.clientX - r.left, y = e.clientY - r.top;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    x = clamp(x, w / 2 + 4, r.width - w / 2 - 4);
    if (y - h - 16 < 0) y = y + h + 32;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }
  function hideLbTip() { const t = $('lb-tip'); if (t) t.hidden = true; }

  // ── Fig. 4 ──
  function renderScaling() {
    if (!LB.built) return;
    const svgEl = $('scaling');
    const wrap = $('scaling-wrap');
    const W = Math.max(260, wrap.clientWidth);
    const mate = $('pareto-wrap'), beside = wrap.getBoundingClientRect().left > mate.getBoundingClientRect().right;
    const H = beside ? paretoH(Math.max(300, mate.clientWidth)) : Math.round(clamp(W * 1.18, 300, 560)); // side by side: same height
    svgEl.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const models = LB.models.filter((mm) => mm.systems && Array.isArray(mm.systems.channel_scaling) && mm.systems.channel_scaling.length);
    if (!models.length) { svgEl.innerHTML = ''; return; }
    const buckets = [];
    models.forEach((mm) => mm.systems.channel_scaling.forEach((c) => { if (!buckets.includes(c.bucket)) buckets.push(c.bucket); }));
    const m = { l: 40, r: 14, t: 24, b: 34, gap: 34 };
    const pw = W - m.l - m.r;
    const panelH = (H - m.t - m.b - m.gap) / 2;
    const xOf = (i) => m.l + (buckets.length > 1 ? (i / (buckets.length - 1)) * pw : pw / 2);
    const panels = [
      { key: 'median_lat_b1_ms', label: 'Batch-1 latency (ms)', conv: (v) => v, top: m.t },
      { key: 'max_vram_train_mb', label: 'Peak train VRAM (GB)', conv: (v) => v / 1024, top: m.t + panelH + m.gap },
    ];
    const lines = []; // pixel geometry, for nearest-line picking
    let out = '';
    panels.forEach((P) => {
      const vals = models.flatMap((mm) => mm.systems.channel_scaling.map((c) => c[P.key]).filter((v) => v != null).map(P.conv));
      let lo = 0, hi = Math.max(...vals) * 1.08;
      const ticks = niceTicksLin(lo, hi, 4).filter((v) => v <= hi);
      const yOf = (v) => P.top + (1 - (v - lo) / (hi - lo)) * panelH;
      out += `<rect x="${m.l}" y="${P.top}" width="${pw}" height="${panelH}" class="frame"/>`;
      out += `<text x="${m.l}" y="${P.top - 8}" class="al">${esc(P.label)}</text>`;
      ticks.forEach((v) => { const y = Math.round(yOf(v)) + 0.5; out += `<line x1="${m.l}" x2="${m.l + pw}" y1="${y}" y2="${y}" class="g"/><text x="${m.l - 6}" y="${y}" class="tl" text-anchor="end" dominant-baseline="central">${esc(fmtAxis(v))}</text>`; });
      buckets.forEach((b, i) => { const x = Math.round(xOf(i)) + 0.5; out += `<line x1="${x}" x2="${x}" y1="${P.top}" y2="${P.top + panelH}" class="g"/><line x1="${x}" x2="${x}" y1="${P.top + panelH - 4}" y2="${P.top + panelH}" class="tk"/>`; });
      models.forEach((mm) => {
        const stone = FAMILY_SHAPE[mm.model_family] === 'triangle';
        const pts = buckets.map((b, i) => { const c = mm.systems.channel_scaling.find((z) => z.bucket === b); return c && c[P.key] != null ? [xOf(i), yOf(P.conv(c[P.key]))] : null; }).filter(Boolean);
        if (!pts.length) return;
        lines.push({ id: mm.model_id, top: P.top, pts });
        const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join('');
        const marks = (cls, draw) => `<g class="${cls}">${pts.map((p) => `<g transform="translate(${p[0].toFixed(1)},${p[1].toFixed(1)})">${draw}</g>`).join('')}</g>`;
        const lp = pts[pts.length - 1], pv = pts[pts.length - 2];
        // the name sits above the last marker; near the panel's top it moves beside it when the line climbs in, else below
        const nearTop = lp[1] - 17 < P.top + 2, climbs = pv && pv[1] - lp[1] > 12;
        const lx = nearTop && climbs ? lp[0] - 9 : lp[0] - 6, ly = !nearTop ? lp[1] - 9 : climbs ? lp[1] + 4 : lp[1] + 16;
        out += `<g class="sc-line${stone ? ' stone' : ''}${isOurs(mm.model_family) ? ' is-ours' : ''}" data-id="${esc(mm.model_id)}"><path d="${d}"/>${marks('m-off', glyph(mm.model_family, 1.9, '', stone ? T.ink3 : T.ink4))}${marks('m-on', glyph(mm.model_family, 3.6))}<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="end" class="sc-lbl">${esc(mm.model_name)}</text></g>`;
      });
    });
    const bl = (b) => String(b).replace(/ch$/, '').replace('-', '–');
    buckets.forEach((b, i) => { out += `<text x="${xOf(i)}" y="${H - m.b + 16}" class="tl" text-anchor="${i === 0 ? 'start' : i === buckets.length - 1 ? 'end' : 'middle'}">${esc(bl(b))}</text>`; });
    out += `<text x="${m.l + pw}" y="${H - 6}" class="al" text-anchor="end">channels</text>`;
    svgEl.innerHTML = out;
    LB.scale = { W, x0: m.l, x1: m.l + pw, panelH, lines };
    highlightScaling();
  }

  // Highlighting only toggles classes: rebuilding the SVG here would pull the line out from under the pointer.
  function highlightScaling() {
    const focus = LB.hover;
    const svgEl = $('scaling');
    svgEl.classList.toggle('has-focus', !!focus);
    svgEl.querySelectorAll('.sc-line').forEach((g) => {
      const on = g.dataset.id === focus;
      if (on && !g.classList.contains('on')) g.parentNode.appendChild(g); // draw on top
      g.classList.toggle('on', on);
    });
  }
  function segDist(px, py, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const t = clamp(((px - a[0]) * dx + (py - a[1]) * dy) / (dx * dx + dy * dy || 1), 0, 1);
    return Math.hypot(px - a[0] - t * dx, py - a[1] - t * dy);
  }
  // nearest line within reach of the pointer, so nobody has to land on a 1px stroke
  function pickScaling(e) {
    const g = LB.scale;
    if (!g) return null;
    const r = $('scaling').getBoundingClientRect();
    const k = g.W / (r.width || 1);
    const px = (e.clientX - r.left) * k, py = (e.clientY - r.top) * k;
    if (px < g.x0 - 10 || px > g.x1 + 10) return null;
    let best = null, bestD = 32;
    g.lines.forEach((l) => {
      if (py < l.top - 6 || py > l.top + g.panelH + 6) return;
      for (let i = 0; i < l.pts.length; i++) {
        const d = segDist(px, py, l.pts[Math.max(0, i - 1)], l.pts[i]);
        // lines cross and overlap: hold on to the current one unless another is clearly closer
        const eff = l.id === LB.hover ? d - 2 : d;
        if (eff < bestD) { bestD = eff; best = l.id; }
      }
    });
    return best;
  }
  function bindScaling() {
    const svgEl = $('scaling');
    svgEl.addEventListener('pointermove', (e) => {
      lbHover(pickScaling(e), true);
    });
    svgEl.addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch') { hideLbTip(); lbHover(pickScaling(e), true); } });
    svgEl.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') lbHover(null, true); });
  }

  // ── Radar: two models across the sub-domains ──
  const RD = { a: null, b: null, axes: [], cur: null, hover: -1, raf: 0 };
  function buildRadar() {
    const groups = new Map(); // atlas order, so neighbouring spokes share a field
    S.order.forEach((id) => {
      const b = S.byId.get(id);
      const k = `${b.field}|${b.subdomain}`;
      if (!groups.has(k)) groups.set(k, { name: b.subdomain, field: b.field, ids: [] });
      groups.get(k).ids.push(id);
    });
    RD.axes = [...groups.values()];
    const top = LB.models.slice().sort((x, y) => (lbScore(y) || { mean: -1 }).mean - (lbScore(x) || { mean: -1 }).mean);
    RD.a = top[0].model_id; // opens on the best model vs REVE-Large
    RD.b = (top.find((m) => m.model_id === REF_ID && m.model_id !== RD.a) || top[1] || top[0]).model_id;
    const opts = top.map((m) => `<option value="${esc(m.model_id)}">${esc(m.model_name)}</option>`).join('');
    ['a', 'b'].forEach((k) => {
      const sel = $(`rd-${k}`);
      sel.innerHTML = opts;
      dropdown(sel);
      sel.addEventListener('change', () => pickRadar(k, sel.value));
    });
    const svgEl = $('radar');
    svgEl.addEventListener('pointermove', (e) => {
      const r = svgEl.getBoundingClientRect();
      const x = e.clientX - r.left - r.width / 2, y = e.clientY - r.top - r.height / 2;
      hoverRadar(Math.round(((Math.atan2(x, -y) + TAU) % TAU) / (TAU / RD.axes.length)) % RD.axes.length);
    });
    svgEl.addEventListener('pointerleave', () => hoverRadar(-1));
    $('rd-rows').addEventListener('mouseover', (e) => { const tr = e.target.closest('tr'); hoverRadar(tr ? +tr.dataset.i : -1); });
    $('rd-rows').addEventListener('mouseleave', () => hoverRadar(-1));
  }
  function pickRadar(k, id) {
    const o = k === 'a' ? 'b' : 'a';
    if (RD[k] === id) return;
    if (RD[o] === id) RD[o] = RD[k]; // picking the other one swaps them
    RD[k] = id;
    renderRadar(true);
  }
  function hoverRadar(i) {
    if (RD.hover === i) return;
    RD.hover = i;
    $('radar').classList.toggle('has-hover', i >= 0);
    document.querySelectorAll('#radar [data-i], #rd-rows tr').forEach((el) => el.classList.toggle('on', +el.dataset.i === i));
  }
  function renderRadar(animate) {
    if (!LB.built) return;
    cancelAnimationFrame(RD.raf);
    const byId = (id) => LB.models.find((m) => m.model_id === id);
    const A = byId(RD.a), B = byId(RD.b);
    $('rd-a').value = RD.a; $('rd-b').value = RD.b;
    syncDropdown($('rd-a')); syncDropdown($('rd-b'));
    // Clean-Core: only tasks that are clean for both, so the two shapes always cover the same tasks
    const ok = (m, id) => { const z = m.per_task && m.per_task[id]; return !!(z && z[LB.track] && z[LB.track].mean != null && (LB.scope === 'all' || z.overlap === 'none_known')); };
    const vals = RD.axes.map((ax) => {
      const ids = ax.ids.filter((id) => ok(A, id) && ok(B, id));
      const mean = (m) => (ids.length ? (100 * ids.reduce((t, id) => t + m.per_task[id][LB.track].mean, 0)) / ids.length : null);
      return { a: mean(A), b: mean(B) };
    });

    // scores beside the chart
    $('rd-ha').textContent = A.model_name; $('rd-hb').textContent = B.model_name;
    const cell = (v, o) => (v == null ? '<td class="none">–</td>' : `<td class="${+v.toFixed(1) >= +o.toFixed(1) ? 'best' : ''}">${v.toFixed(1)}</td>`);
    $('rd-rows').innerHTML = RD.axes.map((ax, i) => `<tr data-i="${i}"${vals[i].a == null ? ' title="No task here is free of known pretraining overlap for both models"' : ''}><th scope="row"><i style="background:${fieldVar(ax.field)}"></i>${esc(ax.name)}</th>${cell(vals[i].a, vals[i].b)}${cell(vals[i].b, vals[i].a)}</tr>`).join('');

    // chart
    const svgEl = $('radar');
    const W = Math.max(280, $('radar-wrap').clientWidth);
    const small = W < 480;
    const R = Math.max(70, Math.min(W / 2 - (small ? 84 : 130), 205));
    const H = Math.round(2 * R + (small ? 92 : 104));
    const n = RD.axes.length, step = TAU / n;
    const P = (i, v) => { const r = (R * v) / 100, t = i * step; return [r * Math.sin(t), -r * Math.cos(t)]; };
    const xy = (p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`;
    svgEl.setAttribute('viewBox', `${-W / 2} ${-H / 2} ${W} ${H}`);
    let out = '';
    [25, 50, 75, 100].forEach((v) => { out += `<polygon class="ring${v === 100 ? ' rim' : ''}" points="${RD.axes.map((_, i) => xy(P(i, v))).join(' ')}"/>`; });
    RD.axes.forEach((ax, i) => {
      const e = P(i, 100);
      out += `<line class="spoke" data-i="${i}" x1="0" y1="0" x2="${e[0].toFixed(1)}" y2="${e[1].toFixed(1)}"/>`;
      // a short run of the field's colour along the rim ties each spoke to the atlas
      const t0 = (i - 0.42) * step, t1 = (i + 0.42) * step, r = R + 7;
      out += `<path class="fld" style="stroke:${fieldVar(ax.field)}" d="M${(r * Math.sin(t0)).toFixed(1)} ${(-r * Math.cos(t0)).toFixed(1)}A${r} ${r} 0 0 1 ${(r * Math.sin(t1)).toFixed(1)} ${(-r * Math.cos(t1)).toFixed(1)}"/>`;
      const s = Math.sin(i * step), c = -Math.cos(i * step), words = ax.name.split(' ');
      let lines = [ax.name];
      if (words.length > 1) {
        let best = Infinity;
        for (let k = 1; k < words.length; k++) {
          const l = [words.slice(0, k).join(' '), words.slice(k).join(' ')], m = Math.max(l[0].length, l[1].length);
          if (m < best) { best = m; lines = l; }
        }
      }
      const lh = small ? 11.5 : 13.5, lx = (R + 17) * s, ly = (R + 17) * c + (c * lh * (lines.length - 1)) / 2;
      out += `<text class="ax${vals[i].a == null ? ' off' : ''}" data-i="${i}" text-anchor="${Math.abs(s) < 0.15 ? 'middle' : s > 0 ? 'start' : 'end'}" font-size="${small ? 9.5 : 11.5}">${lines.map((l, k) => `<tspan x="${lx.toFixed(1)}" y="${(ly + (k - (lines.length - 1) / 2) * lh).toFixed(1)}" dominant-baseline="central">${esc(l)}</tspan>`).join('')}</text>`;
    });
    out += '<g class="sb"></g><g class="sa"></g>';
    [25, 50, 75, 100].forEach((v) => { out += `<text class="tl" x="4" y="${(-(R * v) / 100).toFixed(1)}" dominant-baseline="central">${v}</text>`; });
    svgEl.innerHTML = out;

    const draw = (vs) => ['b', 'a'].forEach((k) => {
      const full = vs.every((v) => v[k] != null);
      let d = '';
      if (full) d = `<path class="shape" d="M${vs.map((v, i) => xy(P(i, v[k]))).join('L')}Z"/>`;
      else vs.forEach((v, i) => { const j = (i + 1) % n; if (v[k] != null && vs[j][k] != null) d += `<path class="shape open" d="M${xy(P(i, v[k]))}L${xy(P(j, vs[j][k]))}"/>`; }); // a gap where nothing is comparable
      d += vs.map((v, i) => { if (v[k] == null) return ''; const p = P(i, v[k]); return `<circle data-i="${i}" class="${i === RD.hover ? 'on' : ''}" cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="${small ? 2.2 : 2.8}"/>`; }).join('');
      svgEl.querySelector(`.s${k}`).innerHTML = d;
    });
    const from = RD.cur;
    RD.cur = vals;
    const hov = RD.hover; RD.hover = -2; hoverRadar(hov);
    if (!animate || REDUCED || !from) { draw(vals); return; }
    const t0 = performance.now();
    const tick = (now) => {
      const t = clamp((now - t0) / 380, 0, 1), e = ease(t);
      RD.cur = vals.map((v, i) => { const f = from[i]; const mixv = (k) => (v[k] == null ? null : f[k] == null ? v[k] : lerp(f[k], v[k], e)); return { a: mixv('a'), b: mixv('b') }; });
      draw(RD.cur);
      if (t < 1) RD.raf = requestAnimationFrame(tick);
    };
    tick(t0);
  }

  // ── Table 2: model × benchmark ──
  const mxKeys = () => ['full', 'open', 'clinical', 'lite'].filter((k) => S.suites[k]);
  function buildMatrix() {
    $('mx-suite').innerHTML = mxKeys().map((k) => {
      const st = subsetR2(S.suites[k]);
      return `<button type="button" role="radio" data-k="${k}" aria-checked="${k === LB.suite}"${st && st.r2 != null ? ` data-tip="${esc(r2Tip(st, `${titleCase(k)} suite`))}"` : ''}>${esc(titleCase(k))}<span class="n">${S.suites[k].length}</span></button>`;
    }).join('');
    $('mx-suite').addEventListener('click', (e) => {
      const b = e.target.closest('button[data-k]');
      if (!b) return;
      LB.suite = b.dataset.k;
      LB.mxSort = null;
      $('mx-suite').querySelectorAll('button').forEach((x) => x.setAttribute('aria-checked', String(x === b)));
      renderMatrix();
    });
    $('mx-head').addEventListener('click', (e) => {
      const b = e.target.closest('button[data-col]');
      if (!b) return;
      LB.mxSort = LB.mxSort === b.dataset.col ? null : b.dataset.col;
      renderMatrix();
      const again = $('mx-head').querySelector(`button[data-col="${b.dataset.col}"]`);
      if (again) again.focus({ preventScroll: true });
    });
    const rows = $('mx-rows');
    const tip = $('mx-tip');
    rows.addEventListener('mouseover', (e) => {
      const tr = e.target.closest('tr[data-id]');
      lbHover(tr && !TOUCH ? tr.dataset.id : null, false);
      const td = e.target.closest('td[data-task]');
      if (!td) { tip.hidden = true; return; }
      const mm = LB.models.find((x) => x.model_id === tr.dataset.id);
      const b = S.byId.get(td.dataset.task);
      const z = mm.per_task[b.id], v = z[LB.track];
      tip.innerHTML = `<div class="t-k">${esc(b.short_name)} · ${esc(b.subdomain)}</div><div class="t-n">${esc(mm.model_name)}</div>
        <div class="t-g"><span>score</span><span>${(v.mean * 100).toFixed(1)} [${(v.ci95_low * 100).toFixed(1)}–${(v.ci95_high * 100).toFixed(1)}]</span><span>metric</span><span>${esc(mxMetric(b.id))}</span><span>pretrain overlap</span><span>${z.overlap === 'none_known' ? 'none known' : 'yes'}</span></div>`;
      tip.hidden = false;
      const box = $('mx-block').getBoundingClientRect(), c = td.getBoundingClientRect();
      const half = tip.offsetWidth / 2;
      tip.style.left = `${clamp(c.left + c.width / 2 - box.left, half, Math.max(half, box.width - half))}px`;
      tip.style.top = `${c.top - box.top + 8}px`;
    });
    rows.addEventListener('mouseleave', () => { tip.hidden = true; lbHover(null, false); });
    rows.closest('.table-wrap').addEventListener('scroll', () => { tip.hidden = true; }, { passive: true });
  }
  const mxMetric = (id) => String((LB.data.tasks[id] || {}).primary_metric || '').replace(/_/g, ' ');

  function renderMatrix() {
    if (!LB.built) return;
    $('mx-tip').hidden = true;
    const keys = mxKeys();
    const clean = LB.scope === 'clean_core';
    const score = (mm, id) => {
      const z = mm.per_task && mm.per_task[id];
      if (!z || !z[LB.track] || z[LB.track].mean == null || (clean && z.overlap !== 'none_known')) return null;
      return z[LB.track].mean * 100;
    };
    const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
    const ids = S.order.filter((id) => S.suites[LB.suite].includes(id));
    const fields = uniq(ids.map((id) => S.byId.get(id).field));
    const cols = [
      ...keys.map((k) => ({ key: `suite:${k}`, label: titleCase(k), suite: k, get: (mm) => mean(S.suites[k].map((id) => score(mm, id)).filter((v) => v != null)) })),
      ...ids.map((id, i) => { const b = S.byId.get(id); return { key: id, label: b.short_name, b, first: !i || S.byId.get(ids[i - 1]).field !== b.field, get: (mm) => score(mm, id) }; }),
    ];
    cols.forEach((c) => {
      c.v = new Map(LB.models.map((mm) => [mm.model_id, c.get(mm)]));
      const vs = [...c.v.values()].filter((v) => v != null);
      c.lo = Math.min(...vs); c.hi = Math.max(...vs);
    });
    const sortKey = LB.mxSort || `suite:${LB.suite}`;
    const sc = cols.find((c) => c.key === sortKey);
    const val = (mm) => { const v = sc.v.get(mm.model_id); return v == null ? -1 : v; };
    const models = LB.models.slice().sort((a, b) => val(b) - val(a));

    const th = (c) => `<th scope="col" class="${c.suite ? 'mx-s' : 'mx-b'}${c.first ? ' first' : ''}${c.suite === LB.suite ? ' cur' : ''}"${c.key === sortKey ? ' aria-sort="descending"' : ''}><button type="button" data-col="${esc(c.key)}" title="Sort by ${esc(c.b ? c.b.name : `${c.label} suite mean`)}"><span>${esc(c.label)}</span></button></th>`;
    $('mx-head').innerHTML = `<tr class="mx-g"><th class="mx-m"></th><th colspan="${keys.length}" scope="colgroup">Suite mean</th>${fields.map((f) => `<th class="first" scope="colgroup" colspan="${ids.filter((id) => S.byId.get(id).field === f).length}" style="--c:${fieldColor(f)}" title="${esc(f)}">${esc(f)}</th>`).join('')}</tr>
      <tr class="mx-c"><th scope="col" class="mx-m">Model</th>${cols.map(th).join('')}</tr>`;
    $('mx-rows').innerHTML = models.map((mm) => `<tr data-id="${esc(mm.model_id)}"><td class="mx-m"><div class="mdl">${glyphSvg(mm.model_family, 10)}<b>${esc(mm.model_name)}</b></div></td>${cols.map((c) => {
      const v = c.v.get(mm.model_id);
      const cls = `${c.suite ? 'mx-s' : 'mx-b'}${c.first ? ' first' : ''}${c.suite === LB.suite ? ' cur' : ''}`;
      if (v == null) return `<td class="${cls} none"${c.b ? ' title="Known pretraining overlap, excluded from Clean-Core"' : ''}>–</td>`;
      const k = (v - c.lo) / (c.hi - c.lo || 1);
      const bg = c.b ? ` style="background:${alpha(fieldColor(c.b.field), (0.4 * k * k).toFixed(3))}"` : '';
      return `<td class="${cls}${v >= c.hi - 1e-9 ? ' best' : ''}"${c.b ? ` data-task="${esc(c.b.id)}"` : ''}${bg}>${v.toFixed(1)}</td>`;
    }).join('')}</tr>`).join('');
    applyLbHighlight();
  }

  // ── Table ──
  function renderLbTable() {
    if (!LB.built) return;
    const rows = LB.models.map((mm) => {
      const sc = lbScore(mm);
      const s = mm.systems || {};
      const w = mm.paired_wilcoxon && mm.paired_wilcoxon[REF_ID] && mm.paired_wilcoxon[REF_ID][LB.track];
      return {
        m: mm, sc,
        mean: sc ? sc.mean : -Infinity,
        p: w ? w.p : null,
        params: s.param_count_m, hours: s.total_bench_wall_hours,
        vram: s.max_vram_train_mb != null ? s.max_vram_train_mb / 1024 : null,
        lat: s.median_lat_b1_p50_ms,
        name: (mm.model_name || '').toLowerCase(),
      };
    });
    const rankOrder = rows.slice().sort((a, b) => b.mean - a.mean);
    rankOrder.forEach((r, i) => { r.rank = i + 1; });
    const k = LB.sort.key, d = LB.sort.dir;
    const val = (r) => (r[k] == null || r[k] === -Infinity ? (d > 0 ? Infinity : -Infinity) : r[k]);
    rows.sort((a, b) => { const x = val(a), y = val(b); return x < y ? -d : x > y ? d : a.rank - b.rank; });

    // shared CI domain
    const los = rows.filter((r) => r.sc).map((r) => r.sc.lo), his = rows.filter((r) => r.sc).map((r) => r.sc.hi);
    const dLo = Math.floor(Math.min(...los)), dHi = Math.ceil(Math.max(...his));
    const pos = (v) => (100 * (v - dLo)) / (dHi - dLo || 1);
    // field domain
    const fieldsOrder = FIELD_ORDER.filter((f) => LB.models.some((mm) => mm.fields && mm.fields[LB.track] && mm.fields[LB.track][f]));
    const fv = LB.models.flatMap((mm) => fieldsOrder.map((f) => { const z = mm.fields && mm.fields[LB.track] && mm.fields[LB.track][f]; return z && z.mean != null ? z.mean * 100 : null; })).filter((v) => v != null);
    const fLo = Math.min(...fv), fHi = Math.max(...fv);
    const N = fullN();

    const arrow = (key) => (LB.sort.key === key ? `<i class="ar">${LB.sort.dir > 0 ? '▲' : '▼'}</i>` : '');
    const tbl = $('lb-head').closest('table');
    if (!tbl.querySelector('colgroup')) {
      tbl.insertAdjacentHTML('afterbegin', '<colgroup><col class="c-rk"><col class="c-mdl"><col class="c-ci"><col class="c-sc"><col class="c-p"><col class="c-f"><col class="c-par"><col class="c-sys"><col class="c-sys"><col class="c-sys"></colgroup>');
    }
    const th = (key, label, cls = '', tip = '') => `<th scope="col" class="${cls}"${key ? ` data-sort="${key}" tabindex="0"` : ''}${tip ? ` data-tip="${esc(tip)}"` : ''}>${label}</th>`;
    const num = (key, label) => th(key, `${arrow(key)}${label}`, 'num', LB_TIPS[key]); // arrow first, so the label stays flush with its numbers
    $('lb-head').innerHTML = th('', '#', 'sticky-1')
      + th('name', `Model${arrow('name')}`, 'sticky-2')
      + th('mean', 'Score', 'ci-h', LB_TIPS.score)
      + th('mean', `<span class="ci-num"><span data-tip="${esc(LB_TIPS.mean)}">Mean${arrow('mean')}</span><span data-tip="${esc(LB_TIPS.ci)}">95% CI</span></span>`, 'sc-h')
      + num('p', 'p vs REVE-L')
      + th('', 'Fields', 'f-h', LB_TIPS.fields)
      + num('params', 'Params (M)') + num('hours', 'Hours') + num('vram', 'VRAM (GB)') + num('lat', 'Latency (ms)');
    $('lb-rows').innerHTML = rows.map((r) => {
      const mm = r.m;
      const isRef = mm.model_id === REF_ID;
      const partial = r.sc && LB.scope === 'all' && r.sc.n < N;
      const nChip = r.sc && (partial ? `<span class="chip-n" data-tip="Scored on fewer tasks; the rest are still running.">†${r.sc.n}/${N}</span>` : LB.scope === 'clean_core' ? `<span class="chip-n plain">n=${r.sc.n}</span>` : '');
      const ci = r.sc ? `<div class="ci${partial ? ' partial' : ''}${isOurs(mm.model_family) ? ' is-ours' : mm.model_id === BASE_ID ? ' is-base' : ''}"><span class="ci-bar" style="left:${pos(r.sc.lo).toFixed(2)}%;width:${(pos(r.sc.hi) - pos(r.sc.lo)).toFixed(2)}%"></span><span class="ci-mean" style="left:${pos(r.sc.mean).toFixed(2)}%"></span></div>` : '—';
      const scTxt = r.sc ? `<span class="ci-num"><b>${r.sc.mean.toFixed(1)}</b><small>${r.sc.lo.toFixed(1)}–${r.sc.hi.toFixed(1)}</small></span>${nChip ? `<br>${nChip}` : ''}<div class="sm" aria-hidden="true">${ci}</div>` : '—';
      const fb = fieldsOrder.map((f) => {
        const z = mm.fields && mm.fields[LB.track] && mm.fields[LB.track][f];
        if (!z || z.mean == null) return '<i class="fb none"></i>';
        const v = z.mean * 100;
        const h = 3 + (19 * (v - fLo)) / (fHi - fLo || 1);
        return `<i class="fb" style="height:${h.toFixed(1)}px;background:${fieldColor(f)}" data-tip="${esc(f)} · ${v.toFixed(1)}"></i>`;
      }).join('');
      const pCls = r.p != null && r.p < 0.05 ? 'sig' : 'ns';
      return `<tr data-id="${esc(mm.model_id)}">
        <td class="num sticky-1 rk${r.rank === 1 ? ' first' : ''}">${r.sc ? r.rank : '—'}</td>
        <td class="sticky-2"><div class="mdl">${glyphSvg(mm.model_family, 11)}<div><b>${esc(mm.model_name)}</b><code>${esc(mm.arch_type || mm.model_family)}</code></div></div></td>
        <td class="ci-td">${ci}</td>
        <td class="sc-td">${scTxt}</td>
        <td class="num ${pCls}">${isRef ? '<span class="ref">REF</span>' : esc(fmtP(r.p))}</td>
        <td class="f-td"><span class="fbars">${fb}</span></td>
        <td class="num">${esc(r.params != null ? (r.params < 1 ? r.params.toFixed(2) : r.params < 10 ? r.params.toFixed(1) : Math.round(r.params).toLocaleString('en-US')) : '—')}</td>
        <td class="num">${esc(r.hours != null ? r.hours.toFixed(1) : '—')}</td>
        <td class="num">${esc(r.vram != null ? r.vram.toFixed(1) : '—')}</td>
        <td class="num">${esc(r.lat != null ? r.lat.toFixed(1) : '—')}</td>
      </tr>`;
    }).join('');
    applyLbHighlight();
  }

  // ═════════════════════════ CLINICAL STRESS TESTS ═════════════════════════
  // One ranked row per model. Lateralization: hollow = frozen (T1), filled = fine-tuned (T3).
  // The ICU tests: one fine-tuned score each, on a shared R² axis so the two can be compared.
  const CL_URL = './data/clinical.json';
  // the six qEEG measures both ICU tests recover, and the four datasets they come from
  const CL_QEEG = { name: 'Recovers', tip: 'Six standard quantitative EEG (qEEG) measures, computed on the intact, clean recording. The model predicts all six at once; the score is their average R².', chips: [
    ['log_adr', 'Alpha/delta', 'log₁₀ of alpha (8–13 Hz) over delta (1–4 Hz) power. A bedside ICU marker of slowing, and of delayed ischemia after a brain bleed.'],
    ['log_theta_beta', 'Theta/beta', 'log₁₀ of theta (4–8 Hz) over beta (13–30 Hz) power. Tracks drowsiness, sedation depth and encephalopathy.'],
    ['log_slow_fast', 'Slow/fast', 'log₁₀ of slow (delta + theta) over fast (alpha + beta) power. A broad measure of diffuse slowing, as in coma or deep anesthesia.'],
    ['ai_adr_mca', 'MCA asymmetry', 'Alpha/delta ratio over the left middle cerebral artery territory against the right (F7 T3 C3 P3 vs F8 T4 C4 P4). Flags a one-sided stroke or vasospasm.'],
    ['pdbsi', 'Symmetry index', 'Pairwise brain symmetry index: the left–right power difference over 8 electrode pairs, 1–25 Hz. 0 is symmetric; high values suggest a stroke, a mass or one-sided seizures.'],
    ['slow_focal', 'Focal slowing', 'The slowest of 11 brain regions minus the median region. Separates a focal lesion from slowing everywhere, as under sedation.'],
  ] };
  const CL_DATA = { name: 'Data', tip: '4 clinical datasets, 2,225 patients. None comes from the TUH corpus that many EEG models are pretrained on.', chips: [
    ['hms-6', 'HMS', '1,050 critically ill ICU patients, with seizures and periodic and rhythmic patterns.'],
    ['nmt-abnormal', 'NMT', '1,073 hospital patients with normal and abnormal routine EEGs.'],
    ['adftd', 'ADFTD', "88 people with Alzheimer's disease, frontotemporal dementia or neither. Dementia slows the EEG."],
    ['siena', 'Siena', '14 epilepsy patients in long-term monitoring, with one-sided seizure activity.'],
  ] };
  const CL_TESTS = [
    { k: 'lat', label: 'Lateralization', short: 'Laterality', pair: true, get: (m) => (m.lat_t3 != null ? m.lat_t3 * 100 : null), t1: (m) => (m.lat_t1 != null ? m.lat_t1 * 100 : null), fmt: (v) => v.toFixed(1), unit: 'AUROC',
      what: 'Classify a 10 s window as lateralized (one hemisphere) or generalized (both), or as left vs right. 3 binary tasks with clinician labels, 1,234 patients, 5 patient-disjoint folds, scored by AUROC.',
      why: 'Lateralized patterns indicate a focal lesion such as a stroke; generalized ones a diffuse cause such as metabolic encephalopathy.',
      groups: [{ name: 'Tasks', tip: 'Each window is 10 s of 19-channel EEG. Patients in the test fold never appear in training.', chips: [
        ['hms_lat_pd', 'LPD vs GPD', 'Periodic discharges on one side or both. 353 ICU patients. One-sided ones point to focal injury such as stroke or encephalitis; two-sided ones to diffuse injury such as after cardiac arrest.'],
        ['hms_lat_rda', 'LRDA vs GRDA', 'Rhythmic slow (delta) activity on one side or both. 842 ICU patients. One-sided LRDA carries a high seizure risk; two-sided GRDA is usually diffuse slowing.'],
        ['nmt_event_side', 'Left vs right', 'Which hemisphere a clinician-marked abnormality is on. 39 hospital patients, routine EEG.'],
      ] }] },
    { k: 'dropout', label: 'Electrode dropout', short: 'Dropout', get: (m) => m.dropout, fmt: (v) => v.toFixed(3), unit: 'R²', icu: true,
      what: '9 of the 19 electrodes are zeroed in every window, and in at least 3 left–right pairs only one side survives. From the remaining 10, the model regresses 6 qEEG measures computed on the intact recording. Score: R², averaged over the 6 measures and 4 datasets.',
      why: 'ICU electrodes detach or are omitted around drains and wounds, and asymmetry measures need both electrodes of a pair.',
      groups: [CL_QEEG, CL_DATA] },
    { k: 'artifact', label: 'ICU artifacts', short: 'Artifacts', get: (m) => m.artifact, fmt: (v) => v.toFixed(3), unit: 'R²', icu: true,
      what: 'Recorded artifacts from the TUH Artifact Corpus are added to each clean window at 0–5 dB SNR, so the artifact is 56–100% as loud as the EEG. The model regresses the same 6 qEEG measures of the clean recording. Score: mean R².',
      why: 'Blinks produce 1–4 Hz waves that read as slowing, and a popping electrode reads as a one-sided asymmetry.',
      groups: [{ name: 'Artifacts', tip: 'Recorded artifacts from the TUH Artifact Corpus (TUAR), aligned to the same 19 electrodes. Half the windows splice two kinds back to back.', chips: [
        ['eyem', 'Eye movement', 'Blinks and eye movements: large 1–4 Hz waves at the front of the head that look like slowing.'],
        ['musc', 'Muscle', 'Jaw and forehead tension: broadband 15–45 Hz noise over the temporal and frontal electrodes.'],
        ['elpp', 'Electrode pops', 'Loose leads and poor contact: sharp jumps on single channels that fake a one-sided difference.'],
        ['chew_shiv', 'Chewing & shivering', 'Rhythmic bursts, common in feverish or post–cardiac arrest patients, that can mimic seizures.'],
      ] }, CL_DATA] },
  ];
  const CL = { data: null, test: 'lat', built: false, seen: false, rows: new Map(), order: [], geo: null, raf: 0, hover: null, pin: false };
  const CL_PHONE_ROWS = 12;

  async function initClinical() {
    const sec = $('stress');
    if (!sec) return;
    try {
      const res = await fetch(CL_URL, { cache: 'no-cache' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      CL.data = await res.json();
    } catch (e) { sec.hidden = true; return; }
    if (!CL.data || !Array.isArray(CL.data.models) || !CL.data.models.length) { sec.hidden = true; return; }
    $('cl-test').innerHTML = CL_TESTS.map((t) => `<button type="button" role="radio" data-c="${t.k}" aria-checked="${t.k === CL.test}"><span class="l-w">${esc(t.label)}</span><span class="l-n">${esc(t.short)}</span></button>`).join('');
    $('cl-test').addEventListener('click', (e) => {
      const b = e.target.closest('button[data-c]');
      if (!b || b.dataset.c === CL.test) return;
      $('cl-test').querySelectorAll('button').forEach((x) => x.setAttribute('aria-checked', String(x === b)));
      CL.test = b.dataset.c;
      hideClTip(); clHover(null);
      renderClinical(true);
    });
    const svgEl = $('cl-chart');
    svgEl.addEventListener('pointermove', (e) => { if (e.pointerType === 'touch') return; const id = pickClRow(e); clHover(id); id ? showClTip(id, e) : hideClTip(); });
    svgEl.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') { clHover(null); hideClTip(); } });
    svgEl.addEventListener('pointerdown', (e) => { if (e.pointerType !== 'touch') return; const id = pickClRow(e); clHover(id); id ? showClTip(id, e) : hideClTip(); });
    document.addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch' && !(e.target.closest && e.target.closest('#cl-chart'))) { clHover(null); hideClTip(); } });
    // phones: the button under the chart shows the rows past the first dozen
    const more = $('cl-more');
    if (more) more.addEventListener('click', () => { // closing keeps the button under the finger
      if ($('cl-plate').classList.contains('all')) renderClinical(true);
      else keepPut(more, () => renderClinical(false));
    });
    if ('ResizeObserver' in window) {
      let w = 0;
      new ResizeObserver(() => { const nw = $('cl-wrap').clientWidth; if (nw !== w) { w = nw; requestAnimationFrame(() => renderClinical(false)); } }).observe($('cl-wrap'));
    } else window.addEventListener('resize', () => renderClinical(false));
    CL.built = true;
    renderClinical(false);
    // the rows sweep in the first time the chart scrolls into view
    if ('IntersectionObserver' in window && !REDUCED) {
      const io = new IntersectionObserver((es) => { if (es.some((x) => x.isIntersecting)) { io.disconnect(); CL.seen = true; renderClinical(true); } }, { threshold: 0.12 });
      io.observe($('cl-wrap'));
    } else { CL.seen = true; renderClinical(false); }
  }

  const clTest = () => CL_TESTS.find((t) => t.k === CL.test) || CL_TESTS[0];
  const clRanked = (t) => CL.data.models.filter((m) => t.get(m) != null).sort((a, b) => t.get(b) - t.get(a));
  const clKind = (m) => (m.model_id === BASE_ID ? 'is-base' : isOurs(m.model_family) ? 'is-ours' : FAMILY_SHAPE[m.model_family] === 'triangle' ? 'is-stone' : '');

  // fitted to the rows on show, so a phone's first dozen get the whole width
  function clDomain(t, rows) {
    if (t.icu) { // one axis for both ICU tests
      const top = Math.max(...CL.data.models.flatMap((m) => [m.dropout, m.artifact]).filter((v) => v != null));
      const low = Math.min(...rows.flatMap((m) => [m.dropout, m.artifact]).filter((v) => v != null));
      return [Math.min(0, Math.floor(low * 10) / 10), Math.ceil(top * 10) / 10];
    }
    const vs = rows.flatMap((m) => [t.get(m), t.t1 ? t.t1(m) : null]).filter((v) => v != null);
    return [Math.floor(Math.min(...vs) / 5) * 5, Math.ceil(Math.max(...vs) / 5) * 5];
  }

  function renderClinical(animate) {
    if (!CL.built) return;
    const t = clTest();
    const svgEl = $('cl-chart'), wrap = $('cl-wrap');
    svgEl.classList.toggle('icu', !!t.icu);
    const W = Math.max(300, wrap.clientWidth);
    const phone = W < 560;
    const ranked = clRanked(t);
    const open = $('cl-plate').classList.contains('all');
    const limit = phone && !open ? Math.min(CL_PHONE_ROWS, ranked.length) : ranked.length;
    const more = $('cl-more');
    if (more) { more.hidden = ranked.length <= CL_PHONE_ROWS; $('cl-n').textContent = ranked.length; }
    const RH = phone ? 24 : 21;
    const nm = (mm) => (phone && mm.model_id === BASE_ID ? 'Bandpower' : mm.model_name); // the long name does not fit beside a phone's chart
    const nameW = Math.ceil(Math.max(...CL.data.models.map((mm) => textW(nm(mm), 12, isOurs(mm.model_family) ? 650 : 520)))) + (phone ? 16 : 22);
    const m = { l: nameW, r: phone ? 50 : 62, t: 30, b: 10 };
    const pw = W - m.l - m.r;
    const H = m.t + limit * RH + m.b;
    const [lo, hi] = clDomain(t, ranked.slice(0, limit));
    const xOf = (v) => m.l + ((v - lo) / (hi - lo)) * pw;
    const ticks = niceTicksLin(lo, hi, phone ? 3 : 6).filter((v) => v >= lo - 1e-9 && v <= hi + 1e-9);
    const fmtTick = (v) => (t.icu ? (Math.abs(v) < 1e-9 ? '0' : v.toFixed(1)) : String(Math.round(v)));
    renderClKey(t, ranked.length);
    const about = $('cl-about');
    if (!about.children.length) { // all three are laid out in one cell, so the tallest sets the height and nothing below jumps
      about.innerHTML = CL_TESTS.map((x) => `<div class="cl-panel" data-k="${x.k}"><p class="cl-blurb"><span class="cl-what">${esc(x.what)}</span> <span class="cl-why">${esc(x.why)}</span></p><div class="cl-parts">${
        x.groups.map((g) => `<p class="cl-grp"><span class="cl-gk" tabindex="0" data-tip="${esc(g.tip)}">${esc(g.name)}</span><span class="cl-items">${g.chips.map(([, l, tip]) => `<span class="cl-chip" tabindex="0" data-tip="${esc(tip)}">${esc(l)}</span>`).join('')}</span></p>`).join('')}</div></div>`).join('');
    }
    about.querySelectorAll('.cl-panel').forEach((el) => { const on = el.dataset.k === t.k; el.classList.toggle('on', on); el.inert = !on; el.setAttribute('aria-hidden', String(!on)); });

    // the frame: grid, ticks along the top, the unit at the top right
    let axis = '';
    ticks.forEach((v) => {
      const x = Math.round(xOf(v)) + 0.5;
      axis += `<line x1="${x}" x2="${x}" y1="${m.t - 4}" y2="${H - m.b}" class="${t.icu && Math.abs(v) < 1e-9 ? 'zero' : 'g'}"/><text x="${x}" y="${m.t - 10}" class="tl" text-anchor="middle">${esc(fmtTick(v))}</text>`;
    });
    axis += `<text x="${W - 10}" y="${m.t - 10}" class="al" text-anchor="end">${esc(t.unit)}</text>`;

    // targets: where each row goes; rows that leave fade where they are
    const tgt = new Map();
    ranked.forEach((mm, i) => {
      const v = t.get(mm), shown = i < limit;
      const y = m.t + (shown ? i : limit) * RH + RH / 2;
      tgt.set(mm.model_id, { y, a: xOf(t.pair ? t.t1(mm) : clamp(0, lo, hi)), b: xOf(v), ring: t.pair ? 1 : 0, op: shown ? 1 : 0, val: t.fmt(v) });
    });
    const fresh = !CL.geo || CL.geo.W !== W || CL.geo.RH !== RH || CL.geo.nameW !== nameW;
    if (fresh) { // rebuild the rows; geometry is then only moved
      const old = CL.rows;
      CL.rows = new Map();
      let rows = '';
      CL.data.models.forEach((mm) => {
        rows += `<g class="cl-row ${clKind(mm)}" data-id="${esc(mm.model_id)}"><rect class="band" x="0" y="${-RH / 2}" width="${W}" height="${RH}"/><text class="cl-name" x="${m.l - (phone ? 10 : 14)}" y="0" text-anchor="end" dominant-baseline="central">${esc(nm(mm))}</text><line class="stem" y1="0" y2="0"/><circle class="t1" r="3.6"/><circle class="t3" r="4.4"/><text class="cl-val" x="${W - 10}" y="0" text-anchor="end" dominant-baseline="central"></text></g>`;
      });
      svgEl.innerHTML = `<g class="cl-axis">${axis}</g><g class="cl-rows">${rows}</g>`;
      svgEl.querySelectorAll('.cl-row').forEach((g) => {
        const id = g.dataset.id, prev = old.get(id);
        CL.rows.set(id, { g, band: g.children[0], stem: g.children[2], t1: g.children[3], t3: g.children[4], val: g.children[5], cur: prev ? { ...prev.cur } : null });
      });
    } else svgEl.querySelector('.cl-axis').innerHTML = axis;
    CL.geo = { W, RH, nameW, top: m.t, limit, H };
    CL.order = ranked.slice(0, limit).map((mm) => mm.model_id);

    // before the chart has been seen, everything waits at the left edge
    const start = (id) => { const g = tgt.get(id); return g ? { y: g.y, a: m.l, b: m.l, ring: 0, op: 0 } : { y: H, a: m.l, b: m.l, ring: 0, op: 0 }; };
    const goal = (id) => {
      if (!CL.seen) return start(id);
      const g = tgt.get(id);
      if (g) return { y: g.y, a: g.a, b: g.b, ring: g.ring, op: g.op };
      const r = CL.rows.get(id), c = r && r.cur; // not in this test: fade out in place
      return c ? { ...c, op: 0 } : start(id);
    };
    CL.rows.forEach((r, id) => {
      const g = tgt.get(id);
      if (g) r.val.textContent = g.val;
      r.g.classList.toggle('gone', !g || g.op === 0);
      if (!r.cur) r.cur = start(id);
    });
    const prevH = svgEl.viewBox.baseVal && svgEl.viewBox.baseVal.height;
    const setH = (h) => { svgEl.setAttribute('viewBox', `0 0 ${W} ${h}`); svgEl.setAttribute('height', h); };
    const apply = (r, s) => {
      r.g.setAttribute('transform', `translate(0,${s.y.toFixed(2)})`);
      r.g.style.opacity = s.op.toFixed(3);
      r.stem.setAttribute('x1', s.a.toFixed(2)); r.stem.setAttribute('x2', s.b.toFixed(2));
      r.t1.setAttribute('cx', s.a.toFixed(2)); r.t1.style.opacity = s.ring.toFixed(3);
      r.t3.setAttribute('cx', s.b.toFixed(2));
    };
    cancelAnimationFrame(CL.raf);
    if (!animate || REDUCED || document.hidden) {
      setH(H);
      CL.rows.forEach((r, id) => { r.cur = goal(id); apply(r, r.cur); });
      applyClHighlight();
      return;
    }
    // tween: each row leaves a beat after the one above it
    setH(Math.max(prevH || 0, H));
    const jobs = [];
    const idx = new Map(ranked.map((mm, i) => [mm.model_id, i]));
    CL.rows.forEach((r, id) => jobs.push({ r, from: { ...r.cur }, to: goal(id), delay: Math.min(idx.has(id) ? idx.get(id) : 0, 24) * (CL.seen && !fresh ? 12 : 16) }));
    const DUR = 560, t0 = performance.now();
    const ease = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
    const step = (now) => {
      let busy = false;
      jobs.forEach((j) => {
        const p = clamp((now - t0 - j.delay) / DUR, 0, 1);
        if (p < 1) busy = true;
        const e = ease(p), s = {};
        for (const k in j.to) s[k] = j.from[k] + (j.to[k] - j.from[k]) * e;
        j.r.cur = s;
        apply(j.r, s);
      });
      if (busy) CL.raf = requestAnimationFrame(step);
      else { setH(H); CL.raf = 0; }
    };
    CL.raf = requestAnimationFrame(step);
    applyClHighlight();
  }

  function renderClKey(t, n) {
    const mark = (cls) => `<svg class="gl" width="11" height="11" viewBox="-5.5 -5.5 11 11" aria-hidden="true"><circle class="${cls}" r="${cls === 't1' ? 3.6 : 4.4}"/></svg>`;
    let left = '';
    if (t.pair) left += `<span data-tip="${esc(LB_TIPS.T1_frozen_linear)}">${mark('t1')}Frozen (T1)</span>`;
    left += `<span data-tip="${esc(LB_TIPS.T3_finetune_e2e)}">${mark('t3')}Fine-tuned (T3)</span>`;
    const info = CL.data.tests && CL.data.tests[t.k] || {};
    let right = '';
    if (info.pigmark_r != null) right = `<span class="cl-r" data-tip="${esc(`Across the ${info.pigmark_n} models with both scores, this test ranks models much like the PigMark average does (fine-tuned, T3): Pearson r = ${info.pigmark_r.toFixed(2)}.`)}">Tracks PigMark · r ${info.pigmark_r.toFixed(2)}</span>`;
    else if (info.partial) {
      const all = CL.data.models.filter((mm) => mm.dropout != null).length;
      right = `<span class="cl-r" data-tip="The other models are still running.">${n} of ${all} models so far</span>`;
    }
    $('cl-key').innerHTML = `<p class="cl-legend">${left}</p>${right}`;
  }

  function pickClRow(e) {
    const g = CL.geo;
    if (!g) return null;
    const r = $('cl-chart').getBoundingClientRect();
    const py = (e.clientY - r.top) * (g.W / (r.width || 1));
    const i = Math.floor((py - g.top) / g.RH);
    return i >= 0 && i < CL.order.length ? CL.order[i] : null;
  }
  function clHover(id) { if (CL.hover !== id) { CL.hover = id; applyClHighlight(); } }
  function applyClHighlight() {
    const f = CL.hover;
    $('cl-chart').classList.toggle('has-focus', !!f);
    CL.rows.forEach((r, id) => r.g.classList.toggle('on', id === f));
  }
  function showClTip(id, e) {
    const mm = CL.data.models.find((x) => x.model_id === id);
    if (!mm) return;
    const t = clTest(), ranked = clRanked(t);
    const rank = ranked.findIndex((x) => x.model_id === id) + 1;
    const row = (k, v) => `<span>${esc(k)}</span><span>${esc(v)}</span>`;
    let g = '';
    if (t.pair) g += row('frozen (T1)', t.t1(mm).toFixed(1)) + row('fine-tuned (T3)', t.get(mm).toFixed(1));
    else CL_TESTS.filter((x) => x.icu).forEach((x) => { const v = x.get(mm); g += row(`${x.short.toLowerCase()} R²`, v != null ? v.toFixed(3) : 'running'); });
    // finer scores, when the data carries them (lat_tasks, dropout_detail, artifact_detail)
    const det = t.pair ? mm.lat_tasks : mm[`${t.k}_detail`];
    if (det) t.groups.forEach((gr) => gr.chips.forEach(([id, l]) => {
      const v = t.pair ? det[id] && det[id].t3 : (det.targets && det.targets[id]) ?? (det.corpora && det.corpora[id]);
      if (v != null && isFinite(v)) g += row(l.toLowerCase(), t.pair ? (v * 100).toFixed(1) : v.toFixed(3));
    }));
    if (mm.param_count_m != null && mm.model_id !== BASE_ID) g += row('params', `${fmtAxis(mm.param_count_m)} M`);
    g += row('rank', `${rank} of ${ranked.length}`);
    const tip = $('cl-tip');
    tip.innerHTML = `<div class="t-k">${esc(mm.model_family)}</div><div class="t-n">${esc(mm.model_name)}</div><div class="t-g">${g}</div>`;
    tip.hidden = false;
    const w = $('cl-wrap').getBoundingClientRect();
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let x = clamp(e.clientX - w.left, tw / 2 + 4, w.width - tw / 2 - 4), y = e.clientY - w.top;
    if (y - th - 16 < 0) y += th + 32;
    tip.style.left = `${x}px`; tip.style.top = `${y}px`;
  }
  function hideClTip() { const t = $('cl-tip'); if (t) t.hidden = true; }

  // ═════════════════════════ HERO PEN TRACE ═════════════════════════
  function heroTrace() {
    const cv = $('hero-trace');
    if (!cv) return;
    const ctx = cv.getContext('2d');
    let W = 0, H = 0, pts = [], running = false, raf = 0, t0 = 0;
    const LOOP = 18000;
    const gen = () => {
      // deterministic EEG-like pen line: alpha + theta + occasional spike-wave
      pts = [];
      let seed = 7;
      const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
      let n1 = 0, n2 = 0;
      const step = 2;
      for (let x = 0; x <= W; x += step) {
        const t = x / 140;
        n1 = 0.92 * n1 + (rnd() - 0.5) * 1.6;
        n2 = 0.985 * n2 + (rnd() - 0.5) * 0.6;
        let y = 5.5 * Math.sin(TAU * 1.6 * t) * (0.6 + 0.4 * Math.sin(TAU * 0.11 * t))
          + 3.2 * Math.sin(TAU * 0.55 * t + 1.3) + n1 * 1.4 + n2 * 2.2;
        const burst = (t % 9.5) - 6.2;
        if (burst > 0 && burst < 1.4) y += 16 * Math.exp(-Math.pow((burst % 0.34) - 0.06, 2) / 0.0012) - 7 * Math.exp(-Math.pow((burst % 0.34) - 0.17, 2) / 0.006);
        pts.push([x, y]);
      }
    };
    const resize = () => {
      const r = cv.getBoundingClientRect();
      W = Math.max(1, r.width); H = Math.max(1, r.height);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      gen();
      if (!running) draw(1);
    };
    const draw = (p, fade = 1) => {
      ctx.clearRect(0, 0, W, H);
      const cy = H / 2;
      const nShow = Math.floor(pts.length * clamp(p, 0, 1));
      if (nShow < 2 || fade <= 0) return;
      ctx.strokeStyle = alpha(T.accent, 0.9 * clamp(fade, 0, 1));
      ctx.lineWidth = 1.25;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let i = 0; i < nShow; i++) { const [x, y] = pts[i]; if (i) ctx.lineTo(x, cy - y); else ctx.moveTo(x, cy - y); }
      ctx.stroke();
      if (p < 1) {
        const [x, y] = pts[nShow - 1];
        ctx.fillStyle = T.accent;
        ctx.beginPath(); ctx.arc(x, cy - y, 2.4, 0, TAU); ctx.fill();
      }
    };
    const frame = (now) => {
      if (!t0) t0 = now;
      const p = ((now - t0) % LOOP) / LOOP; // 0–.82 draw · .82–.94 hold · .94–1 fade
      if (p < 0.82) draw(p / 0.82);
      else if (p < 0.94) draw(1);
      else draw(1, 1 - (p - 0.94) / 0.06);
      raf = requestAnimationFrame(frame);
    };
    let onScreen = true;
    const start = () => { if (running || REDUCED || !onScreen || document.hidden) return; running = true; raf = requestAnimationFrame(frame); };
    const stop = () => { running = false; cancelAnimationFrame(raf); };
    redrawHero = () => { if (!running) draw(1); }; // the running loop picks the new colour up by itself
    resize();
    window.addEventListener('resize', () => { resize(); });
    if (REDUCED) { draw(1); return; }
    if ('IntersectionObserver' in window) {
      new IntersectionObserver((es) => es.forEach((e) => { onScreen = e.isIntersecting; if (onScreen) start(); else stop(); })).observe(cv);
    } else start();
    document.addEventListener('visibilitychange', () => (document.hidden ? stop() : start()));
  }
})();
