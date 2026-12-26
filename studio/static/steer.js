import {$, esc, say, api, get, guard, lines, go, state, setSteers, stale, once, sampling, num, page} from '/static/app.js';
// Steering map. Units: 1 = half the distance between the two groups of example lines, shared over the chosen layers.
const MAX = 8, C = 170, S = 150 / MAX, ownKey = 'bm-own-directions';
let lib = [], val = [], X = 3, Y = 2, lo = 0, hi = 0, clear = null, base = null, orig = null, mine = '', dots = {o: null, n: null}, model = '';
const key = d => ({kind: 'contrast', a: d.at.join('\n'), b: d.bt.join('\n')});
const mix = v => lib.map((d, i) => ({...key(d), label: v[i] > 0 ? d.a : d.b, strength: v[i], unit: 'gap', from_layer: lo, to_layer: hi})).filter(x => Math.abs(x.strength) > .05);
const apply = () => setSteers(mix(val), $('stAll').checked);
guard(async () => {
  lib = await get('/api/steers'); try { lib.push(...JSON.parse(localStorage.getItem(ownKey) || '[]')); } catch {}
  val = lib.map(() => 0); drawDirs(); pad();
})();

// ---------- the map ----------
const px = v => C + v * S, py = v => C - v * S, lim = v => Math.max(-MAX, Math.min(MAX, v));
function pad() {
  if (!lib.length) return; const x = lib[X], y = lib[Y], g = [];
  for (let k = -MAX; k <= MAX; k += 2) g.push(`<path d="M${px(k)} 20V320M20 ${py(k)}H320" class="${k ? 'gl' : 'gm'}"/>`);
  // answers are read back in the same units, where 1 is a typical example; they are drawn 4 times larger so they can be seen
  const spot = (p, c) => p ? p.pts.map(q => `<circle cx="${px(lim(q[0] * 4))}" cy="${py(lim(q[1] * 4))}" r="2.5" class="${c} sm"/>`).join('') + `<circle cx="${px(lim(p.mean[0] * 4))}" cy="${py(lim(p.mean[1] * 4))}" r="9" class="${c}"/>` : '';
  $('pad').innerHTML = `<rect x="20" y="20" width="300" height="300" class="pbg"/>${g.join('')}<text x="24" y="${C - 7}">${esc(x.b)}</text><text x="316" y="${C - 7}" text-anchor="end">${esc(x.a)}</text><text x="${C + 7}" y="36">${esc(y.a)}</text><text x="${C + 7}" y="314">${esc(y.b)}</text>
    ${dots.o && dots.n ? `<path d="M${px(lim(dots.o.mean[0] * 4))} ${py(lim(dots.o.mean[1] * 4))}L${px(lim(dots.n.mean[0] * 4))} ${py(lim(dots.n.mean[1] * 4))}" class="move"/>` : ''}${spot(dots.o, 'dor')}${spot(dots.n, 'dne')}<path d="M${C} ${C}L${px(val[X])} ${py(val[Y])}" class="push"/><circle id="puck" cx="${px(val[X])}" cy="${py(val[Y])}" r="14" tabindex="0" role="slider" aria-label="Push" aria-valuetext="${esc(say2())}"/>`;
}
const say2 = () => mix(val).map(m => `${m.label} ${Math.abs(m.strength).toFixed(1)}`).join(', ') || 'no push';
let drag = false;
function put(e) { const r = $('pad').getBoundingClientRect(), k = 340 / r.width, f = v => Math.round(lim(v) * 5) / 5; let a = f(((e.clientX - r.left) * k - C) / S), b = f((C - (e.clientY - r.top) * k) / S); if (Math.hypot(a, b) < .5) a = b = 0; val[X] = a; val[Y] = b; dots.n = null; pad(); sliders(); }
$('pad').addEventListener('pointerdown', e => { if (state.busy) return; drag = true; $('pad').setPointerCapture(e.pointerId); put(e); });
$('pad').addEventListener('pointermove', e => { if (drag) put(e); });
$('pad').addEventListener('pointerup', () => { if (!drag) return; drag = false; apply(); if (state.info?.L) write(); });
$('pad').addEventListener('pointercancel', () => { drag = false; });
$('pad').addEventListener('keydown', e => { const m = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]}[e.key]; if (!m) return; e.preventDefault(); val[X] = lim(val[X] + m[0]); val[Y] = lim(val[Y] + m[1]); pad(); sliders(); apply(); $('puck').focus(); });

// ---------- directions ----------
function drawDirs() {
  $('dirs').innerHTML = lib.map((d, i) => `<div class="dir"><span class="ends"><span>${esc(d.b)}</span><output>${val[i].toFixed(1)}</output><span>${esc(d.a)}</span></span><input type="range" min="${-MAX}" max="${MAX}" step="0.2" value="${val[i]}" data-v="${i}" aria-label="${esc(d.b)} to ${esc(d.a)}"><span class="btns"><button data-x="${i}" aria-pressed="${i === X}">Across</button><button data-y="${i}" aria-pressed="${i === Y}">Up</button><details class="ex"><summary>Examples</summary><p class="m"><b>${esc(d.a)}</b><br>${d.at.map(esc).join('<br>')}</p><p class="m"><b>${esc(d.b)}</b><br>${d.bt.map(esc).join('<br>')}</p>${d.own ? `<button data-del="${i}">Delete this direction</button>` : ''}</details></span></div>`).join('');
}
function sliders() { document.querySelectorAll('#dirs [data-v]').forEach(s => { const i = +s.dataset.v; s.value = val[i]; s.parentElement.querySelector('output').textContent = val[i].toFixed(1); }); }
$('dirs').addEventListener('input', e => { const i = e.target.dataset.v; if (i == null) return; val[i] = +e.target.value; dots.n = null; sliders(); pad(); apply(); });
$('dirs').addEventListener('click', e => {
  const d = e.target.dataset; if (d.x != null) { if (+d.x === Y) Y = X; X = +d.x; } else if (d.y != null) { if (+d.y === X) X = Y; Y = +d.y; } else if (d.del != null) { lib.splice(+d.del, 1); val.splice(+d.del, 1); X = 0; Y = 1; keep(); clear = null; } else return;
  dots = {o: null, n: null}; drawDirs(); pad(); strip(); apply(); if (clear === null) measure(); if (orig) guard(async () => { dots.o = await read(orig); pad(); })();
});
const keep = () => { try { localStorage.setItem(ownKey, JSON.stringify(lib.filter(d => d.own))); } catch {} };
$('owAdd').onclick = guard(async () => {
  const f = i => $(i).value.split('\n').map(x => x.trim()).filter(Boolean), d = {a: $('owA').value.trim(), b: $('owB').value.trim(), at: f('owAt'), bt: f('owBt'), own: true};
  if (!d.a || !d.b) throw Error('Give both ends a name.'); if (!d.at.length || !d.bt.length) throw Error('Write at least one example line for each end.');
  lib.push(d); val.push(0); X = lib.length - 1; if (Y === X) Y = 0; keep(); clear = null; dots = {o: null, n: null}; for (const i of ['owA', 'owB', 'owAt', 'owBt']) $(i).value = ''; $('own').open = false; drawDirs(); pad(); await measure(); say(`${d.a} is now on the map, going across.`); $('steer').scrollTop = 0;
});

// ---------- layers ----------
let asking = false;
async function measure() { if (!state.info?.L || asking || clear) return; asking = true; try { await measureNow(); } finally { asking = false; } }
async function measureNow() { clear = await get('/api/directions', {dirs: lib.map(key)}); stale(); strip(); }
function strip() {
  const L = state.info?.L; if (!L) return; const c = clear?.[X]?.clear, m = c ? Math.max(...c) : 1;
  $('strip').innerHTML = Array.from({length: L}, (_, l) => `<i data-l="${l}" class="${l >= lo && l <= hi ? 'in' : ''}" style="--h:${c ? Math.round(15 + 85 * c[l] / m) : 40}%"></i>`).join('');
  $('stripSay').textContent = `Layers ${lo} to ${hi}. Drag across the bars to choose. A taller bar means the model tells ${lib[X].a} from ${lib[X].b} apart more clearly there.`;
}
let from = null; const cell = e => { const t = document.elementFromPoint(e.clientX, $('strip').getBoundingClientRect().bottom - 4)?.closest('#strip [data-l]'); return t ? +t.dataset.l : null; };
$('strip').addEventListener('pointerdown', e => { from = cell(e); if (from == null) return; $('strip').setPointerCapture(e.pointerId); lo = hi = from; strip(); });
$('strip').addEventListener('pointermove', e => { if (from == null) return; const c = cell(e); if (c == null) return; lo = Math.min(from, c); hi = Math.max(from, c); strip(); });
$('strip').addEventListener('pointerup', () => { from = null; dots = {o: null, n: null}; apply(); pad(); });

// ---------- writing ----------
async function quiet(v, n) { // write without touching the Play page
  const list = mix(v), body = base.ids ? {ids: base.ids} : {text: base.text}; let ids = [], out = '', start = 0; stale();
  if (!base.ids) { for await (const o of lines(await api('/api/run', {...body, edits: {}, sampling: sampling(0), n: 0}))) if (o.type === 'prompt') base = {ids: o.rows.map(r => r.id), show: base.show}; body.ids = base.ids; }
  start = base.ids.length; const all = $('stAll').checked;
  for await (const o of lines(await api('/api/run', {ids: base.ids, edits: list.length ? {steer: list.map(x => ({...x, start: all ? 0 : start}))} : {}, sampling: sampling(num('seed')), n, live_ms: 1e9}))) if (o.type === 'token') { ids.push(o.row.id); out += o.row.piece; }
  return {ids, out};
}
async function read(ids) { if (!ids.length) return null; const [pts] = await get('/api/where', {texts: [[[...base.ids, ...ids], base.ids.length]], dirs: [key(lib[X]), key(lib[Y])], lo, hi}); return {pts, mean: [0, 1].map(k => pts.reduce((s, p) => s + p[k], 0) / pts.length)}; }
const N = 28;
const first = async () => { if (orig) return; $('stOrig').textContent = 'Writing…'; const r = await quiet(lib.map(() => 0), N); orig = r.ids; $('stOrig').textContent = r.out || '(nothing)'; };
const write = go(async () => {
  await first(); if (!dots.o) dots.o = await read(orig); pad(); if (!mix(val).length) { $('stNew').textContent = 'No push yet. Drag the dot away from the middle.'; return; }
  apply(); $('stNew').textContent = 'Writing…'; const r = await once({ids: base.ids, n: N}); mine = r.ids.join(); $('stNew').textContent = r.end === 'broken' ? 'The output is not a number any more.' : r.out; dots.n = await read(r.ids.slice(r.start)); stale(); pad();
});
$('stGo').onclick = write;
$('stZero').onclick = () => { val = lib.map(() => 0); dots.n = null; pad(); sliders(); apply(); $('stNew').textContent = 'Drag the dot to write a steered answer.'; };
$('stNine').onclick = go(async () => {
  await first(); const d = 4, cells = [1, 0, -1].flatMap(y => [-1, 0, 1].map(x => [x * d, y * d])), name = ([x, y]) => [x && (x > 0 ? lib[X].a : lib[X].b), y && (y > 0 ? lib[Y].a : lib[Y].b)].filter(Boolean).join(' + ') || 'Original';
  $('nine').innerHTML = `<h2>The same start, pushed 9 ways</h2><div class="nine">${cells.map((c, i) => `<button data-c="${c}"><b>${esc(name(c))}</b><span class="m" id="n${i}">…</span></button>`).join('')}</div><p class="hint">Tap one to move the dot there.</p>`; $('nine').scrollIntoView({block: 'nearest'});
  for (let i = 0; i < 9; i++) { const v = lib.map(() => 0); [v[X], v[Y]] = cells[i]; $('n' + i).textContent = (await quiet(v, 18)).out || '(nothing)'; }
});
$('nine').onclick = e => { const b = e.target.closest('[data-c]'); if (!b || state.busy) return; [val[X], val[Y]] = b.dataset.c.split(',').map(Number); dots.n = null; pad(); sliders(); apply(); $('steer').scrollTop = 0; write(); };
$('stAll').onchange = apply;

// ---------- arriving on the page ----------
addEventListener('page', guard(async e => {
  if (e.detail !== 'steer' || !state.info?.L) return; const L = state.info.L;
  if (model !== state.info.path) { model = state.info.path; clear = null; lo = Math.round(L / 3); hi = Math.round(L * 2 / 3); val = lib.map(() => 0); base = null; drawDirs(); $('nine').innerHTML = ''; }
  const now = state.rows.map(r => r.id).join();
  if (!base || now !== mine) { // start from the red handle if it was pulled back, otherwise from where the answer began
    const k = state.cut < state.rows.length ? state.cut : state.plen; base = state.rows.length ? {ids: state.rows.slice(0, k).map(r => r.id), show: state.rows.slice(0, k).map(r => r.piece).join('')} : {text: $('prompt').value, show: $('prompt').value};
    orig = null; dots = {o: null, n: null}; mine = now; $('stOrig').textContent = 'Not run yet.'; $('stNew').textContent = 'Drag the dot to write a steered answer.'; $('nine').innerHTML = '';
  }
  $('stBase').textContent = base.show.length > 220 ? '…' + base.show.slice(-220) : base.show; pad(); strip(); await measure();
}));
addEventListener('unsteer', () => { val = lib.map(() => 0); dots.n = null; if (lib.length) { pad(); sliders(); } });
addEventListener('model', () => { clear = null; base = null; });
