// The Play page as tiles: every panel can be moved, resized, enlarged and closed. The arrangement is remembered in this browser.
// On a phone the panels keep their usual order, one below the other, and only the 3D view can be closed.
const NAMES = {bench: 'Controls', stage: '3D view', desk: 'Text', runs: 'Runs', look: 'Inspector'}, IDS = Object.keys(NAMES), KEY = 'bm-tiles', KEY3D = 'bm-no3d';
const start = () => ({cols: [{w: 20, t: [{id: 'bench', h: 1}]}, {w: 57, t: [{id: 'stage', h: 35}, {id: 'desk', h: 43}, {id: 'runs', h: 22}]}, {w: 23, t: [{id: 'look', h: 1}]}], max: null});
const $ = i => document.getElementById(i), main = document.querySelector('main'), phone = matchMedia('(max-width:1000px)');
const store = (k, v) => { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch {} }, read = k => { try { return localStorage.getItem(k); } catch { return null; } };
const size = x => Number.isFinite(x) && x > 0;
function load() { // anything odd in the saved arrangement falls back to the usual one
  try { const s = JSON.parse(read(KEY)), ids = s.cols.flatMap(c => c.t.map(t => t.id)); if (ids.every(i => NAMES[i]) && new Set(ids).size === ids.length && s.cols.every(c => c.t.length && size(c.w) && c.t.every(t => size(t.h)))) return {cols: s.cols, max: ids.includes(s.max) ? s.max : null}; } catch {} return start();
}
let S = load();

// ---------- the panels themselves ----------
const tile = {};
for (const id of IDS) {
  const t = document.createElement('div'); t.className = 'tile'; t.dataset.tile = id;
  t.innerHTML = `<div class="thead"><button class="tmove" title="Drag to move" aria-label="Move ${NAMES[id]}: drag it, or use the arrow keys">${NAMES[id]}</button><button data-act="max"></button><button data-act="close" title="Close" aria-label="Close ${NAMES[id]}">✕</button></div><div class="tbody"></div>`;
  t.lastChild.append($(id)); if (id === 'stage') t.lastChild.id = 'stageHome'; tile[id] = t;
}
const parked = document.createElement('div'); parked.hidden = true;
const none = document.createElement('div'); none.id = 'allClosed'; none.innerHTML = '<p>Every panel is closed. Open one with the buttons at the top right.</p>';
const bar = document.createElement('div'); bar.id = 'panels'; bar.setAttribute('role', 'group'); bar.setAttribute('aria-label', 'Panels'); document.querySelector('nav').append(bar);
const at = id => { for (const [c, col] of S.cols.entries()) { const i = col.t.findIndex(t => t.id === id); if (i >= 0) return {c, i, col}; } return null; };

function render(keep) {
  const cols = (phone.matches ? start() : S).cols, kids = [], split = (dir, c, i) => { const s = document.createElement('div'); s.className = 'split-' + dir; s.tabIndex = 0; s.setAttribute('role', 'separator'); s.setAttribute('aria-orientation', dir === 'x' ? 'vertical' : 'horizontal'); s.setAttribute('aria-label', 'Resize the panels'); Object.assign(s.dataset, {dir, c, i}); return s; };
  cols.forEach((col, c) => {
    if (c) kids.push(split('x', c - 1, 0)); const d = document.createElement('div'); d.className = 'col'; d.style.flexGrow = col.w;
    col.t.forEach((t, i) => { if (i) d.append(split('y', c, i - 1)); tile[t.id].style.flexGrow = t.h; d.append(tile[t.id]); }); kids.push(d);
  });
  if (!cols.length) kids.push(none);
  // closed panels stay in the page, hidden, because the other scripts still write to them
  const shown = new Set(cols.flatMap(c => c.t.map(t => t.id))); parked.replaceChildren(...IDS.filter(i => !shown.has(i)).map(i => tile[i]));
  main.replaceChildren(...kids, parked);
  const big = phone.matches ? null : S.max; main.classList.toggle('max', !!big);
  for (const id of IDS) { const on = id === big, b = tile[id].querySelector('[data-act=max]'); tile[id].classList.toggle('big', on); b.textContent = on ? '❐' : '□'; b.title = on ? 'Back to normal size' : 'Enlarge'; b.setAttribute('aria-label', `${b.title}: ${NAMES[id]}`); }
  for (const c of main.querySelectorAll('.col')) c.classList.toggle('has', !!c.querySelector('.big'));
  bar.innerHTML = IDS.map(id => `<button data-panel="${id}" aria-pressed="${!!at(id)}" title="${at(id) ? 'Close' : 'Open'} ${NAMES[id]}">${NAMES[id]}</button>`).join('') + '<button data-panel="reset" class="quiet" title="Put every panel back">Reset</button>';
  if (keep) document.querySelector(keep)?.focus();
}
const done = keep => { store(KEY, JSON.stringify(S)); render(keep); };
function take(id) { const p = at(id); if (!p) return; const [t] = p.col.t.splice(p.i, 1); if (!p.col.t.length) S.cols.splice(p.c, 1); return t; }
const middle = a => a.length ? a.reduce((s, x) => s + x, 0) / a.length : 1;
function open(id) {
  if (at(id)) { if (S.max && S.max !== id) { S.max = null; done(); } return; }
  // next to the panels it normally lives with, otherwise a column of its own on its usual side
  S.max = null; const usual = start().cols, home = usual.findIndex(c => c.t.some(t => t.id === id)), mates = usual[home].t.map(t => t.id), col = S.cols.find(c => c.t.some(t => mates.includes(t.id)));
  if (col) { const i = col.t.findIndex(t => mates.indexOf(t.id) > mates.indexOf(id)); col.t.splice(i < 0 ? col.t.length : i, 0, {id, h: middle(col.t.map(t => t.h))}); }
  else S.cols.splice(home === 0 ? 0 : home === 2 ? S.cols.length : S.cols[0]?.t[0].id === 'bench' ? 1 : 0, 0, {w: middle(S.cols.map(c => c.w)) * (home === 1 ? 1.6 : .7), t: [{id, h: 1}]});
  done();
}
const close = id => { take(id); if (S.max === id) S.max = null; done(); };
addEventListener('panel', e => { if (!phone.matches) open(e.detail); }); // another script needs this panel to show its answer

bar.onclick = e => { const id = e.target.dataset.panel; if (!id) return; if (id === 'reset') { S = start(); done('[data-panel=reset]'); } else { at(id) ? close(id) : open(id); $('panels').querySelector(`[data-panel=${id}]`).focus(); } };
main.addEventListener('click', e => { const a = e.target.closest('.thead [data-act]'); if (!a) return; const id = a.closest('.tile').dataset.tile; if (a.dataset.act === 'close') close(id); else { S.max = S.max === id ? null : id; done(`[data-tile=${id}] [data-act=max]`); } });
main.addEventListener('dblclick', e => { if (e.target.closest('.tmove')) e.target.closest('.thead').querySelector('[data-act=max]').click(); });

// ---------- resizing ----------
function resize(s, px) {
  const x = s.dataset.dir === 'x', a = s.previousElementSibling, b = s.nextElementSibling, k = x ? 'offsetWidth' : 'offsetHeight', least = x ? 180 : 70, list = x ? S.cols : S.cols[+s.dataset.c].t, i = x ? +s.dataset.c : +s.dataset.i, f = x ? 'w' : 'h';
  const both = a[k] + b[k], now = Math.max(least, Math.min(both - least, a[k] + px)), sum = list[i][f] + list[i + 1][f]; if (both < 2 * least) return;
  list[i][f] = sum * now / both; list[i + 1][f] = sum - list[i][f]; a.style.flexGrow = list[i][f]; b.style.flexGrow = list[i + 1][f];
}
main.addEventListener('pointerdown', e => {
  const s = e.target.closest('[role=separator]'); if (!s || e.button) return; e.preventDefault(); s.setPointerCapture(e.pointerId); s.classList.add('on');
  const x = s.dataset.dir === 'x'; let from = x ? e.clientX : e.clientY;
  const move = m => { const p = x ? m.clientX : m.clientY, el = s.previousElementSibling, k = x ? 'offsetWidth' : 'offsetHeight', was = el[k]; resize(s, p - from); from += el[k] - was; };
  const end = () => { s.classList.remove('on'); s.removeEventListener('pointermove', move); store(KEY, JSON.stringify(S)); };
  s.addEventListener('pointermove', move); s.addEventListener('lostpointercapture', end, {once: true});
});
main.addEventListener('keydown', e => { const s = e.target.closest('[role=separator]'); if (!s) return; const d = {ArrowLeft: -24, ArrowUp: -24, ArrowRight: 24, ArrowDown: 24}[e.key]; if (!d) return; e.preventDefault(); resize(s, d); store(KEY, JSON.stringify(S)); });

// ---------- moving ----------
const ghost = document.createElement('div'); ghost.id = 'drop'; ghost.hidden = true; document.body.append(ghost);
function target(x, y, id) { // near the left or right edge: a new column. Otherwise above or below that panel
  const t = document.elementFromPoint(x, y)?.closest('main .tile'); if (!t || t.dataset.tile === id) return null; const r = t.getBoundingClientRect(), fx = (x - r.left) / r.width, fy = (y - r.top) / r.height, side = fx < .2 ? 'left' : fx > .8 ? 'right' : fy < .5 ? 'above' : 'below';
  const box = {left: [r.left, r.top, r.width / 2, r.height], right: [r.left + r.width / 2, r.top, r.width / 2, r.height], above: [r.left, r.top, r.width, r.height / 2], below: [r.left, r.top + r.height / 2, r.width, r.height / 2]}[side]; return {to: t.dataset.tile, side, box};
}
function drop(id, to, side) {
  const t = take(id), p = at(to), after = side === 'right' || side === 'below';
  if (side === 'left' || side === 'right') { p.col.w /= 2; S.cols.splice(p.c + after, 0, {w: p.col.w, t: [{id, h: 1}]}); }
  else { const old = p.col.t[p.i]; old.h /= 2; p.col.t.splice(p.i + after, 0, {...t, h: old.h}); }
  done(`[data-tile=${id}] .tmove`);
}
main.addEventListener('pointerdown', e => {
  const b = e.target.closest('.tmove'); if (!b || e.button || S.max) return; const id = b.closest('.tile').dataset.tile, x0 = e.clientX, y0 = e.clientY; let on = false, hit = null; b.setPointerCapture(e.pointerId);
  const move = m => { if (!on && Math.hypot(m.clientX - x0, m.clientY - y0) < 6) return; on = true; document.body.classList.add('moving'); hit = target(m.clientX, m.clientY, id); ghost.hidden = !hit; if (hit) ['left', 'top', 'width', 'height'].forEach((k, i) => ghost.style[k] = hit.box[i] + 'px'); };
  const end = ok => { b.removeEventListener('pointermove', move); b.removeEventListener('pointerup', up); b.removeEventListener('pointercancel', stop); removeEventListener('keydown', esc); document.body.classList.remove('moving'); ghost.hidden = true; if (ok && on && hit) drop(id, hit.to, hit.side); };
  const up = () => end(true), stop = () => end(false), esc = k => { if (k.key === 'Escape') end(false); };
  b.addEventListener('pointermove', move); b.addEventListener('pointerup', up); b.addEventListener('pointercancel', stop); addEventListener('keydown', esc);
});
main.addEventListener('keydown', e => {
  const b = e.target.closest('.tmove'); if (!b || S.max || !e.key.startsWith('Arrow')) return; e.preventDefault(); const id = b.closest('.tile').dataset.tile, p = at(id), k = e.key, focus = `[data-tile=${id}] .tmove`;
  if (k === 'ArrowUp' || k === 'ArrowDown') { const j = p.i + (k === 'ArrowUp' ? -1 : 1); if (!p.col.t[j]) return; [p.col.t[p.i], p.col.t[j]] = [p.col.t[j], p.col.t[p.i]]; return done(focus); }
  const step = k === 'ArrowLeft' ? -1 : 1, next = S.cols[p.c + step], alone = p.col.t.length === 1; if (!next && alone) return;
  if (next) { const t = take(id); next.t.push({...t, h: middle(next.t.map(x => x.h))}); } else { take(id); S.cols.splice(step < 0 ? 0 : S.cols.length, 0, {w: middle(S.cols.map(c => c.w)), t: [{id, h: 1}]}); }
  done(focus);
});

render();

// ---------- the 3D view on a phone ----------
const x3 = document.createElement('button'); x3.id = 'hide3d'; x3.textContent = '✕'; x3.setAttribute('aria-label', 'Close the 3D view'); $('stage').append(x3);
const show3 = document.createElement('button'); show3.id = 'show3d'; show3.textContent = 'Show the 3D view'; $('desk').append(show3);
const flat = on => { document.body.classList.toggle('no3d', on); store(KEY3D, on ? '1' : null); }; flat(read(KEY3D) === '1'); x3.onclick = () => flat(true); show3.onclick = () => flat(false);
phone.addEventListener('change', () => render());
