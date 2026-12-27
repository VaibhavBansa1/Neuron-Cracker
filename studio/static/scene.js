// 3D view: one plate per layer, one dot per MLP neuron. Colour = the real captured activation, scaled to that layer's peak.
import * as THREE from 'three';
import {OrbitControls} from '/static/OrbitControls.js';
const el = document.getElementById('stage'), cv = document.getElementById('gl');
let R; try { R = new THREE.WebGLRenderer({canvas: cv, antialias: true}); } catch { document.getElementById('empty').textContent = 'This browser has no 3D support (WebGL). Everything else still works.'; }
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(38, 1, .1, 500);
scene.background = new THREE.Color('#0d1317');
const ctl = new OrbitControls(cam, cv); ctl.enableDamping = false;
let G = null, S = null, pick = () => {};
const COLD = [.022, .034, .044], POS = [1, .15, .03], NEG = [.07, .33, 1];
const draw = () => R && R.render(scene, cam);
// once you have turned or zoomed the view, it stays yours: a new size keeps it, and only the button or a new model fits everything again
let mine = false, fitting = false; const fit = document.createElement('button'); fit.id = 'fit3d'; fit.textContent = 'Show all layers'; fit.hidden = true; el.append(fit); fit.onclick = () => { if (S) S.sel = null; paint(); bar(); frame(); };
ctl.addEventListener('change', () => { if (!fitting && S) { mine = true; fit.hidden = false; } draw(); });
export const camera = () => [...cam.position.toArray(), ...ctl.target.toArray()];
const size = () => { if (!R || !el.clientWidth) return; const w = cv.clientWidth, h = cv.clientHeight; R.setPixelRatio(Math.min(devicePixelRatio, 2)); R.setSize(w, h, false); cam.aspect = w / h; if (mine) { cam.updateProjectionMatrix(); draw(); } else frame(); bar(); };
new ResizeObserver(size).observe(el);
function frame() {
  if (!S) return draw(); mine = false; fitting = true; fit.hidden = !S.sel;
  // step back and recentre until every layer, or every chosen one, is on screen
  const [lo, hi] = range(), x0 = S.x[lo] - .3, x1 = S.x[hi] + .3, y = S.h / 2 + .9, dir = new THREE.Vector3(-.36, .3, 1).normalize(), v = new THREE.Vector3(); let d = S.h, tx = (x0 + x1) / 2, ty = 0;
  for (let k = 0; k < 200; k++) {
    ctl.target.set(tx, ty, 0); cam.position.copy(dir).multiplyScalar(d).add(ctl.target); cam.lookAt(ctl.target); cam.updateMatrixWorld(); cam.updateProjectionMatrix();
    let a = [9, -9, 9, -9]; for (const i of [x0, x1]) for (const j of [-y, y]) for (const z of [-y, y]) { v.set(i, j, z).applyMatrix4(cam.matrixWorldInverse); if (v.z > -.5) { a = null; continue; } v.applyMatrix4(cam.projectionMatrix); if (a) a = [Math.min(a[0], v.x), Math.max(a[1], v.x), Math.min(a[2], v.y), Math.max(a[3], v.y)]; }
    if (!a || a.includes(NaN) || a[1] - a[0] > 1.93 || a[3] - a[2] > 1.86) { d *= 1.04; continue; }
    const cx = (a[0] + a[1]) / 2, cy = (a[2] + a[3]) / 2; if (Math.abs(cx) < .02 && Math.abs(cy) < .02) break;
    tx += cx * d * .3 * cam.aspect; ty += cy * d * .3;
  }
  ctl.update(); fitting = false; draw();
}
function label(t) {
  const c = document.createElement('canvas'); c.width = 128; c.height = 48; const x = c.getContext('2d');
  x.font = '34px Bahnschrift, sans-serif'; x.fillStyle = '#b9c6d0'; x.textAlign = 'center'; x.fillText(t, 64, 36);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({map: new THREE.CanvasTexture(c), transparent: true})); s.scale.set(1.9, .72, 1); return s;
}
export function wipe() { if (G) { scene.remove(G); G.traverse(o => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); }); } G = S = null; mine = false; fit.hidden = true; bar(); draw(); }
export function build(L, per, ffs) {
  wipe();
  G = new THREE.Group(); scene.add(G);
  const cols = Math.ceil(Math.sqrt(per)), rows = Math.ceil(per / cols), h = 7, st = h / cols, gap = Math.max(1.05, 30 / L), xs = Array.from({length: L}, (_, l) => gap * (l - (L - 1) / 2));
  const pos = new Float32Array(L * per * 3);
  const at = (l, i) => [xs[l], h / 2 - Math.floor(i / cols) * st, (i % cols) * st - h / 2];
  for (let l = 0; l < L; l++) for (let i = 0; i < per; i++) pos.set(at(l, ffs && i >= ffs[l] ? 0 : i), (l * per + i) * 3);
  const g = new THREE.BufferGeometry(), col = new Float32Array(L * per * 3);
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const pts = new THREE.Points(g, new THREE.PointsMaterial({size: st * 1.15, vertexColors: true})); G.add(pts);
  const frames = [], tags = [], q = h / 2 + st;
  for (let l = 0; l < L; l++) {
    const fg = new THREE.BufferGeometry().setFromPoints([[q, q], [q, -q], [-q, -q], [-q, q]].map(([y, z]) => new THREE.Vector3(0, y, z)));
    const f = new THREE.LineLoop(fg, new THREE.LineBasicMaterial({color: '#33424d'})); f.position.x = xs[l]; G.add(f); frames.push(f);
    const s = label(l); s.position.set(xs[l], -q - .6, q); G.add(s); tags.push(s);
  }
  const wg = new THREE.BufferGeometry(), wires = new THREE.LineSegments(wg, new THREE.LineBasicMaterial({vertexColors: true, transparent: true, opacity: .75})); G.add(wires);
  S = {L, per, ffs, at, pts, col, frames, tags, wires, x: xs, gap, wide: Array(L - 1).fill(1), sel: null, hot: new Set(), cool: new Set(), h, st}; clear(); bar(); frame();
}
export function clear() { if (!S) return; S.n = S.last = null; paint(); }
export function show(v) {
  if (!S) return; const b = Uint8Array.from(atob(v.neurons), c => c.charCodeAt(0)); S.n = new Int8Array(b.buffer); S.peak = v.peak; S.say = v.say; S.last = v; paint();
}
// everything outside the chosen layers is drawn faintly, and without its lines
function paint() {
  if (!S) return; const n = S.n, [lo, hi] = range();
  for (let l = 0, i = 0; l < S.L; l++) { const dim = l < lo || l > hi ? .3 : 1; for (let e = i + S.per; i < e; i++) { const v = n ? n[i] : 0, k = Math.min(1, Math.abs(v) / 127 * 1.8), c = v < 0 ? NEG : POS, j = i * 3; for (let m = 0; m < 3; m++) S.col[j + m] = (COLD[m] + (c[m] - COLD[m]) * k) * dim; } }
  S.pts.geometry.attributes.color.needsUpdate = true; borders(); lines(); draw();
}
function lines() {
  const [lo, hi] = range(), all = S.last?.wires || [], mx = {}, p = [], c = []; for (const w of all) mx[w[0]] = Math.max(mx[w[0]] || 1e-9, Math.abs(w[3]));
  for (const [l, a, z, s] of all) { if (a >= S.per || z >= S.per || l < lo || l >= hi) continue; const k = Math.abs(s) / mx[l], o = (s < 0 ? NEG : POS).map(x => x * (.12 + .7 * k)); p.push(...S.at(l, a), ...S.at(l + 1, z)); c.push(...o, ...o); }
  S.wires.geometry.dispose(); S.wires.geometry = new THREE.BufferGeometry(); S.wires.geometry.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); S.wires.geometry.setAttribute('color', new THREE.Float32BufferAttribute(c, 3)); S.wires.visible = p.length > 0;
}
function borders() {
  const [lo, hi] = range(), every = Math.ceil(S.L / 10);
  S.frames.forEach((f, l) => { const out = l < lo || l > hi; f.material.color.set(S.hot.has(l) ? '#ff6a33' : S.cool.has(l) ? '#4c9dff' : out ? '#1c262d' : S.sel ? '#7d909d' : '#33424d'); S.tags[l].visible = S.sel ? !out : l % every === 0 || l === S.L - 1; });
}
export function mark(hot, cool) { if (!S) return; S.hot = hot; S.cool = cool; borders(); draw(); }

// ---------- space between layers ----------
// One chosen layer means that layer and its two neighbours, because a gap needs two sides.
function range() { if (!S.sel) return [0, S.L - 1]; const [a, b] = S.sel; return a === b ? [Math.max(0, a - 1), Math.min(S.L - 1, a + 1)] : [a, b]; }
const box = document.createElement('div'); box.id = 'space'; box.hidden = true;
box.innerHTML = '<div id="spLayers" tabindex="0" role="group" aria-label="Choose layers. Arrow keys move, Shift and arrow keys choose more, Escape chooses none."></div><label><span id="spSay" aria-live="polite"></span><input type="range" id="spGap" min="-1" max="3" step="0.05" value="0" aria-label="Space between layers"></label><button id="spReset">Reset</button>';
el.append(box); const strip = box.children[0], say = box.querySelector('#spSay'), gapIn = box.querySelector('#spGap'), reset = box.querySelector('#spReset');
function bar() {
  box.hidden = !S; el.classList.toggle('spaced', !!S); if (!S) { strip.innerHTML = ''; return; }
  if (strip.children.length !== S.L) strip.innerHTML = Array.from({length: S.L}, (_, l) => `<i data-l="${l}"></i>`).join('');
  const [a, b] = S.sel || [-1, -1], every = Math.max(1, Math.ceil(20 * S.L / (strip.clientWidth || 1)));
  [...strip.children].forEach((c, l) => { c.className = l >= a && l <= b ? 'in' : ''; c.textContent = l % every ? '' : l; });
  say.textContent = !S.sel ? 'Space: all layers' : a === b ? `Space: around layer ${a}` : `Space: layers ${a} to ${b}`;
  gapIn.value = Math.log2(S.wide[range()[0]] || 1); reset.disabled = !S.sel && S.wide.every(w => w === 1);
}
function place() {
  const [lo, hi] = range(), mid = (S.x[lo] + S.x[hi]) / 2; S.x[0] = 0; for (let l = 1; l < S.L; l++) S.x[l] = S.x[l - 1] + S.gap * S.wide[l - 1];
  const by = mid - (S.x[lo] + S.x[hi]) / 2; for (let l = 0; l < S.L; l++) S.x[l] += by; // the middle of what you move stays where it was
  const pos = S.pts.geometry.attributes.position; for (let l = 0; l < S.L; l++) { for (let i = l * S.per, e = i + S.per; i < e; i++) pos.array[i * 3] = S.x[l]; S.frames[l].position.x = S.tags[l].position.x = S.x[l]; }
  pos.needsUpdate = true; S.pts.geometry.computeBoundingSphere(); lines(); if (mine) draw(); else frame();
}
function choose(a, b) { S.sel = a == null ? null : [Math.min(a, b), Math.max(a, b)]; bar(); paint(); }
gapIn.oninput = () => { if (!S) return; const [lo, hi] = range(); S.wide.fill(2 ** +gapIn.value, lo, hi); place(); reset.disabled = false; };
reset.onclick = () => { if (!S) return; S.sel = null; S.wide.fill(1); mine = false; paint(); place(); bar(); };
let from = null, over = null, was = null; const cell = e => { const r = strip.getBoundingClientRect(); return Math.max(0, Math.min(S.L - 1, Math.floor((e.clientX - r.left) / r.width * S.L))); };
strip.addEventListener('pointerdown', e => { if (!S || e.button) return; was = S.sel; from = over = cell(e); strip.setPointerCapture(e.pointerId); choose(from, from); });
strip.addEventListener('pointermove', e => { if (from == null || !S) return; const l = cell(e); if (l !== over) choose(from, over = l); });
strip.addEventListener('pointerup', e => { if (from == null || !S) return; const l = cell(e); if (l === from && was && was[0] === l && was[1] === l) choose(null); from = null; frame(); }); // a second tap lets go
strip.addEventListener('pointercancel', () => { from = null; });
let head = 0; strip.addEventListener('keydown', e => {
  if (!S) return; const d = {ArrowLeft: -1, ArrowRight: 1}[e.key]; if (e.key === 'Escape' && S.sel) choose(null); else if (!d) return;
  else if (!S.sel) { head = 0; choose(0, 0); } else { const tail = head === S.sel[0] ? S.sel[1] : S.sel[0]; head = Math.max(0, Math.min(S.L - 1, (head === S.sel[0] || head === S.sel[1] ? head : S.sel[1]) + d)); choose(e.shiftKey ? tail : head, head); }
  e.preventDefault(); frame();
});
export const last = () => S?.last;
export const onPick = f => { pick = f; };
const ray = new THREE.Raycaster(), tip = document.getElementById('tip'); let down = null;
function hit(e) { if (!S) return null; const r = cv.getBoundingClientRect(); ray.params.Points.threshold = S.st * (e.pointerType === 'touch' ? 1.6 : .55); ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), cam); const o = ray.intersectObject(S.pts).sort((a, b) => a.distanceToRay - b.distanceToRay)[0]; return o && !(S.ffs && o.index % S.per >= S.ffs[Math.floor(o.index / S.per)]) ? {l: Math.floor(o.index / S.per), i: o.index % S.per, x: e.clientX - r.left, y: e.clientY - r.top} : null; }
let wait = 0; cv.addEventListener('pointermove', e => { if (e.pointerType === 'touch' || e.buttons || performance.now() - wait < 50) return; wait = performance.now(); const h = hit(e); tip.hidden = !h; if (h) { tip.textContent = `Layer ${h.l}, neuron ${h.i}` + (S.n && S.say ? S.say(S.n[h.l * S.per + h.i] / 127) : S.n ? `: ${(S.n[h.l * S.per + h.i] / 127 * S.peak[h.l]).toFixed(3)}` : ''); tip.style.left = Math.min(h.x + 12, el.clientWidth - 210) + 'px'; tip.style.top = h.y + 12 + 'px'; } });
cv.addEventListener('pointerleave', () => { tip.hidden = true; });
cv.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
cv.addEventListener('pointerup', e => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < (e.pointerType === 'touch' ? 9 : 4)) { const h = hit(e); if (h) pick(h.l, h.i); } });
