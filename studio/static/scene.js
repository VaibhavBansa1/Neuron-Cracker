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
let mine = false, fitting = false; const fit = document.createElement('button'); fit.id = 'fit3d'; fit.textContent = 'Show all layers'; fit.hidden = true; el.append(fit); fit.onclick = () => frame();
ctl.addEventListener('change', () => { if (!fitting && S) { mine = true; fit.hidden = false; } draw(); });
export const camera = () => [...cam.position.toArray(), ...ctl.target.toArray()];
const size = () => { if (!R || !el.clientWidth) return; const w = el.clientWidth, h = el.clientHeight; R.setPixelRatio(Math.min(devicePixelRatio, 2)); R.setSize(w, h, false); cam.aspect = w / h; if (mine) { cam.updateProjectionMatrix(); draw(); } else frame(); };
new ResizeObserver(size).observe(el);
function frame() {
  if (!S) return draw(); mine = false; fitting = true; fit.hidden = true;
  // step back and recentre until every layer is on screen
  const x = S.len / 2, y = S.h / 2 + .9, dir = new THREE.Vector3(-.36, .3, 1).normalize(), v = new THREE.Vector3(); let d = S.h, tx = 0, ty = 0;
  for (let k = 0; k < 200; k++) {
    ctl.target.set(tx, ty, 0); cam.position.copy(dir).multiplyScalar(d).add(ctl.target); cam.lookAt(ctl.target); cam.updateMatrixWorld(); cam.updateProjectionMatrix();
    let a = [9, -9, 9, -9]; for (const i of [-x, x]) for (const j of [-y, y]) for (const z of [-y, y]) { v.set(i, j, z).applyMatrix4(cam.matrixWorldInverse); if (v.z > -.5) { a = null; continue; } v.applyMatrix4(cam.projectionMatrix); if (a) a = [Math.min(a[0], v.x), Math.max(a[1], v.x), Math.min(a[2], v.y), Math.max(a[3], v.y)]; }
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
export function wipe() { if (G) { scene.remove(G); G.traverse(o => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); }); } G = S = null; mine = false; fit.hidden = true; draw(); }
export function build(L, per, ffs) {
  wipe();
  G = new THREE.Group(); scene.add(G);
  const cols = Math.ceil(Math.sqrt(per)), rows = Math.ceil(per / cols), h = 7, st = h / cols, gap = Math.max(1.05, 30 / L), len = gap * (L - 1);
  const pos = new Float32Array(L * per * 3);
  const at = (l, i) => [l * gap - len / 2, h / 2 - Math.floor(i / cols) * st, (i % cols) * st - h / 2];
  for (let l = 0; l < L; l++) for (let i = 0; i < per; i++) pos.set(at(l, ffs && i >= ffs[l] ? 0 : i), (l * per + i) * 3);
  const g = new THREE.BufferGeometry(), col = new Float32Array(L * per * 3);
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const pts = new THREE.Points(g, new THREE.PointsMaterial({size: st * 1.15, vertexColors: true})); G.add(pts);
  const frames = [], q = h / 2 + st;
  for (let l = 0; l < L; l++) {
    const x = l * gap - len / 2, fg = new THREE.BufferGeometry().setFromPoints([[q, q], [q, -q], [-q, -q], [-q, q]].map(([y, z]) => new THREE.Vector3(x, y, z)));
    const f = new THREE.LineLoop(fg, new THREE.LineBasicMaterial({color: '#33424d'})); G.add(f); frames.push(f);
    if (l % Math.ceil(L / 10) === 0 || l === L - 1) { const s = label(l); s.position.set(x, -q - .6, q); G.add(s); }
  }
  const wg = new THREE.BufferGeometry(), wires = new THREE.LineSegments(wg, new THREE.LineBasicMaterial({vertexColors: true, transparent: true, opacity: .75})); G.add(wires);
  S = {L, per, ffs, at, pts, col, frames, wires, len, h, st}; clear(); frame();
}
export function clear() {
  if (!S) return; for (let i = 0; i < S.col.length; i += 3) S.col.set(COLD, i);
  S.pts.geometry.attributes.color.needsUpdate = true; S.wires.visible = false; S.n = null; draw();
}
export function show(v) {
  if (!S) return; const b = Uint8Array.from(atob(v.neurons), c => c.charCodeAt(0)), n = new Int8Array(b.buffer); S.n = n; S.peak = v.peak; S.say = v.say; S.last = v;
  for (let i = 0; i < n.length; i++) { const a = Math.abs(n[i]) / 127, k = Math.min(1, a * 1.8), c = n[i] < 0 ? NEG : POS, j = i * 3; S.col[j] = COLD[0] + (c[0] - COLD[0]) * k; S.col[j + 1] = COLD[1] + (c[1] - COLD[1]) * k; S.col[j + 2] = COLD[2] + (c[2] - COLD[2]) * k; }
  S.pts.geometry.attributes.color.needsUpdate = true;
  const mx = {}; for (const w of v.wires) mx[w[0]] = Math.max(mx[w[0]] || 1e-9, Math.abs(w[3]));
  const p = [], c = []; for (const [l, a, z, s] of v.wires) { if (a >= S.per || z >= S.per) continue; const k = Math.abs(s) / mx[l], o = (s < 0 ? NEG : POS).map(x => x * (.12 + .7 * k)); p.push(...S.at(l, a), ...S.at(l + 1, z)); c.push(...o, ...o); }
  S.wires.geometry.dispose(); S.wires.geometry = new THREE.BufferGeometry(); S.wires.geometry.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); S.wires.geometry.setAttribute('color', new THREE.Float32BufferAttribute(c, 3)); S.wires.visible = true; draw();
}
export function mark(hot, cool) { if (!S) return; S.frames.forEach((f, l) => f.material.color.set(hot.has(l) ? '#ff6a33' : cool.has(l) ? '#4c9dff' : '#33424d')); draw(); }
export const last = () => S?.last;
export const onPick = f => { pick = f; };
const ray = new THREE.Raycaster(), tip = document.getElementById('tip'); let down = null;
function hit(e) { if (!S) return null; const r = cv.getBoundingClientRect(); ray.params.Points.threshold = S.st * (e.pointerType === 'touch' ? 1.6 : .55); ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), cam); const o = ray.intersectObject(S.pts).sort((a, b) => a.distanceToRay - b.distanceToRay)[0]; return o && !(S.ffs && o.index % S.per >= S.ffs[Math.floor(o.index / S.per)]) ? {l: Math.floor(o.index / S.per), i: o.index % S.per, x: e.clientX - r.left, y: e.clientY - r.top} : null; }
let wait = 0; cv.addEventListener('pointermove', e => { if (e.pointerType === 'touch' || e.buttons || performance.now() - wait < 50) return; wait = performance.now(); const h = hit(e); tip.hidden = !h; if (h) { tip.textContent = `Layer ${h.l}, neuron ${h.i}` + (S.n && S.say ? S.say(S.n[h.l * S.per + h.i] / 127) : S.n ? `: ${(S.n[h.l * S.per + h.i] / 127 * S.peak[h.l]).toFixed(3)}` : ''); tip.style.left = Math.min(h.x + 12, el.clientWidth - 210) + 'px'; tip.style.top = h.y + 12 + 'px'; } });
cv.addEventListener('pointerleave', () => { tip.hidden = true; });
cv.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
cv.addEventListener('pointerup', e => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < (e.pointerType === 'touch' ? 9 : 4)) { const h = hit(e); if (h) pick(h.l, h.i); } });
