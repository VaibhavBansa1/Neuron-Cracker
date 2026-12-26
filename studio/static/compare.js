import {stale, view, $, esc, vis, pct, say, api, get, guard, lines, page, go, state, switchOff, working} from '/static/app.js';
// ---------- shared 3D view: it moves to whichever page is open ----------
let atlas = null, sets = [], back = null;
addEventListener('page', e => {
  const p = e.detail, home = p === 'prompts' ? $('stage2') : $('stageHome');
  if ($('stage').parentElement !== home) { home.prepend($('stage')); if (p === 'prompts') { back = view.last(); if (atlas) paintAtlas(); else view.clear(); } else { view.clear(); if (back) view.show(back); names('positive', 'negative'); } }
  $('stage2').hidden = !atlas;
});
addEventListener('model', () => { atlas = null; back = null; $('found').innerHTML = ''; $('stage2').hidden = true; });
const names = (a, b) => { $('lp').textContent = a; $('ln').textContent = b; };
function paintAtlas() { names(atlas.A, atlas.B); view.show({neurons: atlas.neurons, peak: atlas.layers.map(() => 1), wires: [], say: x => Math.abs(x) < .02 ? ': no clear preference' : `: lights up more for ${x > 0 ? atlas.A : atlas.B}`}); }

// ---------- compare prompts ----------
const list = i => $(i).value.split('\n').map(x => x.trim()).filter(Boolean);
function count() { for (const g of ['ga', 'gb']) $(g + 'Count').textContent = `${list(g).length} prompts`; }
$('ga').oninput = $('gb').oninput = count;
function useSet() { const s = sets[$('set').value]; if (!s) return; $('gaName').value = s.a; $('gbName').value = s.b; $('ga').value = s.ap.join('\n'); $('gb').value = s.bp.join('\n'); count(); }
$('set').onchange = useSet;
guard(async () => { sets = await get('/api/sets'); $('set').innerHTML = sets.map((s, i) => `<option value="${i}">${esc(s.name)}</option>`).join(''); useSet(); })();
$('stop2').onclick = () => api('/api/stop', {});
$('compare').onclick = go(async () => {
  const A = $('gaName').value.trim() || 'First group', B = $('gbName').value.trim() || 'Second group';
  for await (const o of lines(await api('/api/atlas', {a: list('ga'), b: list('gb'), chat: $('gChat').checked}))) {
    if (o.type === 'progress') $('found').innerHTML = `<p class="hint" role="status">Prompt ${o.n} of ${o.of}…</p>`;
    else if (o.type === 'result') { stale(); atlas = {...o, A, B}; $('stage2').hidden = false; drawAtlas(); paintAtlas(); $('found').scrollIntoView({block: 'nearest'}); }
    else $('found').innerHTML = '<p class="hint">Stopped.</p>';
  }
});
const strip = v => { const lo = Math.min(...v), hi = Math.max(...v), w = hi - lo || 1; return `<svg viewBox="0 0 300 34" preserveAspectRatio="none" aria-hidden="true">${v.map((x, i) => { const a = i < atlas.na; return `<path d="M${(6 + 288 * (x - lo) / w).toFixed(1)} ${a ? 10 : 24}h.01" class="${a ? 'sa' : 'sb'}"/>`; }).join('')}</svg>`; };
function card(n, side) { return `<button class="nc" data-l="${n.layer}" data-i="${n.idx}"><span>Layer ${n.layer}, neuron ${n.idx}</span><span>${pct(n.auc)}</span>${strip(n.values)}<span class="m words"></span></button>`; }
function drawAtlas() {
  const a = atlas, na = a.layers.reduce((s, l) => s + l[0], 0), nb = a.layers.reduce((s, l) => s + l[1], 0), mx = Math.max(1, ...a.layers.map(l => Math.max(l[0], l[1])));
  const xs = a.xy.map(p => p[0]), ys = a.xy.map(p => p[1]), f = (v, l, s) => 12 + s * (v - Math.min(...l)) / ((Math.max(...l) - Math.min(...l)) || 1);
  $('found').innerHTML = `<p class="big">${esc(a.A)} and ${esc(a.B)} ${a.held >= .9 ? 'use clearly different neurons' : a.held >= .7 ? 'use partly different neurons' : 'look almost the same to its neurons'}.</p>
  <p>I picked the 20 best neurons using half of the prompts. They then sorted the other half correctly <b>${pct(a.held)}</b> of the time. Guessing would give about 50%.</p>
  <p>${na.toLocaleString()} neurons light up more for ${esc(a.A)} and ${nb.toLocaleString()} for ${esc(a.B)}, out of ${a.total.toLocaleString()}. With the group labels shuffled, luck alone gives ${a.chance.a.toLocaleString()} and ${a.chance.b.toLocaleString()}.</p>
  <h2>Where they are</h2><div class="lay">${a.layers.map((l, i) => `<span>${i}</span><span class="l"><i class="ba" style="width:${100 * l[0] / mx}%"></i></span><span class="r"><i class="bb" style="width:${100 * l[1] / mx}%"></i></span><span>${l[0]} | ${l[1]}</span>`).join('')}</div>
  <h2>Every prompt as a dot</h2><p class="hint">Prompts that light up similar neurons sit close together. Tap a dot to read it.</p>
  <svg id="cloud" viewBox="0 0 344 224" role="img" aria-label="Map of prompts">${a.xy.map((p, i) => `<circle cx="${f(p[0], xs, 320).toFixed(1)}" cy="${f(p[1], ys, 200).toFixed(1)}" r="5" class="${i < a.na ? 'fa' : 'fb'}" data-p="${i}"/>`).join('')}</svg><p class="m" id="said" aria-live="polite">&nbsp;</p>
  ${[['a', a.A], ['b', a.B]].map(([k, n]) => `<h2>Strongest neurons for ${esc(n)}</h2><p class="hint">Top row of dots is ${esc(a.A)}, bottom row is ${esc(a.B)}. The percentage is how reliably it separates them. Tap one for its words.</p>${a[k].slice(0, 8).map(x => card(x, k)).join('')}<button data-off="${k}">Switch off the top 40 and try it</button>`).join('')}
  <p class="hint">Lighting up is not proof that the model needs a neuron. Switch the neurons off and run some text to find out. They may also respond to the wording, not only the topic.</p>`;
}
const words = async b => { const d = await get(`/api/neuron/${b.dataset.l}/${b.dataset.i}`); b.querySelector('.words').innerHTML = `when positive, pushes toward: ${d.up.map(vis).join(', ')}`; };
$('found').onclick = guard(async e => {
  const c = e.target.closest('.nc'), o = e.target.closest('[data-off]'); if (e.target.dataset.p) { document.querySelectorAll('#cloud .on').forEach(x => x.classList.remove('on')); e.target.classList.add('on'); $('said').textContent = atlas.prompts[e.target.dataset.p]; }
  else if (c) await words(c); else if (o) { const n = atlas[o.dataset.off]; switchOff(n.map(x => [x.layer, x.idx])); page('play'); say(`${n.length} ${o.dataset.off === 'a' ? atlas.A : atlas.B} neurons are switched off. Press Run to see what changes.`); }
});
addEventListener('pick', guard(async e => { const [l, i] = e.detail, d = await get(`/api/neuron/${l}/${i}`); say(`Layer ${l}, neuron ${i} pushes toward: ${d.up.slice(0, 5).map(x => x.trim()).join(', ')}`); }));

// ---------- compare models ----------
addEventListener('models', e => { const o = e.detail.map(m => `<option value="${esc(m.path)}">${esc(m.file)}</option>`).join(''); for (const s of ['ma', 'mb']) { const v = $(s).value; $(s).innerHTML = o; if (v) $(s).value = v; } if ($('ma').dataset.set) return; const g = r => e.detail.find(m => r.test(m.file))?.path; $('ma').value = g(/gemma-3-1b.*q8/i) || g(/gemma-3/i) || $('ma').value; $('mb').value = g(/gemma-4.*q8/i) || g(/gemma-4/i) || $('mb').value; $('ma').dataset.set = 1; });
$('diff').onclick = guard(async () => {
  $('diff').disabled = true; $('diffOut').innerHTML = '<p class="hint" role="status">Reading both files. The first time takes up to a minute…</p>';
  try { const a = await get('/api/anatomy', {path: $('ma').value}), b = await get('/api/anatomy', {path: $('mb').value}); drawDiff(a, b); } catch (x) { $('diffOut').innerHTML = ''; throw x; } finally { $('diff').disabled = false; }
});
const GB = b => b >= 1e8 ? (b / 1e9).toFixed(2) + ' GB' : (b / 1e6).toFixed(1) + ' MB';
function tower(m) { const mx = Math.max(...m.layers.map(l => l.ff), 1); return `<div class="tower">${m.layers.map((l, i) => `<i class="${l.local ? 'loc' : 'glo'}${l.src !== i ? ' bor' : ''}" style="height:${20 + 80 * l.ff / mx}%" title="Layer ${i}: ${l.ff.toLocaleString()} neurons, sees ${l.local ? 'recent words' : 'everything'}${l.src !== i ? `, borrows memory from layer ${l.src}` : ''}"></i>`).join('')}</div>`; }
const PC = ['p0', 'p1', 'p2', 'p3', 'p4', 'p5'], ALL = ['Word table', 'Per-layer word table', 'Neurons (MLP)', 'Attention', 'Per-layer mixing', 'Small parts'];
function spend(m) { const t = m.parts.reduce((s, p) => s + p.bytes, 0); return `<div class="spend">${m.parts.map(p => `<i class="${PC[ALL.indexOf(p.name)]}" style="width:${100 * p.bytes / t}%"></i>`).join('')}</div>`; }
function bitBox(x) {
  if (!x) return '<p class="hint">Not there, or stored in a format this view cannot read yet.</p>'; const mh = Math.max(...x.hist);
  return `<p>${x.kind}: uses <b>${x.useful} of ${x.bits} bits</b></p><div class="hist">${x.hist.map(v => `<i style="height:${100 * v / mh}%"></i>`).join('')}</div><p class="hint">Stored values, most negative to most positive. ${pct(x.zero)} are exactly zero.</p><div class="ones">${x.ones.map((v, k) => `<span title="Bit ${k} is 1 in ${pct(v)}"><b style="opacity:${.15 + .85 * Math.min(1, Math.abs(v - .5) * 4)}"></b>${Math.round(v * 100)}</span>`).reverse().join('')}</div><p class="hint">How often each bit is 1, in percent, highest bit first. 50 means it looks random.</p>`;
}
function drawDiff(a, b) {
  const has = ALL.filter(p => a.bits[p] || b.bits[p]), ta = a.parts.reduce((s, p) => s + p.bytes, 0), tb = b.parts.reduce((s, p) => s + p.bytes, 0), at = (m, p) => m.parts.find(x => x.name === p)?.bytes || 0;
  $('diffOut').innerHTML = `<h2>Design</h2><table class="facts"><thead><tr><th></th><th>${esc(a.name || a.file)}</th><th>${esc(b.name || b.file)}</th></tr></thead><tbody>${a.facts.map(([k, v], i) => { const w = b.facts[i][1]; return `<tr class="${String(v) === String(w) ? '' : 'new'}"><th>${esc(k)}</th><td>${esc(v)}</td><td>${esc(w)}</td></tr>`; }).join('')}</tbody></table>
  <h2>Layers</h2><p class="hint">Taller means more neurons. <i class="k glo"></i>sees the whole text <i class="k loc"></i>sees recent words only <i class="k loc bor"></i>borrows memory from an earlier layer</p><div class="pair">${[a, b].map(m => `<div><p>${esc(m.name || m.file)}</p>${tower(m)}</div>`).join('')}</div>
  <h2>Where the bits are spent</h2><div class="pair one">${[a, b].map(m => `<div><p>${esc(m.name || m.file)}, ${GB(m.parts.reduce((s, p) => s + p.bytes, 0))}</p>${spend(m)}</div>`).join('')}</div>
  <table class="facts"><tbody>${ALL.map((p, i) => at(a, p) + at(b, p) ? `<tr><th><i class="k ${PC[i]}"></i>${p}</th><td>${at(a, p) ? `${GB(at(a, p))} (${pct(at(a, p) / ta)})` : 'none'}</td><td>${at(b, p) ? `${GB(at(b, p))} (${pct(at(b, p) / tb)})` : 'none'}</td></tr>` : '').join('')}</tbody></table>
  <h2>The bits themselves</h2><p class="hint">The two models were trained separately, so a bit in one has no matching bit in the other. This compares the overall pattern. It is only a fair comparison when both sides use the same format.</p>
  ${has.map(p => `<h3>${p}</h3><div class="pair">${[a, b].map(m => `<div><p class="hint">${esc(m.name || m.file)}</p>${bitBox(m.bits[p])}</div>`).join('')}</div>`).join('')}`;
}
if (!state.busy) working(false);
