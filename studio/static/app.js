import * as view from '/static/scene.js';
export {view, $, esc, vis, pct, say, api, get, guard, lines, page, phone, go, working, val, once, sampling, num, edits};
export const state = {get info() { return info; }, get busy() { return busy; }, get rows() { return rows; }, get cut() { return cut; }, get plen() { return plen; }};
export const stale = () => { old = true; };
const $ = i => document.getElementById(i), esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const vis = s => esc(s).replace(/\n/g, '↵').replace(/^ /, '·') || '∅';
const num = i => Number($(i).value), pct = p => p == null ? '' : p >= .9995 ? '100%' : (p * 100).toFixed(1) + '%';
const phone = matchMedia('(max-width:1000px)');
let steers = [], steerAll = false, used = {}, old = false, offs = [], info = null, rows = [], flips = [], runs = [], pinned = null, sel = -1, cut = 0, busy = false, plen = 0;
function say(t, bad) { $('msg').hidden = !t; $('msg').textContent = t || ''; $('msg').className = bad ? 'bad' : ''; }
async function api(u, body, method) {
  const r = await fetch(u, body === undefined ? {} : {method: method || 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!r.ok) { let d; try { d = (await r.json()).detail; } catch {} if (r.status === 404 && d === 'Not Found') d = 'The studio that is running is older than this page. Double-click start.bat, type R and press Enter, then refresh this page.'; throw Object.assign(Error(typeof d === 'string' ? d : 'The studio could not do that.'), {status: r.status}); } return r;
}
const get = async (u, b) => (await api(u, b)).json();
// the studio holds one text at a time. If it now holds another one (a second tab, a restart, a comparison), give it ours again
async function resync() { for await (const o of lines(await api('/api/run', {ids: rows.map(r => r.id), edits: used, sampling: sampling(0), n: 0}))); old = false; }
async function peek(i) {
  const ids = rows.map(r => r.id), ask = () => get(`/api/view/${i}?mark=${ids.length}-${ids.reduce((s, x) => (s * 31 + x) % 1000003, 7)}`); if (old) await resync();
  try { return await ask(); } catch (e) { if (e.status !== 404 && e.status !== 409) throw e; await resync(); return ask(); }
}
const guard = f => async (...a) => { try { await f(...a); } catch (e) { say(e instanceof TypeError ? 'The studio is not answering. Check that the PC is on and Tailscale is connected.' : e.message, true); } };
async function* lines(r) { const d = r.body.getReader(), t = new TextDecoder(); let s = ''; for (;;) { const {value, done} = await d.read(); if (done) break; s += t.decode(value, {stream: true}); const p = s.split('\n'); s = p.pop(); for (const l of p) { const o = JSON.parse(l); if (o.type === 'error') throw Error(o.text); yield o; } } }
function working(b) { busy = b; $('stop2').hidden = $('stop3').hidden = !b; $('askGo').disabled = b || !rows.length; for (const i of ['run', 'again', 'open', 'scan', 'export', 'compare', 'stGo', 'stNine', 'lnGo', 'mmGo', 'mmNext', 'mmTen', 'mmAdd', 'mmTry', 'mmRace']) $(i).disabled = b || (i !== 'open' && !info?.L); $('unload').disabled = b || !info; $('cont').disabled = b || !rows.length; $('stop').hidden = !b; $('scrub').disabled = b; }

// ---------- models ----------
let acts = []; const ACT = {silu: 'SiLU', relu: 'ReLU', gelu: 'GELU', tanh: 'Tanh', sigmoid: 'Sigmoid', identity: 'Nothing (straight line)', zero: 'Zero (switched off)'};
function fillActs(base) { $('acBase').textContent = ACT[base]; $('acFn').innerHTML = [...acts].sort((a, b) => (a !== 'relu') - (b !== 'relu')).filter(a => a !== base).map(a => `<option value="${a}">${ACT[a]}</option>`).join(''); }
async function list(choose) {
  const d = await get('/api/models'); $('model').innerHTML = d.models.map(m => `<option value="${esc(m.path)}">${esc(m.file)} (${(m.bytes / 1e9).toFixed(2)} GB, ${esc(m.where)})</option>`).join('') || '<option value="">No GGUF files found</option>';
  acts = d.acts; fillActs('silu'); dispatchEvent(new CustomEvent('models', {detail: d.models}));
  $('facts').textContent = d.gpu; const p = choose || d.loaded; if (p) $('model').value = p; return d;
}
const open = guard(async () => {
  if (!$('model').value) return say('Put a .gguf file in the models folder, or press "Add a GGUF".', true);
  say('Opening the model…'); working(true); $('stop').hidden = true;
  try {
    info = await get('/api/open', {path: $('model').value}); rows = []; flips = []; steers = []; runs = []; pinned = null; sel = -1; paint(); drawRuns(); drawFlips();
    const L = info.L || Math.max(0, ...info.layers.map(l => l.id + 1)), ff = info.FF || Number(info.meta[info.arch + '.feed_forward_length']) || 1024;
    $('empty').hidden = true; view.build(L, Math.min(Array.isArray(ff) ? 2048 : ff, info.L ? 12288 : 2048), info.ffs); offs = []; dispatchEvent(new Event('model'));
    $('facts').textContent = `${info.name || info.file}: ${info.arch}, ${L} layers, ${(info.params / 1e6).toFixed(0)}M numbers`;
    $('fxT').innerHTML = info.layers.flatMap(l => l.tensors).filter(t => t.name.endsWith('.weight')).map(t => `<option>${esc(t.name)}</option>`).join('');
    $('chat').parentElement.hidden = $('askAs').hidden = !info.chat; if (!info.chat) $('askAs').value = 'raw'; if (info.act) fillActs(info.act); drawFile(); say(info.why || '', false); if (info.why) tab('filet'); edited();
  } finally { working(false); }
});
const blank = Object.fromEntries(['filet', 'bits', 'neuron', 'fxT'].map(i => [i, $(i).innerHTML]));  // how these looked before any model
const unload = guard(async () => {
  say('Unloading the model…'); working(true); $('stop').hidden = true;
  try {
    const d = await get('/api/unload', {}); info = null; rows = []; flips = []; steers = []; offs = []; runs = []; pinned = null; sel = -1; paint(); drawRuns(); drawFlips(); token();
    view.wipe(); $('empty').hidden = false; for (const i in blank) $(i).innerHTML = blank[i]; dispatchEvent(new Event('model')); $('facts').textContent = 'No model is loaded';
    say('Model unloaded.' + (d.free ? ` ${(d.free / 1e9).toFixed(1)} GB of graphics memory is free now.` : '') + ' Press Open to load one again.');
  } finally { working(false); }
});
// starts the studio again, waits for the new one, then refreshes the page with the same model
const restart = guard(async () => {
  if ((rows.length || flips.length) && !confirm('Restart the studio? The text and your changes on this page will clear.')) return;
  const {born} = await get('/api/restart', {}); try { sessionStorage.setItem('bm-model', info ? $('model').value : ''); } catch {}
  say('Restarting the studio. This page refreshes by itself.'); working(true); $('open').disabled = $('restart').disabled = true; $('stop').hidden = $('stop2').hidden = $('stop3').hidden = true;
  for (const end = Date.now() + 9e4; Date.now() < end;) { await new Promise(f => setTimeout(f, 700)); try { const r = await fetch('/api/models', {signal: AbortSignal.timeout(4000)}); if (r.ok && (await r.json()).born !== born) return location.reload(); } catch {} }
  $('restart').disabled = false; working(false); throw Error('The studio did not come back. Look at its window on the PC, or double-click start.bat.');
});
$('restart').onclick = restart; $('open').onclick = open; $('unload').onclick = unload; $('add').onclick = () => $('file').click(); $('file').onchange = () => add($('file').files[0]);
const add = guard(async f => { if (!f) return; say(`Copying ${f.name} into the models folder…`); const r = await fetch('/api/upload?name=' + encodeURIComponent(f.name), {method: 'PUT', body: f}); const d = await r.json(); if (!r.ok) throw Error(d.detail); await list(d.path); await open(); });
addEventListener('dragover', e => e.preventDefault()); addEventListener('drop', e => { e.preventDefault(); add(e.dataTransfer.files[0]); });

// ---------- light and dark ----------
function theme(t, keep) { document.documentElement.dataset.theme = t; $('theme').textContent = t === 'dark' ? 'Light' : 'Dark'; $('theme').setAttribute('aria-label', `Switch to ${t === 'dark' ? 'light' : 'dark'} mode`); document.querySelector('meta[name=theme-color]').content = getComputedStyle(document.body).getPropertyValue('--bg').trim(); if (keep) try { localStorage.setItem('bm-theme', t); } catch {} }
theme(document.documentElement.dataset.theme); $('theme').onclick = () => theme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark', true);

// ---------- pages on a phone ----------
function page(p) { document.body.dataset.page = p; document.querySelectorAll('nav button').forEach(b => b.dataset.page === p ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current')); document.querySelector('main').scrollTop = 0; dispatchEvent(new CustomEvent('page', {detail: p})); }
document.addEventListener('click', e => { if (e.target.dataset?.goto) page(e.target.dataset.goto); });
document.querySelector('nav').onclick = e => { const b = e.target.closest('[data-page]'); if (b) page(b.dataset.page); };

// ---------- settings ----------
function edits(start) {
  if ($('bypass').checked) return {};
  const e = {};
  if ($('qb').value) e.quant = num('qb');
  if (flips.length) e.flips = flips.map(({tensor, block, byte, bit}) => ({tensor, block, byte, bit}));
  if (num('acPercent') > 0) e.act = {fn: $('acFn').value, percent: num('acPercent'), scope: $('acScope').value, seed: num('acSeed')};
  if (offs.length) e.off = offs;
  if (steers.length) e.steer = steers.map(x => ({...x, start: steerAll ? 0 : start}));
  return e;
}
const sampling = seed => ({temperature: num('temperature'), top_k: num('top_k'), top_p: num('top_p'), seed});
function summary(e) { const o = []; if (e.flips) o.push(e.flips.length + (e.flips.length > 1 ? ' bits flipped' : ' bit flipped')); if (e.off) o.push(`${e.off.length} neurons off`); if (e.act) o.push(`${e.act.percent}% ${e.act.fn} ${e.act.scope}`); if (e.quant) o.push(`${e.quant}-bit weights`); if (e.steer) o.push(...e.steer.map(x => `${x.label} ${Math.abs(x.strength).toFixed(1)}`)); return o.join(', ') || 'original'; }
function edited() {
  document.querySelectorAll('#bench output').forEach(o => { const i = o.parentElement.querySelector('input'); o.textContent = i.id === 'acPercent' ? i.value + '%' : i.id === 'temperature' && +i.value === 0 ? '0 (always the top word)' : i.value; });
  $('stNow').textContent = steers.length ? steers.map(x => `${x.label} ${Math.abs(x.strength).toFixed(1)}`).join(', ') : 'Not steering.';
  const e = edits(0); document.querySelectorAll('[data-edit]').forEach(s => { s.dataset.on = !!e[s.dataset.edit]; });
  const hot = new Set((e.flips || []).map(f => Number(/blk\.(\d+)/.exec(f.tensor)?.[1] ?? -1))), cool = new Set(); if (e.steer) for (let l = e.steer[0].from_layer; l <= e.steer[0].to_layer; l++) cool.add(l); view.mark(hot, cool); $('dot').hidden = !Object.keys(e).length; $('prompt').readOnly = $('lockText').checked;
}
$('bench').addEventListener('input', edited); 
export function setSteers(list, all) { steers = list; steerAll = all; edited(); }
export function setBits(b) { $('qb').value = b; edited(); }
export function switchOff(list) { offs = list; $('offBox').hidden = !offs.length; $('offList').textContent = offs.slice(0, 12).map(([l, i]) => `layer ${l} neuron ${i}`).join(', ') + (offs.length > 12 ? ` and ${offs.length - 12} more` : ''); edited(); }
$('offClear').onclick = () => switchOff([]);
$('undo').onclick = () => { switchOff([]); flips = []; $('acPercent').value = 0; $('qb').value = ''; setSteers([], false); dispatchEvent(new Event('unsteer')); $('bypass').checked = false; drawFlips(); edited(); };

// ---------- running ----------
function text() { const t = $('prompt').value; return $('chat').checked && info.chat ? info.chat[0] + t + info.chat[1] : t; }
async function once(req, fresh) {
  // req: text (a fresh start) or ids (an exact past), plus add (new words after it) and tail (kept words after those)
  if (!$('lockSeed').checked) { $('seed').value = Math.floor(Math.random() * 1e6); }
  const seed = num('seed'), n = req.n ?? num('n'), body = {ids: req.ids, text: req.text, add: req.add, tail: req.tail, sampling: sampling(seed)}; let first = true, end = '', start = req.ids?.length;
  // steering starts where the new text starts, so count the tokens first when there is typed text in the request
  if (!req.ids || req.add) for await (const o of lines(await api('/api/run', {...body, edits: {}, n: 0}))) if (o.type === 'prompt') start = o.rows.length;
  const e = edits(start); used = e; old = false;
  for await (const o of lines(await api('/api/run', {...body, edits: e, n, fresh, live_ms: phone.matches ? 300 * Math.max(1, info.L * info.FF / 6e4) : 0}))) {
    if (o.type === 'prompt') { rows = o.rows; plen = req.origin ?? rows.length; sel = req.sel ?? rows.length - 1; paint(); view.show(o.view); }
    else if (o.type === 'token') { rows.push(o.row); sel = rows.length - 1; paint(first); first = false; if (o.row.neurons) view.show(o.row); if (!phone.matches || o.row.neurons) token(); }
    else end = o.end;
  }
  if (rows.length) view.show(await peek(sel));
  const out = rows.slice(start).map(r => r.piece).join(''), run = {n: runs.length + 1, sum: summary(e), seed: num('temperature') ? seed : 'none', out, ids: rows.map(r => r.id), start, end};
  if (n) { runs.push(run); if (pinned == null) pinned = 0; drawRuns(); } return run;
}
const go = f => guard(async () => { if (busy) return; if (!info?.L) return say('Open a model that can run first.', true); say(''); working(true); try { await f(); } finally { working(false); paint(); token(); } });
$('run').onclick = go(async () => { const r = await once({text: text()}); if (r.end === 'broken') say('The model\'s output stopped being a number. This change killed it completely.', true); });
$('again').onclick = go(async () => { const o = []; for (let i = 0; i < 5; i++) { const r = await once({text: text()}, true); o.push(r.ids.join()); if (r.end === 'stopped') return; } const u = new Set(o).size; say(u === 1 ? 'All 5 runs gave exactly the same tokens.' : `5 runs gave ${u} different texts.` + ($('lockSeed').checked ? '' : ' Randomness is not frozen.')); });
$('cont').onclick = go(async () => { const origin = plen; const ids = rows.slice(0, cut).map(r => r.id); await once({ids, origin: Math.min(origin, cut)}); });
$('stop').onclick = $('stop3').onclick = () => api('/api/stop', {});
// ask something new after whatever is left of the text
$('askGo').onclick = go(async () => {
  const t = $('ask').value; if (!t.trim()) return say('Type your question first.', true);
  let add = t; const ids = rows.slice(0, cut).map(r => r.id);
  if ($('askAs').value === 'chat' && info.chat) { const [pre, post] = info.chat, tag = post.split('\n')[0]; add = (rows[cut - 1].piece === tag ? '\n' : tag + '\n') + pre + t + post; }
  $('ask').value = ''; await once({ids, add});
});
$('ask').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !phone.matches) { e.preventDefault(); $('askGo').click(); } });
async function swap(keep) {
  const w = $('newWord').value, at = sel; if (!w) return say('Type the new word first.', true); if (at === 0) return say('The first token cannot be changed here. Edit your text at the top instead.', true);
  const add = /^\s/.test(rows[at].piece) && !/^\s/.test(w) ? ' ' + w : w, ids = rows.slice(0, at).map(r => r.id), o = Math.min(plen, at);
  if (keep) { await once({ids, add, tail: rows.slice(at + 1).map(r => r.id), n: 0, origin: o, sel: at}); say('Word changed, the rest kept. Tap later words to see what the model now thinks of them.'); }
  else await once({ids, add, origin: o});
}
$('prompt').addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) $('run').click(); });

// ---------- the tape: drag the red handle back ----------
function paint() {
  cut = rows.length; $('scrub').max = Math.max(1, rows.length); $('scrub').value = cut;
  $('tape').innerHTML = rows.map((r, i) => `<span data-i="${i}" class="${i >= plen ? 'new' : ''}${i === sel ? ' sel' : ''}" style="--c:${shade(r.p)}" title="${r.p == null ? '' : 'The model gave this ' + pct(r.p)}">${esc(r.piece).replace(/\n/g, '↵\n')}</span>`).join('') + (rows.length ? '<span id="grip" title="Drag back to rewind"></span>' : '');
  $('tape').scrollTop = 1e6;
}
const shade = p => p == null ? 'var(--edge)' : `color-mix(in srgb, var(--hot) ${Math.round(25 + 75 * (1 - p))}%, var(--panel))`;
function setCut(c) { cut = Math.max(1, Math.min(rows.length, c)); $('scrub').value = cut; document.querySelectorAll('#tape [data-i]').forEach(s => s.classList.toggle('gone', +s.dataset.i >= cut)); const g = $('grip'); if (g) { const n = document.querySelector(`#tape [data-i="${cut - 1}"]`); n.after(g); } }
let pulling = false, seen = 0;
function showCut() { const my = ++seen; choose(cut - 1, () => my === seen); }
$('scrub').oninput = () => { setCut(+$('scrub').value); showCut(); };
$('tape').addEventListener('pointerdown', e => { if (e.target.id === 'grip' && !busy) { pulling = true; $('tape').setPointerCapture(e.pointerId); } });
$('tape').addEventListener('pointermove', e => { if (!pulling) return; const t = document.elementFromPoint(e.clientX, e.clientY)?.closest?.('#tape [data-i]'); if (t && +t.dataset.i + 1 !== cut) { setCut(+t.dataset.i + 1); showCut(); } });
$('tape').addEventListener('pointerup', e => { if (pulling) { pulling = false; return; } const t = e.target.closest('[data-i]'); if (t && !busy) choose(+t.dataset.i); });
const choose = guard(async (i, ok = () => true) => { if (busy || !rows[i]) return; sel = i; document.querySelectorAll('#tape [data-i]').forEach(s => s.classList.toggle('sel', +s.dataset.i === i)); tab('token'); token(); const v = await peek(i); if (ok() && sel === i) view.show(v); });

// ---------- inspector ----------
function tab(t) { document.querySelectorAll('[data-tab]').forEach(b => { const on = b.dataset.tab === t; b.setAttribute('aria-selected', on); $(b.dataset.tab).hidden = !on; }); }
document.querySelector('.tabs').onclick = e => { if (e.target.dataset.tab) tab(e.target.dataset.tab); };
const bar = (a, b, p, x = '') => `<div class="bar" style="--w:${p || 0}"${x}><span>${a}</span><span>${b}</span><span>${pct(p)}</span></div>`;
function token() {
  const r = rows[sel]; if (!r) { $('token').innerHTML = '<p class="hint">Run some text, then click a word in it.</p>'; return; } const nx = rows[sel + 1]?.id;
  $('token').innerHTML = `<h2>After "${vis(r.piece)}" it expects</h2>` + r.next.map(([i, t, p]) => `<button class="bar${i === nx ? ' pick1' : ''}" style="--w:${p}" data-force="${i}" title="Continue with this word instead"><span></span><span>${vis(t)}</span><span>${pct(p)}</span></button>`).join('') + `<p class="hint">Click a word to force it and continue. ${r.entropy == null ? 'The output is not a number.' : 'Uncertainty: ' + r.entropy.toFixed(2) + ' bits.'}</p><h2>Change this word</h2><input id="newWord" aria-label="New word" placeholder="${vis(r.piece)}" spellcheck="false"><div class="btns" style="margin-top:7px"><button data-swap="0">Rewrite from here</button><button data-swap="1">Keep the rest</button></div><h2>Its best guess at each layer</h2>` + r.lens.map(([t, p], l) => bar(String(l).padStart(2), vis(t), p)).join('') + `<h2>How much each layer added</h2><div class="kv"><dt>Attention</dt><dd>strongest at layer ${top(r.na)}</dd><dt>Neurons</dt><dd>strongest at layer ${top(r.nm)}</dd></div>`;
}
const top = a => a.indexOf(Math.max(...a));
$('token').onclick = e => { if (e.target.dataset.swap) return go(() => swap(e.target.dataset.swap === '1'))(); const b = e.target.closest('[data-force]'); if (!b || busy) return; const at = sel + 1, ids = rows.slice(0, at).map(r => r.id).concat(+b.dataset.force), o = Math.min(plen, at); go(async () => { await once({ids, origin: o}); })(); };
const showNeuron = guard(async (l, i) => {
  if (!info?.L) return; dispatchEvent(new CustomEvent('panel', {detail: 'look'})); if (rows.length && !busy) await peek(rows.length - 1); const d = await get(`/api/neuron/${l}/${i}`), m = Math.max(1e-9, ...d.values.map(Math.abs)); tab('neuron'); if (phone.matches) document.querySelector('.tabs').scrollIntoView({block: 'nearest'});
  $('neuron').innerHTML = `<h2>Layer ${l}, neuron ${i}</h2>` + (d.values.length ? `<p class="hint">Its value at every token in your text. Peak ${m.toFixed(3)}.</p><div class="spark">` + d.values.map((v, k) => `<i title="${esc(rows[k]?.piece ?? '')}: ${v}" style="--c:${v < 0 ? 'var(--cool)' : 'var(--hot)'};--t:${v < 0 ? 50 : 50 - 50 * v / m}%;--h:${50 * Math.abs(v) / m}%"></i>`).join('') + '</div>' : '<p class="hint">Run some text to see when it fires.</p>') + `<h2>When positive, it pushes toward</h2><p class="m">${d.up.map(vis).join(', ')}</p><h2>And away from</h2><p class="m">${d.down.map(vis).join(', ')}</p><p class="hint">This is the direct effect on the output only. Later layers can change it.</p>`;
});
view.onPick((l, i) => document.body.dataset.page === 'prompts' ? dispatchEvent(new CustomEvent('pick', {detail: [l, i]})) : showNeuron(l, i));
function drawFile() {
  const ty = Object.entries(info.types), all = info.layers.flatMap(l => l.tensors.map(t => t.bytes)), mx = Math.max(...info.layers.map(l => l.tensors.reduce((a, t) => a + t.bytes, 0)));
  $('filet').innerHTML = `<h2>${esc(info.file)}</h2><dl class="kv"><dt>Can run here</dt><dd>${info.L ? 'Yes' : 'No, inspect only'}</dd><dt>Type</dt><dd>${esc(info.arch)}</dd><dt>Size</dt><dd>${(info.bytes / 1e9).toFixed(2)} GB, ${all.length} tensors</dd><dt>Formats</dt><dd>${ty.map(([k, v]) => `${esc(k)} ${(v / info.params * 100).toFixed(1)}%`).join(', ')}</dd></dl><h2>Layers</h2>` + info.layers.map(l => { const b = l.tensors.reduce((a, t) => a + t.bytes, 0); return `<details><summary>${l.id < 0 ? 'Outside the layers' : 'Layer ' + l.id}, ${(b / 1e6).toFixed(1)} MB</summary>${l.tensors.map(t => `<p class="m">${esc(t.name)}<br>${t.shape.join(' × ')} ${esc(t.type)}</p>`).join('')}</details>`; }).join('') + '<h2>Settings in the file</h2><dl class="kv">' + Object.entries(info.meta).map(([k, v]) => `<dt>${esc(k.split('.').slice(1).join('.'))}</dt><dd>${esc(v)}</dd>`).join('') + '</dl>';
}

// ---------- bits ----------
const val = v => typeof v === 'number' ? (Math.abs(v) >= 1e4 || (v && Math.abs(v) < 1e-3) ? v.toExponential(2) : v.toFixed(4)) : v;
const bitText = f => `<code>${esc(f.tensor)}</code><span>${esc(f.what)}</span><span>${val(f.old)} → ${val(f.new)}</span>`;
function drawFlips() { $('flips').innerHTML = flips.map((f, i) => `<li class="bit">${bitText(f)}<button data-un="${i}">Flip it back</button></li>`).join(''); $('export').hidden = !flips.length; edited(); }
function put(f) { if (flips.some(x => ['tensor', 'block', 'byte', 'bit'].every(k => x[k] === f[k]))) return say('That bit is already flipped.', true); flips.push(f); drawFlips(); say(''); }
$('flips').onclick = e => { if (e.target.dataset.un) { flips.splice(+e.target.dataset.un, 1); drawFlips(); } };
const need = () => { if (!info?.L) throw Error('Open a model that can run first.'); };
$('flipAny').onclick = guard(async () => { need(); put(await get('/api/flip', {where: 'any'})); }); $('flipScale').onclick = guard(async () => { need(); put(await get('/api/flip', {where: 'scale'})); });
$('fxAdd').onclick = guard(async () => { need(); put(await get('/api/flip', {flip: {tensor: $('fxT').value, block: num('fxBlock'), byte: num('fxByte'), bit: num('fxBit')}})); });
let found = [];
$('scan').onclick = go(async () => {
  if (!rows.length) { say('Run some text first. The scan measures damage on that text.', true); return; } page('play'); dispatchEvent(new CustomEvent('panel', {detail: 'look'})); tab('bits'); if (phone.matches) $('look').scrollIntoView(); const ids = rows.map(r => r.id);
  for await (const o of lines(await api('/api/scan', {ids, edits: edits(plen), count: 200, seed: Math.floor(Math.random() * 1e6), where: 'scale'}))) {
    if (o.type === 'progress') $('bits').innerHTML = `<p class="hint">Tried ${o.n} of 200 bits…</p>`;
    else { found = o.flips; $('bits').innerHTML = `<p class="hint">Tried ${o.tried} single bits. ${o.harmless} changed no top prediction. Worst first:</p>` + found.map((f, i) => `<div class="bit">${bitText(f)}<span>${f.broke ? 'Output is not a number' : `Damage ${f.kl.toFixed(3)}, ${Math.round(f.agree * 100)}% of top words unchanged`}</span><button data-use="${i}">Flip this bit</button></div>`).join(''); }
  }
  for await (const o of lines(await api('/api/run', {ids, edits: edits(plen), sampling: sampling(0), n: 0}))) if (o.type === 'prompt') rows = o.rows.map((r, i) => ({...r, p: rows[i].p ?? r.p}));
});
$('bits').onclick = e => { if (e.target.dataset.use) put(found[+e.target.dataset.use]); };
$('export').onclick = guard(async () => { const n = window.prompt('Name for the new file. The original is not changed.', info.file.replace('.gguf', '') + '-broken'); if (!n) return; say('Writing the new file…'); const d = await get('/api/export', {name: n, flips}); await list($('model').value); say('Saved ' + d.path); });

// ---------- runs ----------
function drawRuns() {
  $('noRuns').hidden = runs.length > 0; const p = runs[pinned];
  $('runBody').innerHTML = runs.map((r, i) => { let d = 0; while (d < Math.max(r.ids.length, p.ids.length) && r.ids[d] === p.ids[d]) d++; const same = d === r.ids.length && d === p.ids.length, v = i === pinned ? 'Pinned' : same ? 'Exactly the same' : d === Math.min(r.ids.length, p.ids.length) ? `Same words, but ${d === p.ids.length ? 'longer' : 'shorter'}` : d < p.start ? 'Different starting text' : `Same for ${d - p.start} tokens, then different`; return `<tr data-r="${i}"><td>${r.n}</td><td>${esc(r.sum)}</td><td>${r.seed}</td><td class="out">${esc(r.out.slice(0, 160)).replace(/\n/g, '↵')}${r.end === 'broken' ? '<b> output is not a number</b>' : ''}</td><td>${v}${i === pinned ? '' : ` <button data-pin="${i}">Pin</button>`}</td></tr>`; }).reverse().join('');
}
$('runBody').onclick = e => { if (e.target.dataset.pin) { pinned = +e.target.dataset.pin; drawRuns(); } };
working(false); edited(); guard(async () => { const d = await list(); if (d.unloaded) { $('facts').textContent = 'No model is loaded'; return; } let kept = null; try { kept = sessionStorage.getItem('bm-model'); sessionStorage.removeItem('bm-model'); } catch {} if (kept === '' && !d.loaded) { $('facts').textContent = 'No model is loaded'; return; }
  const m = d.loaded || d.models.find(x => x.path === kept)?.path || d.models.find(x => /Qwen3-0\.6B/i.test(x.file))?.path; if (m) { $('model').value = m; await open(); } })();
