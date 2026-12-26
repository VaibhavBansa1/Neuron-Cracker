import {$, esc, vis, pct, say, api, get, guard, lines, go, state} from '/static/app.js';
// The Memory page. The studio keeps a second KV cache just for this page, and it really is reused: the counts shown are what was computed.
let d = null, sel = 0, layer = 0, head = 0, mode = 'att', gone = new Set(), grid = null;
const big = n => n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : n >= 1e6 ? (n / 1e6).toFixed(1) + ' MB' : (n / 1e3).toFixed(1) + ' KB', count = n => n.toLocaleString('en'), plural = (n, w) => `${count(n)} ${w}${n === 1 ? '' : 's'}`;
const ready = () => { if (!d) throw Error('Press "Look inside" first.'); };

// ---------- loading a text ----------
async function load(body) { d = await get('/api/memory', body); sel = Math.min(sel, d.ids.length - 1); layer = Math.min(layer, d.att.length - 1); head = Math.min(head, d.kv - 1); for (const g of gone) if (g >= d.ids.length - 1) gone.delete(g); draw(); }
const fresh = body => { sel = 1e9; gone = new Set(); $('mmBroke').innerHTML = ''; return load(body); };
$('mmGo').onclick = go(() => fresh({text: $('mmText').value}));
$('mmText').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('mmGo').click(); } });
$('mmPlay').onclick = () => { const r = state.rows.slice(0, state.cut); if (!r.length) return say('There is no text on the Play page yet.', true); go(async () => { await fresh({ids: r.slice(0, 300).map(x => x.id)}); if (r.length > 300) say('Only the first 300 tokens are used here.'); })(); };
addEventListener('page', e => { if (e.detail === 'memory' && state.info?.L && !state.busy && !d) $('mmGo').click(); });
addEventListener('model', () => { d = null; gone = new Set(); $('mmAll').hidden = true; $('mmBroke').innerHTML = $('mmLanes').innerHTML = ''; if (document.body.dataset.page === 'memory') setTimeout(() => $('mmGo').click(), 0); });

function draw() {
  $('mmAll').hidden = false; const T = d.ids.length, L = d.att.length;
  // the window
  const bar = (used, all, label) => `<p class="mlab"><span>${label}</span><span>${count(used)} of ${count(all)}</span></p><div class="fill"><i style="width:${Math.max(.4, 100 * used / all)}%"></i></div>`;
  $('mmWindow').innerHTML = bar(T, d.max, 'Your text in the studio\'s window') + (d.context > d.max ? bar(d.max, d.context, 'The studio\'s window in the window this model was made for') : '') + (d.window ? `<p class="hint">In this model, ${d.local.filter(Boolean).length} of ${L} layers only look back ${count(d.window)} tokens. The others can see everything in the window.</p>` : '');
  // the cache
  const next = d.next[0];
  $('mmSay').innerHTML = `<b>${count(d.reused)}</b> ${d.reused === 1 ? 'word was' : 'words were'} already in the memory. <b>${count(d.computed)}</b> had to be worked out, in ${d.ms} ms. It now expects <span class="tk">${vis(next[1])}</span> (${pct(next[2])}).`;
  $('mmSay').className = $('mmSay2').className = 'mmsay'; $('mmSay2').innerHTML = $('mmSay').innerHTML; $('mmBack').textContent = sel < T - 1 ? `Go back to "${d.pieces[sel].trim() || 'this token'}"` : 'Go back to the chosen word';
  chips('mmChips', i => i === sel ? 'on' : i >= d.reused ? 'made' : ''); map(); detail(); hide(); cost();
  $('mmNext').disabled = $('mmTen').disabled = d.eos;
}
const chips = (id, cls) => { $(id).innerHTML = d.pieces.map((p, i) => `<button data-i="${i}" class="${cls(i)}">${vis(p)}</button>`).join(''); };

// ---------- the map: one row per layer, one column per word ----------
function map() {
  const c = $('mmMap'), T = d.ids.length, L = d.att.length, w = Math.max(5, Math.floor(Math.min(46, ($('mmMapBox').clientWidth - 2) / T))), h = L > 40 ? 8 : 10, dpr = devicePixelRatio || 1, css = getComputedStyle(document.body), col = n => css.getPropertyValue(n).trim();
  grid = {w, h}; c.width = w * T * dpr; c.height = h * L * dpr; c.style.width = w * T + 'px'; c.style.height = h * L + 'px';
  const g = c.getContext('2d'); g.scale(dpr, dpr); g.fillStyle = col('--field'); g.fillRect(0, 0, w * T, h * L);
  const src = mode === 'att' ? d.att : d.size;
  for (let l = 0; l < L; l++) {
    // the first word is far larger than the others, so sizes are compared without it
    const row = src[l], m = Math.max(1e-9, ...(mode === 'size' && T > 1 ? row.slice(1) : row));
    for (let t = 0; t < T; t++) { g.globalAlpha = Math.min(1, mode === 'att' ? Math.sqrt(row[t]) : row[t] / m); g.fillStyle = col(mode === 'att' ? '--cellp' : '--celln'); g.fillRect(t * w, l * h, w - 1, h - 1); }
  }
  g.globalAlpha = 1; g.strokeStyle = col('--hot'); g.lineWidth = 2; if (d.reused && d.reused < T) { g.beginPath(); g.moveTo(d.reused * w, 0); g.lineTo(d.reused * w, h * L); g.stroke(); }
  g.strokeStyle = col('--ink'); g.lineWidth = 1.5; g.strokeRect(sel * w + .5, layer * h + .5, w - 2, h - 2);
  $('mmKey').textContent = (mode === 'att' ? 'Brighter means the last word reads that note more.' : 'Brighter means a larger value was stored, compared within its layer.') + ` Top row: layer 0. Left: the first word.` + (d.reused && d.reused < T ? ' Right of the orange line is what was just worked out.' : '');
}
$('mmMap').onclick = e => { if (!d) return; const r = $('mmMap').getBoundingClientRect(); sel = Math.min(d.ids.length - 1, Math.floor((e.clientX - r.left) / grid.w)); layer = Math.min(d.att.length - 1, Math.floor((e.clientY - r.top) / grid.h)); draw(); };
$('mmMode').onclick = e => { const m = e.target.dataset.m; if (!m || !d) return; mode = m; document.querySelectorAll('#mmMode button').forEach(b => b.setAttribute('aria-pressed', b.dataset.m === m)); map(); };
addEventListener('resize', () => { if (d && document.body.dataset.page === 'memory') map(); }); $('theme').addEventListener('click', () => { if (d) map(); });
$('mmChips').onclick = e => { const i = e.target.closest('[data-i]')?.dataset.i; if (i != null) { sel = +i; draw(); } };

// ---------- one note ----------
let turn = 0;
const detail = guard(async () => {
  const L = d.att.length, my = ++turn; $('mmLayer').max = L - 1; $('mmLayer').value = layer; $('mmLayerOut').textContent = layer; $('mmHead').max = d.kv - 1; $('mmHead').value = head; $('mmHeadOut').textContent = head; $('mmHeadRow').hidden = d.kv < 2; $('mmBack').disabled = sel >= d.ids.length - 1;
  const c = await get('/api/memory/cell', {layer, pos: sel, head}); if (my !== turn) return;
  const cells = a => { const v = a.slice(0, 24), m = Math.max(1e-9, ...v.map(Math.abs)); return `<span class="cells">${v.map(x => `<i style="--a:${(Math.abs(x) / m).toFixed(2)}" class="${x < 0 ? 'cn' : 'cp'}">${x.toFixed(2)}</i>`).join('')}</span>`; };
  $('mmCell').innerHTML = `<h3>What layer ${layer} wrote down for "${vis(d.pieces[sel])}"</h3><p class="hint">Key: the label other words search for</p>${cells(c.key)}<p class="hint">Value: what they take away when the label fits</p>${cells(c.value)}<p class="hint">First 24 of ${c.key.length} numbers${d.kv > 1 ? ` in set ${head}. Each layer keeps ${d.kv} sets` : ''}.${c.src !== layer ? ` Layer ${layer} keeps no notes of its own. It reads those of layer ${c.src}.` : ''} In this layer, the last word gives this one ${pct(d.att[layer][sel])} of its attention.</p>`;
});
for (const [i, f] of [['mmLayer', v => layer = v], ['mmHead', v => head = v]]) $(i).addEventListener('input', () => { if (!d) return; f(+$(i).value); map(); detail(); });

// ---------- writing on and going back ----------
const more = n => go(async () => { ready(); for (let k = 0; k < n && !d.eos && d.ids.length < d.limit; k++) { sel = d.ids.length; await load({ids: [...d.ids, d.next[0][0]]}); } if (d.ids.length >= d.limit) say(`This page stops at ${d.limit} tokens.`); });
$('mmNext').onclick = more(1); $('mmTen').onclick = more(10);
$('mmBack').onclick = go(async () => { ready(); await load({ids: d.ids.slice(0, sel + 1)}); });
$('mmAdd').onclick = go(async () => { ready(); const t = $('mmNew').value; if (!t.trim()) return say('Type the words to add first.', true); sel = 1e9; await load({ids: d.ids, add: /^\s/.test(t) ? t : ' ' + t}); $('mmNew').value = ''; });
$('mmNew').addEventListener('keydown', e => { if (e.key === 'Enter') $('mmAdd').click(); });

// ---------- breaking it ----------
function hide() {
  const T = d.ids.length; chips('mmHide', i => gone.has(i) ? 'lost' : ''); $('mmHide').lastElementChild.disabled = true; $('mmKeep').max = T; $('mmKeep').value = T - lead(); $('mmKeepOut').textContent = lead() ? `the last ${T - lead()}` : 'all';
  $('mmGone').textContent = gone.size ? `${plural(gone.size, 'word')} hidden.` : 'Nothing hidden.';
}
const lead = () => { let n = 0; while (gone.has(n)) n++; return n; };
$('mmHide').onclick = e => { const i = e.target.closest('[data-i]')?.dataset.i; if (i == null) return; gone.has(+i) ? gone.delete(+i) : gone.add(+i); hide(); };
$('mmKeep').oninput = () => { if (!d) return; const n = d.ids.length - Math.max(1, +$('mmKeep').value); gone = new Set(Array.from({length: n}, (_, i) => i)); hide(); };
$('mmFirst').onclick = () => { gone = new Set([0]); hide(); }; $('mmNone').onclick = () => { gone = new Set(); hide(); };
$('mmTry').onclick = go(async () => {
  ready(); const bits = +$('mmBits').value || 0; if (!gone.size && !bits) return say('Hide a word or choose fewer bits first.', true); $('mmBroke').innerHTML = '<p class="hint">Writing…</p>';
  let r; try { r = await get('/api/memory/break', {ids: d.ids, gone: [...gone], bits}); } catch (e) { $('mmBroke').innerHTML = ''; throw e; }
  const one = (name, note, x) => `<div><h3>${name}</h3><p class="hint">${note}</p><p class="m out">${vis(x.out)}</p>${x.next.slice(0, 3).map(([, t, p]) => `<div class="bar" style="--w:${p}"><span></span><span>${vis(t)}</span><span>${pct(p)}</span></div>`).join('')}</div>`;
  $('mmBroke').innerHTML = `<div class="three3">${one('Good memory', 'Nothing hidden, all bits.', r.normal)}${one('Damaged memory', [r.gone && `${plural(r.gone, 'word')} hidden`, bits && `${plural(bits, 'bit')} per number`].filter(Boolean).join(', ') + '.', r.broken)}${r.never ? one('Never there', 'The hidden words are taken out of the text itself.', r.never) : ''}</div><p class="hint">It always takes its top word here, so any difference comes from the memory and not from luck. The bars are its first choices.</p>` + (r.never ? '<p>When "Damaged" and "Never there" differ, part of the reason is that later words had already read the hidden word and kept some of it in their own notes.</p>' : '');
});

// ---------- the race ----------
$('mmRace').onclick = go(async () => {
  ready(); const lane = {with: [], without: []}; let n = 16, len = 0, same = null; const box = $('mmLanes');
  const show = () => {
    const top = Math.max(1, ...lane.with.map(x => x.ms), ...lane.without.map(x => x.ms));
    const one = (k, name) => { const a = lane[k], ms = a.reduce((s, x) => s + x.ms, 0), last = a.at(-1); return `<p class="mlab"><span>${name}</span><span>${a.length ? `${(ms / 1000).toFixed(2)} s, ${count(last.done)} words worked out` : 'waiting'}</span></p><div class="lane ${k}">${Array.from({length: n}, (_, i) => `<i style="--h:${a[i] ? Math.max(3, 100 * a[i].ms / top) : 0}%" title="${a[i] ? `Word ${i + 1}: ${a[i].ms.toFixed(1)} ms` : ''}"></i>`).join('')}</div>`; };
    box.innerHTML = one('with', 'With the KV cache') + one('without', 'Without it') + `<p class="hint">Each bar is the time for one new word, after a text of ${count(len)} tokens. The first bar in both is reading the text.</p>`;
    if (same !== null) { const t = k => lane[k].slice(1).reduce((s, x) => s + x.ms, 0) / (n - 1), a = t('with'), b = t('without'); box.innerHTML += `<p>${b > a * 1.15 ? `After the first word, the cache made each word <b>${(b / a).toFixed(1)} times faster</b> (${a.toFixed(0)} ms against ${b.toFixed(0)} ms).` : `Hardly any difference in time here (${a.toFixed(0)} ms against ${b.toFixed(0)} ms). The graphics card reads a short text all at once. Choose a longer text.`} ${same ? 'Both wrote exactly the same words, so the cache changes the speed and not the answer.' : 'The words differ a little, because the two ways round their numbers differently.'}</p>`; }
  };
  box.innerHTML = '<p class="hint">Getting ready…</p>';
  try { for await (const o of lines(await api('/api/memory/race', {ids: d.ids, length: +$('mmLen').value}))) { if (o.type === 'start') { n = o.n; len = o.length; } else if (o.type === 'step') lane[o.lane].push(o); else same = o.same; show(); } } catch (e) { box.innerHTML = ''; throw e; }
});

// ---------- the bill ----------
function cost() {
  const T = d.ids.length, own = d.src.map((s, i) => s === i), per = d.src.reduce((s, x, i) => s + (own[i] ? 2 * d.kv * d.dims[i] : 0), 0);
  // a layer that only looks back a little way needs to keep only that much
  const nums = t => d.src.reduce((s, x, i) => s + (own[i] ? 2 * d.kv * d.dims[i] * (d.local[i] ? Math.min(t, d.window) : t) : 0), 0);
  const rows = [['Your text', T], ['The studio\'s window', d.max], ['The full window of this model', d.context]].filter((r, i, a) => i < 2 || r[1] > a[1][1]), bits = [[16, '16 bits'], [8, '8 bits'], [4, '4 bits']];
  $('mmCost').innerHTML = `<p>For every token, ${plural(own.filter(Boolean).length, 'layer')} store${own.filter(Boolean).length === 1 ? 's' : ''} a key and a value: <b>${count(per)} numbers per token</b>.${own.includes(false) ? ` The other ${own.filter(x => !x).length} layers borrow notes, which saves memory.` : ''}</p><table class="facts"><thead><tr><th>Length</th>${bits.map(b => `<th>${b[1]}</th>`).join('')}</tr></thead><tbody>${rows.map(([n, t]) => `<tr><th>${n}<br>${count(t)} tokens</th>${bits.map(([b]) => `<td>${big(nums(t) * b / 8)}</td>`).join('')}</tr>`).join('')}</tbody></table><p class="hint">The model file itself is ${big(state.info.bytes)}. 16 bits is the usual choice in other programs. ${d.window ? `Layers that look back ${count(d.window)} tokens are counted as keeping only those. ` : ''}This studio is less careful: it uses 32 bits and keeps every token, so it needs at least twice the first column.</p>`;
}
