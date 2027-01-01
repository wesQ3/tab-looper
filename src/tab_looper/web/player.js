// The practice looper. mountLooper(rootElement, data) builds the controls and keeps sound and diagrams together.
// The listener's own recording is opened from their device as a blob: URL. Nothing is uploaded.
function mountLooper(root, data) {
  const dia = createDiagram(data.theme, data.beats, data.perBeat), T = data.times, N = data.order.length, slots = dia.slots;
  const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  const row = (label, ...kids) => { const r = el('div', { className: 'row' }); if (label) r.append(el('span', { className: 'lab', textContent: label })); r.append(...kids); return r; };
  const btn = (id, label, fn) => el('button', { id, type: 'button', textContent: label, onclick: fn });

  // ---- state. Positions are seconds since bar 1.
  const len0 = T[N] - T[0];
  let source = data.guitar ? 'guitar' : 'song', rate = 1, len = Math.min(4, N), start = 0, nudge = 0;
  let loaded = false, playing = false, hold = 0, rest = 0, ask = 0;
  const CLIMB = [.5, .75, 1];                                       // speeds of a build-up, one pass each
  let climb = -1, clicks = 'slow', countIn = false, counting = 0, lastBeat = '', ctx = null, ticks = [];
  const guitar = el('audio', { preload: 'auto' }), song = el('audio', { preload: 'auto' });
  if (data.guitar) guitar.src = data.guitar;
  for (const a of [guitar, song]) { a.preservesPitch = true; a.webkitPreservesPitch = true; }
  const lead = () => source === 'guitar' ? guitar : song;
  const offset = () => T[0] + nudge / 1000;
  const barTime = b => T[Math.max(0, Math.min(N, b))] - T[0];
  const now = () => source === 'guitar' ? guitar.currentTime : loaded ? song.currentTime - offset() : rest;
  function locate(t) {                                              // seconds to {bar, step}; bars may differ in length
    t = Math.max(0, Math.min(len0 - 1e-4, t));
    let a = 0, b = N;
    while (b - a > 1) { const m = (a + b) >> 1; if (barTime(m) <= t) a = m; else b = m; }
    return { bar: a, step: (t - barTime(a)) / (barTime(a + 1) - barTime(a)) * slots };
  }

  // ---- layout
  const status = el('span', { id: 'fn', role: 'status', textContent: 'No song loaded' });
  const file = el('input', { type: 'file', id: 'song', accept: 'audio/*,.mp3,.m4a,.wav,.flac,.ogg' });
  const sec = el('span', { id: 'sec' }), pos = el('span', { id: 'pos' }), pass = el('div', { id: 'pass' }), stage = el('div', { id: 'stage' });
  stage.setAttribute('role', 'img'); stage.setAttribute('aria-label', 'Chord boxes and tab for the current bars');
  const play = btn('play', 'Play', () => playing ? stop() : go());
  const pick = el('select', { id: 'pick', onchange: () => to(+pick.value) }); pick.setAttribute('aria-label', 'Section');
  const nud = el('span', { id: 'nud', textContent: '0 ms' });
  const groups = {};
  function group(name, items, get, set) {
    groups[name] = { get, b: items.map(([v, l]) => { const b = btn(name + '-' + v, l, () => { set(v); ui(); }); b.dataset.v = v; return b; }) };
    return groups[name].b;
  }
  const title = data.title + ' practice looper';
  root.append(
    el('h1', { textContent: title }),
    el('p', { textContent: (data.artist ? 'By ' + data.artist + '. ' : '') + 'Load your copy of the song to loop it with the diagrams. It plays from your device and is not uploaded.' + (data.guitar ? ' The guitar works without it.' : '') }),
    row('', el('label', { className: 'file' }, file, 'Load the song'), status),
    el('div', { id: 'where' }, sec, pos), pass, stage,
    row('', play, btn('rew', 'Back to loop start', () => { seek(start); draw(); })),
    ...(data.guitar ? [row('Hear', ...group('source', [['guitar', 'Our guitar'], ['song', 'The song'], ['both', 'Both']], () => source, setSource))] : []),
    row('Speed', ...group('rate', [['0.5', '50%'], ['0.65', '65%'], ['0.8', '80%'], ['1', '100%'], ['up', 'Build up']], () => climb >= 0 ? 'up' : String(rate), setSpeed)),
    row('Loop', ...group('len', [['1', '1 bar'], ['2', '2 bars'], ['4', '4 bars'], ['8', '8 bars'], ['0', 'Play through']], () => String(len), setLength)),
    row('Clicks', ...group('clicks', [['off', 'Off'], ['slow', 'When slow'], ['on', 'Always']], () => clicks, v => { clicks = v; if (v === 'off') hush(); })),
    row('Count-in', ...group('count', [['off', 'Off'], ['on', '1 bar']], () => countIn ? 'on' : 'off', v => { countIn = v === 'on'; })),
    row('Start at', pick, btn('bb', '1 bar back', () => to(start - 1)), btn('bf', '1 bar on', () => to(start + 1))),
    row('Nudge', btn('nl', 'Earlier', () => shift(-20)), btn('nr', 'Later', () => shift(20)), nud),
    el('p', { textContent: 'Build up plays the loop at 50%, then 75%, then 100%. An orange arrow under the tab marks where your hand is free to change shape.' }),
    el('p', { textContent: 'Use Nudge if your copy has a different lead-in. ' + (T[0] < 0 ? 'The measured recording starts partway through bar 1.' : `It moves bar 1, which is set at ${Math.floor(T[0] / 60)}:${(T[0] % 60).toFixed(1).padStart(4, '0')}.`) }),
    ...(data.notes || []).map(t => el('p', { textContent: t })));

  // ---- segments: every section start, and halfway points of long ones
  const every = 8;
  for (let i = 0, from = 0; i < N; i++) {
    const name = data.order[i][1];
    if (!i || data.order[i - 1][1] !== name) from = i;
    if (i === from) pick.append(el('option', { value: i, textContent: name }));
    else if ((i - from) % every === 0) pick.append(el('option', { value: i, textContent: `${name}, bar ${i - from + 1}` }));
  }

  // ---- drawing: a column is redrawn only when what it shows changes
  let page = -1, wide = 0;
  function draw() {
    const { bar: b, step } = locate(now()), n = innerWidth < 700 ? 2 : 4, first = Math.max(0, b >= start ? start + Math.floor((b - start) / n) * n : b);
    const B = data.bars[data.order[b][0]], spb = (barTime(b + 1) - barTime(b)) / slots;
    let k = -1; B.ev.forEach((e, j) => { if (e.t <= step + .01) k = j; });
    const hit = k >= 0 && (step - B.ev[k].t) * spb < .28;
    if (first !== page || n !== wide) {
      page = first; wide = n; stage.style.setProperty('--n', n);
      stage.replaceChildren(...Array.from({ length: n }, () => el('div')));
    }
    [...stage.children].forEach((d, i) => {
      const j = first + i, on = j === b, tag = j + (on ? ':' + k + hit : '');
      if (d.dataset.tag === tag) return;
      d.dataset.tag = tag;
      const bar = j < N && data.bars[data.order[j][0]], next = j + 1 < N ? data.bars[data.order[j + 1][0]] : null;
      d.innerHTML = bar ? `<svg viewBox="0 0 ${dia.W} ${dia.H}" aria-hidden="true">${dia.column(bar, on, on ? k : -1, hit, dia.moves(bar, next))}${on ? `<line class="ph" y1="452" y2="780" stroke="${data.theme.ink}" stroke-width="3"/>` : ''}</svg>` : '';
    });
    stage.children[b - first]?.querySelector('.ph')?.setAttribute('transform', `translate(${dia.stepX(step)} 0)`);
    sec.textContent = data.order[b][1]; pos.textContent = `bar ${b + 1} of ${N}`;
    const beat = counting ? Math.floor((ctx.currentTime - counting) / beatTime(b)) + 1 : 0;
    const say = [climb >= 0 ? `Pass ${climb + 1} of ${CLIMB.length}, ${rate * 100}%` : '', counting ? `Count in: ${Math.max(1, Math.min(data.beats, beat))}` : ''].filter(Boolean).join('. ');
    if (pass.textContent !== say) pass.textContent = say;
  }

  // ---- clicks: for the count-in, and on the beats of the recording
  const beatTime = b => (barTime(b + 1) - barTime(b)) / data.beats / rate;
  function wake() { ctx ||= new AudioContext(); if (ctx.state === 'suspended') ctx.resume(); }
  function click(at, strong, loud) {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.frequency.value = strong ? 1500 : 1050;
    g.gain.setValueAtTime(loud, at); g.gain.exponentialRampToValueAtTime(.0005, at + .05);
    o.connect(g).connect(ctx.destination); o.start(at); o.stop(at + .06);
    ticks = ticks.filter(t => t.end > ctx.currentTime); ticks.push({ o, end: at + .06 });
  }
  function hush() { for (const t of ticks) try { t.o.stop(); } catch (e) { /* already over */ } ticks = []; }
  function beats(end) {                                             // books the next beat just before it is due
    if (!ctx || clicks === 'off' || clicks === 'slow' && rate >= 1) return;
    const t = now(), { bar, step } = locate(t);
    let b = bar, n = Math.ceil(step / data.perBeat - .03);
    if (n >= data.beats) { b++; n = 0; }
    const due = barTime(b) + n / data.beats * (barTime(b + 1) - barTime(b) || 0), wait = (due - t) / rate;
    const key = (barTime(b) >= end - .001 ? start : b) + ':' + n;   // the end of the loop is also its start
    if (key === lastBeat || wait > .12) return;
    lastBeat = key; click(ctx.currentTime + Math.max(0, wait), n === 0, n === 0 ? .28 : .14);
  }

  // ---- transport
  function setRate(r) { rate = r; guitar.playbackRate = song.playbackRate = r; }
  function setSpeed(v) { climb = v === 'up' ? 0 : -1; setRate(v === 'up' ? CLIMB[0] : +v); if (climb === 0) { seek(start); if (playing) go(); } }
  function place(t) {
    rest = t;
    if (data.guitar) try { guitar.currentTime = t; } catch (e) { /* not ready yet */ }
    if (loaded) try { song.currentTime = Math.max(0, t + offset()); } catch (e) { /* not ready yet */ }
  }
  const seek = b => place(barTime(b));
  function to(b) { if (climb > 0) { climb = 0; setRate(CLIMB[0]); } lastBeat = ''; start = Math.max(0, Math.min(N - 1, b)); page = -1; seek(start); draw(); }
  async function go(count = countIn) {
    const mine = ++ask, on = source === 'guitar' ? [guitar] : source === 'song' ? [song] : [guitar, song];
    for (const a of [guitar, song]) { a.playbackRate = rate; if (!on.includes(a)) a.pause(); }
    guitar.volume = source === 'both' ? .9 : 1; song.volume = source === 'both' ? .45 : 1;
    playing = true; counting = 0; lastBeat = ''; hush(); wake(); ui();
    if (count) {
      for (const a of on) { const p = a.play(); a.pause(); p?.catch(() => {}); }   // phones only allow a later start if it is asked for now
      const b = locate(now()).bar, gap = beatTime(b), t0 = ctx.currentTime + .08;
      for (let i = 0; i < data.beats; i++) click(t0 + i * gap, i === 0, i === 0 ? .4 : .25);
      counting = t0;
      while (mine === ask && ctx.currentTime < t0 + data.beats * gap - .02) await new Promise(r => setTimeout(r, 15));
      if (mine !== ask) return;
      counting = 0;
    }
    try { await Promise.all(on.map(a => a.play())); }
    catch (e) { if (mine === ask) { stop(); if (e.name !== 'AbortError') status.textContent = 'Playback did not start. Press Play again.'; } }
  }
  function stop() { ask++; playing = false; counting = 0; hush(); guitar.pause(); song.pause(); ui(); }
  function setSource(v) { const t = Math.max(0, now()), p = playing; source = v; place(t); if (p) go(false); }
  function setLength(v) { len = +v; const b = locate(now()).bar; if (len && (b < start || b >= start + len)) seek(start); }
  function shift(ms) { const t = Math.max(0, now()); nudge += ms; nud.textContent = (nudge > 0 ? '+' : '') + nudge + ' ms'; if (loaded) place(t); }

  let frame = 0;
  function tick(clock) {
    if (!root.isConnected) return stop();
    if (playing && !counting) {
      const end = barTime(len ? Math.min(N, start + len) : N);
      if (now() >= end - .012 || lead().ended) {
        const faster = climb >= 0 && climb < CLIMB.length - 1;
        if (faster) setRate(CLIMB[++climb]);
        seek(start); if (lead().paused || faster && countIn) { guitar.pause(); song.pause(); go(); }
        hold = clock + 400;
      }
      else if (source === 'both' && clock > hold) {                  // two players drift, so pull the guitar back into line
        const want = song.currentTime - offset();
        if (want >= 0 && Math.abs(guitar.currentTime - want) > .035) { guitar.currentTime = want + .01; hold = clock + 900; }
      }
      beats(end);
    }
    draw(); frame = requestAnimationFrame(tick);
  }

  function ui() {
    play.textContent = playing ? 'Pause' : 'Play';
    play.disabled = source !== 'guitar' && !loaded;
    for (const g of Object.values(groups)) for (const b of g.b) b.setAttribute('aria-pressed', b.dataset.v === g.get());
    if (groups.source) for (const b of groups.source.b) b.disabled = b.dataset.v !== 'guitar' && !loaded;
  }

  let url = '';
  file.onchange = () => {
    const f = file.files[0]; if (!f) return;
    const t = Math.max(0, now());
    stop(); loaded = false; if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(f); status.textContent = 'Opening the song';
    song.onloadedmetadata = () => {
      loaded = true; source = 'song'; place(t);
      const off = data.duration && Math.abs(song.duration - data.duration) > 2;
      status.textContent = `Ready: ${f.name}` + (off ? '. Its length differs from the version these bars were measured on, so check the timing.' : ''); ui();
    };
    song.onerror = () => { loaded = false; if (data.guitar) source = 'guitar'; status.textContent = 'This browser could not open that file. Try an MP3.'; ui(); };
    song.src = url;
  };

  ui(); frame = requestAnimationFrame(tick);
  return {                                                          // handles for tests and for other pages
    play: () => go(), stop, to, state: () => ({ source, rate, climb, counting: !!counting, clicked: lastBeat, len, start, nudge, loaded, playing, time: now(), ...locate(now()), guitar: guitar.currentTime, song: song.currentTime - offset() }),
    destroy() { cancelAnimationFrame(frame); stop(); ctx?.close(); if (url) URL.revokeObjectURL(url); root.replaceChildren(); }
  };
}
