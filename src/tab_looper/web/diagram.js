// Chord boxes and tab as SVG strings. createDiagram(theme, beats, perBeat).column(bar, active, eventIndex, hit, moves)
function createDiagram(theme, beats, perBeat) {
  const c = theme, slots = beats * perBeat;
  const W = 445, H = 816, TY = 490, TS = 40, X0 = 30;
  const SW = slots > 1 ? Math.min(74, 424 / slots) : 0;            // room for one step
  const small = Math.min(1, SW / 46);                              // shrink digits when steps are tight
  const esc = s => String(s ?? '').replace(/[&<>"']/g, q => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[q]));
  const text = (x, y, s, t, o = {}) => `<text x="${x}" y="${y}" font-size="${s}" font-family="${c.font}" font-weight="${o.w || 500}" fill="${o.c || c.ink}" text-anchor="${o.a || 'start'}">${esc(t)}</text>`;
  const rect = (x, y, w, h, f, r = 0) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${f}"/>`;
  const line = (a, b, d, e, s, w = 2) => `<line x1="${a}" y1="${b}" x2="${d}" y2="${e}" stroke="${s}" stroke-width="${w}" stroke-linecap="round"/>`;
  // Step number (fractions allowed) to x. The last step stretches so the playhead meets the next bar.
  const stepX = s => s <= slots - 1 ? X0 + s * SW : X0 + (slots - 1) * SW + (s - slots + 1) * (W - (slots - 1) * SW);

  // sh: {fr, fg}. over: {string: {f, fg, opt}} where a finger is away from the shape. hit: notes sounding now.
  function box(x, y, sh, k, lit, over = {}, hit = []) {
    const top = Math.max(...sh.fr), base = top > 4 ? Math.min(...sh.fr.filter(f => f > 0)) - 1 : 0;
    const used = [...sh.fr, ...Object.values(over).map(v => v.f)].map(f => f - base);
    const rows = Math.min(6, Math.max(4, ...used)), sp = 50 * k, fh = 280 * k / rows, dotR = Math.min(23, 86 / rows + 1.5) * k;
    const ink = lit ? c.ground : c.ink, ln = lit ? c.litLine : c.line, opt = lit ? c.litAccent : c.accent, now = lit ? c.litNow : c.now;
    const h = {}; hit.forEach(n => h[n.s] = n);
    let o = '';
    for (let f = 0; f <= rows; f++) o += line(x, y + f * fh, x + 5 * sp, y + f * fh, f || base ? ln : ink, f || base ? 2 : Math.max(4, 9 * k));
    if (base) o += text(x - 30 * k, y + fh * .5 + 9 * k, 26 * k, base + 1, { a: 'end', w: 600, c: ink });
    for (let i = 0; i < 6; i++) {
      const q = h[6 - i];
      o += line(x + i * sp, y, x + i * sp, y + rows * fh, q ? (q.opt ? opt : now) : ln, q ? 7 * Math.sqrt(k) : 2 + (5 - i) * .35);
    }
    const bar = sh.fg.map((g, i) => g === 1 && sh.fr[i] > 0 ? i : -1).filter(i => i >= 0);
    if (bar.length > 1) o += rect(x + bar[0] * sp - 12 * k, y + (sh.fr[bar[0]] - base - .5) * fh - 12 * k, (bar.at(-1) - bar[0]) * sp + 24 * k, 24 * k, ln, 12 * k);
    for (let i = 0; i < 6; i++) {
      const s = 6 - i, X = x + i * sp, v = over[s], b = sh.fr[i];
      const dot = (f, n, col) => {
        const Y = y + (Math.max(.5, Math.min(rows, f - base)) - .5) * fh;
        return `<circle cx="${X}" cy="${Y}" r="${dotR}" fill="${col}"/>` + text(X, Y + dotR * .48, dotR * 1.35, n || '', { a: 'middle', w: 700, c: lit ? c.lit : c.ground });
      };
      const open = col => `<circle cx="${X}" cy="${y - 24 * k}" r="${10 * k}" fill="none" stroke="${col}" stroke-width="${3.4 * k}"/>`;
      if (v && v.f !== b) {
        if (v.f === 0) o += open(v.opt ? opt : ink);
        else { if (b > 0 && b < v.f) o += dot(b, sh.fg[i], ln); o += dot(v.f, v.fg, v.opt ? opt : ink); }
      } else if (b < 0) o += line(X - 9 * k, y - 33 * k, X + 9 * k, y - 15 * k, ln, 3 * k) + line(X + 9 * k, y - 33 * k, X - 9 * k, y - 15 * k, ln, 3 * k);
      else if (b === 0) o += open(h[s] ? now : ink);
      else o += dot(b, sh.fg[i], h[s] && !h[s].opt ? now : ink);
    }
    return o;
  }

  function stepLabel(i) {
    const b = Math.floor(i / perBeat), r = i % perBeat;
    return r === 0 ? b + 1 : perBeat === 2 ? '&' : perBeat === 4 ? ['', 'e', '&', 'a'][r] : '·';
  }

  // When the fretting hand is free to travel before a new shape: [[from, to]] in steps. Open strings ring, or nothing is played.
  function moves(bar, next) {
    const same = (a, b) => a.fr.join() === b.fr.join(), many = bar.shapes.length, at = [], out = [];
    for (let i = 1; i < many; i++) if (!same(bar.shapes[i - 1], bar.shapes[i])) at.push(i * slots / many);
    if (next && !same(bar.shapes[many - 1], next.shapes[0])) at.push(slots);
    for (const to of at) {
      const before = bar.ev.filter(e => e.t < to);
      let from = to;
      for (const e of before.slice().reverse()) {
        if (!e.notes.length || to - e.t > 3 || e.notes.some(n => n.f > 0)) break;
        from = e.t;
      }
      const last = before.length ? before.at(-1).t : -1.5;
      if (from === to && to - last >= 2) from = Math.max(last + 1.5, to - 2.5);
      if (from < to) out.push([from, to]);
    }
    return out;
  }

  // bar: {shapes, n, ev}. Draws a 445 x 816 column: chord box above its bar of tab.
  function column(bar, lit, k = -1, hit = false, free = []) {
    const ink = lit ? c.ground : c.ink, e = k >= 0 ? bar.ev[k] : null, notes = e && hit ? e.notes : [], many = bar.shapes.length;
    // Digits shrink when the closest two events of the bar would touch.
    const gap = Math.min(...bar.ev.slice(1).map((v, i) => (v.t - bar.ev[i].t) * SW)), digits = bar.ev.some(v => v.notes.some(n => n.f > 9)) ? 2 : 1;
    const tight = Math.min(Math.max(.62, small), Math.max(.42, gap / (digits * 21 + 3)));
    const patch = lit ? c.tabLit : c.ground, D = 35 * tight;
    let o = rect(8, 0, W - 16, 440, lit ? c.lit : c.card, 18);
    if (many > 1) {
      const names = bar.shapes.map(s => s.name).join(' → '), room = (W - 45) / many, z = Math.min(.62, room / 320);
      o += text(W / 2, 62, Math.min(50, 760 / names.length), names, { w: 700, c: ink, a: 'middle' });
      bar.shapes.forEach((s, i) => { const on = e && e.si === i; o += box(22 + room * i + (room - 250 * z) / 2, 170, s, z, lit, on ? e.ov : {}, on ? notes : []); });
    } else {
      o += text(30, 66, 58, bar.shapes[0].name, { w: 700, c: ink }) + text(W - 32, 62, 30, 'bar ' + bar.n, { a: 'end', c: lit ? c.litDim : c.dim });
      o += box(98, 132, bar.shapes[0], 1, lit, e ? e.ov : {}, notes);
    }
    if (lit) o += rect(8, 446, W - 8, 362, c.tabLit, 10);
    for (let i = 0; i < 6; i++) o += line(8, TY + i * TS, W + 8, TY + i * TS, c.line);
    o += line(8, TY, 8, TY + 5 * TS, c.ink, 3);
    for (let i = 0; i < slots; i++) { const m = i % perBeat; o += text(stepX(i), 772, m ? 26 : 30, stepLabel(i), { a: 'middle', c: m ? c.dim : c.ink, w: m ? 400 : 700 }); }
    for (const [from, to] of free) {                               // MOVE: time to change shape
      const a = stepX(from), b = to >= slots ? W - 4 : stepX(to) - 6, mid = (a + b) / 2, wide = b - a > 104;
      o += line(a, 794, b, 794, c.accent, 3) + line(b - 9, 787, b, 794, c.accent, 3) + line(b - 9, 801, b, 794, c.accent, 3);
      if (wide) o += rect(mid - 36, 782, 72, 24, patch) + text(mid, 802, 22, 'MOVE', { a: 'middle', w: 700, c: c.accent });
    }
    bar.ev.forEach((v, j) => {
      const X = X0 + v.t * SW, on = lit && j === k && hit;
      if (v.kind === 'tap') {
        for (let i = 0; i < 6; i++) o += rect(X - 11, TY + i * TS - 14, 22, 28, patch) + text(X, TY + i * TS + 11, 30, '×', { a: 'middle', w: 700, c: on ? c.now : c.dim });
        o += text(X, 733, 26 * small, 'tap', { a: 'middle', c: on ? c.now : c.ink, w: 600 });
        return;
      }
      const tied = v.notes.some(n => 'hps'.includes(n.art || '-'));
      v.notes.forEach(n => {
        const Y = TY + (n.s - 1) * TS, w = (String(n.f).length > 1 ? 40 : 26) * tight;
        o += on ? rect(X - w / 2 - 2, Y - 19, w + 4, 38, n.opt ? c.accent : c.now, 7) : rect(X - w / 2, Y - 17, w, 34, patch);
        o += text(X, Y + D * .35, D, n.f, { a: 'middle', w: 700, c: on ? c.ground : n.opt ? c.accent : c.ink });
        if (n.art === 's') {                                       // a slanted line from the fret it slides from
          const was = bar.ev.slice(0, j).reverse().map(e => e.notes.find(q => q.s === n.s)).find(Boolean), up = !was || was.f <= n.f ? 1 : -1;
          o += line(X - Math.max(w / 2 + 14, SW * .6), Y + 9 * up, X - w / 2 - 2, Y - 9 * up, n.opt ? c.accent : c.ink, 3);
        }
        if (n.art === 'h' || n.art === 'p') o += text(X - SW / 4, Y - 12, 25, n.art, { a: 'middle', w: 600, c: n.opt ? c.accent : c.ink });
      });
      if (v.notes.some(n => n.art === 'm')) o += text(X, 470, 20 * small, 'mute', { a: 'middle', w: 600, c: c.dim });
      const col = on ? c.now : v.notes.every(n => n.opt) ? c.accent : c.ink;
      if (v.kind === 'down' || v.kind === 'up') {
        const dn = v.kind === 'down', y1 = dn ? 712 : 738, y2 = dn ? 738 : 712, w = v.acc ? 6 : 3.5, m = dn ? -9 : 9;
        o += line(X, y1, X, y2, col, w) + line(X, y2, X - 9, y2 + m, col, w) + line(X, y2, X + 9, y2 + m, col, w);
      } else if (!tied || v.notes.length > 1) {
        const l = [...new Set(v.notes.filter(n => !'hps'.includes(n.art || '-')).map(n => n.s > 3 ? 'p' : 'aami'[n.s] || 'a'))].join('');
        o += text(X, 736, 28 * small, l, { a: 'middle', w: 600, c: col });
      }
    });
    return o;
  }
  return { W, H, column, moves, stepX, slots };
}
