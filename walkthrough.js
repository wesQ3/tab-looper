// Drives the embedded practice page. It uses the looper's own buttons and the handle it exposes as window.looper.
const frame = document.getElementById('demo');
const steps = [...document.querySelectorAll('#steps button')];

function ready() {
  const w = frame.contentWindow, d = frame.contentDocument;
  if (!w || !w.looper || frame.dataset.ready) return;
  frame.dataset.ready = '1';

  // Grow the frame with its page, so there is only one scrollbar.
  d.documentElement.style.overflow = 'hidden';
  const fit = () => { frame.style.height = Math.ceil(d.body.getBoundingClientRect().height) + 2 + 'px'; };
  new ResizeObserver(fit).observe(d.body);
  fit();

  // Bar 5 is the same as bar 1. Starting at bar 4 draws it second, without the playing highlight.
  w.looper.to(3);
  const svg = d.querySelectorAll('#stage svg')[1];
  if (svg) document.getElementById('drawn').append(document.importNode(svg, true));
  w.looper.to(0);

  for (const b of steps) b.onclick = () => {
    const { bar, len, rate } = b.dataset;
    w.looper.stop();
    d.getElementById('len-' + len).click();
    d.getElementById('rate-' + rate).click();
    w.looper.to(+bar);
    w.looper.play();
    for (const o of steps) o.setAttribute('aria-pressed', o === b);
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    frame.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' });
  };
  // Once the visitor changes something in the looper, no step describes it any more.
  d.addEventListener('click', e => { if (e.isTrusted && e.target.id !== 'play') for (const o of steps) o.setAttribute('aria-pressed', false); });
}
frame.addEventListener('load', ready);
ready();
