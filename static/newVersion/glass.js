(() => {
  const surfaces = document.querySelectorAll('.detail-actions .button, .detail-actions a:not(.text-action)');
  if (!surfaces.length) return;
  const preference = matchMedia('(prefers-reduced-motion: reduce), (prefers-reduced-transparency: reduce), (forced-colors: active)');
  for (const surface of surfaces) surface.classList.add('glass-control');
  let active = null;
  let frame = 0;
  let pointerX = 0;
  let pointerY = 0;
  let pressed = null;

  function renderLight() {
    frame = 0;
    if (!active) return;
    const rect = active.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const x = Math.max(0, Math.min(1, (pointerX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (pointerY - rect.top) / rect.height));
    const angle = Math.atan2(y - .5, x - .5) * 180 / Math.PI + 90;
    active.style.setProperty('--light-x', (x * 100).toFixed(1) + '%');
    active.style.setProperty('--light-y', (y * 100).toFixed(1) + '%');
    active.style.setProperty('--rim-angle', angle.toFixed(1) + 'deg');
    active.style.setProperty('--pitch', ((.5 - y) * 11).toFixed(2) + 'deg');
    active.style.setProperty('--yaw', ((x - .5) * 10).toFixed(2) + 'deg');
  }

  function reset() {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    if (pressed) pressed.removeAttribute('data-pressed');
    pressed = null;
    if (active) {
      active.removeAttribute('data-lit');
      for (const name of ['--light-x', '--light-y', '--rim-angle', '--pitch', '--yaw']) {
        active.style.removeProperty(name);
      }
    }
    active = null;
  }

  function track(event) {
    if (preference.matches || !event.isPrimary) return;
    if (event.pointerType === 'touch' && event.type !== 'pointerdown' && !pressed) return;
    const surface = event.currentTarget;
    if (active !== surface) reset();
    active = surface;
    if (event.type === 'pointerdown') {
      pressed = surface;
      surface.setAttribute('data-pressed', '');
    }
    surface.setAttribute('data-lit', '');
    pointerX = event.clientX;
    pointerY = event.clientY;
    if (!frame) frame = requestAnimationFrame(renderLight);
  }

  for (const surface of surfaces) {
    surface.addEventListener('pointerenter', track, {passive: true});
    surface.addEventListener('pointermove', track, {passive: true});
    surface.addEventListener('pointerdown', event => { if (event.button === 0) track(event); }, {passive: true});
    surface.addEventListener('pointerleave', () => { if (active === surface) reset(); });
  }
  window.addEventListener('pointerup', event => {
    if (pressed) pressed.removeAttribute('data-pressed');
    pressed = null;
    if (event.pointerType === 'touch') reset();
  }, {passive: true});
  for (const name of ['blur', 'pointercancel', 'pagehide']) window.addEventListener(name, reset);
  preference.addEventListener('change', reset);
})();
