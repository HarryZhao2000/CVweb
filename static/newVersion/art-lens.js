// Refract only the pixels under the pointer and leave the original cover in place.
(() => {
  const images = document.querySelectorAll('.work-art > img');
  if (!images.length || !window.PointerEvent) return;

  const preferences = matchMedia('(prefers-reduced-motion: reduce), (prefers-reduced-transparency: reduce), (forced-colors: active)');
  const base = document.createElement('canvas');
  const baseContext = base.getContext('2d', { willReadFrequently: true });
  const lens = document.createElement('canvas');
  const context = lens.getContext('2d');
  if (!baseContext || !context) return;

  lens.className = 'art-lens';
  lens.setAttribute('aria-hidden', 'true');
  lens.style.cssText = 'position:absolute;display:block;pointer-events:none;max-width:none;border-radius:50%;';

  let active = null;
  let pointer = null;
  let frame = 0;
  let field = null;
  let output = null;
  let originalMask = '';
  let needsMask = false;
  let sampledSource = '';
  const unavailable = new WeakMap();
  const passive = { passive: true };

  // Map each point on the curved front surface to three nearby points on the
  // image. Wavelength separation is strongest at grazing angles on the lip.
  function makeField(size) {
    const radius = size / 2;
    const pixels = [];
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const nx = (x + 0.5 - radius) / radius;
        const ny = (y + 0.5 - radius) / radius;
        const r = Math.hypot(nx, ny);
        if (r >= 1) continue;
        const band = (center, width) => Math.exp(-(((r - center) / width) ** 2));
        const bend = 0.055 + 0.13 * r * r + 0.16 * band(0.86, 0.115);
        const sx = x - nx * radius * bend;
        const sy = y - ny * radius * bend;
        const dispersion = radius * 0.013 * r * r;
        const light = (-0.65 * nx - 0.76 * ny) / Math.max(r, 0.001);
        const glint = band(0.982, 0.014) * (0.12 + 0.66 * Math.max(0, light) ** 2)
          + band(0.925, 0.028) * (0.035 + 0.21 * Math.max(0, -light) ** 3);
        const shade = 1 - band(0.959, 0.024) * (0.08 + 0.35 * Math.max(0, -light));
        const channels = [-1, 0, 1].map((offset, channel) => {
          const px = Math.max(0, Math.min(size - 1.001, sx + offset * nx * dispersion));
          const py = Math.max(0, Math.min(size - 1.001, sy + offset * ny * dispersion));
          const ix = Math.floor(px);
          const iy = Math.floor(py);
          return { index: 4 * (iy * size + ix) + channel, fx: px - ix, fy: py - iy };
        });
        pixels.push({ index: 4 * (y * size + x), channels, glint, shade,
          coverage: Math.min(1, (1 - r) * radius) });
      }
    }
    return { size, pixels };
  }

  function hide() {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    if (active && needsMask) active.style.maskImage = originalMask;
    lens.remove();
    active = null;
    pointer = null;
    needsMask = false;
    sampledSource = '';
  }

  function prepare(image, bounds, scale) {
    const width = Math.max(1, Math.round(bounds.width * scale));
    const height = Math.max(1, Math.round(bounds.height * scale));
    const style = getComputedStyle(image);
    let drawWidth = width;
    let drawHeight = height;
    if (style.objectFit === 'contain' || style.objectFit === 'cover') {
      const fit = style.objectFit === 'contain' ? Math.min : Math.max;
      const factor = fit(width / image.naturalWidth, height / image.naturalHeight);
      drawWidth = image.naturalWidth * factor;
      drawHeight = image.naturalHeight * factor;
    }
    base.width = width;
    base.height = height;
    baseContext.drawImage(image, (width - drawWidth) / 2, (height - drawHeight) / 2, drawWidth, drawHeight);
    sampledSource = image.currentSrc;
    const host = image.parentElement;
    if (getComputedStyle(host).position === 'static') host.style.position = 'relative';
    needsMask = style.mixBlendMode !== 'normal';
    lens.style.mixBlendMode = style.mixBlendMode;
    image.after(lens);
  }

  function paint() {
    frame = 0;
    if (!active || !pointer || !active.naturalWidth || preferences.matches) return;
    const bounds = active.getBoundingClientRect();
    const x = pointer.x - bounds.left;
    const y = pointer.y - bounds.top;
    if (x < 0 || y < 0 || x > bounds.width || y > bounds.height) {
      hide();
      return;
    }
    const scale = Math.min(window.devicePixelRatio || 1, 1.5);
    if (active.currentSrc !== sampledSource || base.width !== Math.round(bounds.width * scale)
      || base.height !== Math.round(bounds.height * scale)) prepare(active, bounds, scale);
    const size = Math.round((pointer.touch ? 108 : 136) * scale);
    if (field?.size !== size) {
      lens.width = lens.height = size;
      field = makeField(size);
      output = context.createImageData(size, size);
    }
    const left = Math.round(x * scale - size / 2);
    const top = Math.round(y * scale - size / 2);
    let source;
    try {
      source = baseContext.getImageData(left, top, size, size).data;
    } catch (error) {
      // An externally hosted image can be displayed even if its pixels are inaccessible.
      if (error.name !== 'SecurityError') throw error;
      unavailable.set(active, active.currentSrc);
      hide();
      return;
    }
    const result = output.data;
    result.set(source);
    const stride = size * 4;
    const reflection = [216, 234, 255];
    for (const pixel of field.pixels) {
      for (let color = 0; color < 3; color++) {
        const { index, fx, fy } = pixel.channels[color];
        const a = source[index] * (1 - fx) + source[index + 4] * fx;
        const b = source[index + stride] * (1 - fx) + source[index + stride + 4] * fx;
        const transmitted = (a * (1 - fy) + b * fy) * pixel.shade;
        const refracted = transmitted + (reflection[color] - transmitted) * pixel.glint;
        const dest = pixel.index + color;
        result[dest] += (refracted - result[dest]) * pixel.coverage;
      }
    }
    context.putImageData(output, 0, 0);
    const host = active.parentElement;
    const hostBounds = host.getBoundingClientRect();
    const diameter = size / scale;
    lens.style.width = lens.style.height = diameter + 'px';
    lens.style.left = (bounds.left - hostBounds.left - host.clientLeft + left / scale) + 'px';
    lens.style.top = (bounds.top - hostBounds.top - host.clientTop + top / scale) + 'px';
    if (needsMask) {
      // Blend a refraction on a blended image with its backdrop once, without leaving its
      // undistorted highlights showing through the glass.
      const cx = left / scale + diameter / 2;
      const cy = top / scale + diameter / 2;
      active.style.maskImage = `radial-gradient(circle ${diameter / 2}px at ${cx}px ${cy}px, transparent calc(100% - 1px), black 100%)`;
    }
  }

  function track(event) {
    const image = event.currentTarget;
    const touch = event.pointerType === 'touch';
    if (!event.isPrimary || preferences.matches || (touch && !event.buttons)
      || unavailable.get(image) === image.currentSrc) return;
    if (active !== image) {
      hide();
      active = image;
      originalMask = image.style.maskImage;
    }
    pointer = { x: event.clientX, y: event.clientY, touch };
    if (!frame) frame = requestAnimationFrame(paint);
  }

  for (const image of images) {
    for (const type of ['pointerenter', 'pointerdown', 'pointermove']) image.addEventListener(type, track, passive);
    image.addEventListener('load', () => { if (active === image && !frame) frame = requestAnimationFrame(paint); });
    for (const type of ['pointerleave', 'pointercancel']) image.addEventListener(type, hide, passive);
    image.addEventListener('pointerup', event => { if (event.pointerType === 'touch') hide(); }, passive);
  }
  preferences.addEventListener('change', hide);
  window.addEventListener('scroll', hide, passive);
  window.addEventListener('resize', hide, passive);
  window.addEventListener('blur', hide);
  window.addEventListener('pagehide', hide);
})();
