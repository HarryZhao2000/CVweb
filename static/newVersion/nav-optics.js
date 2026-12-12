(() => {
  const header = document.querySelector('.masthead');
  if (!header) return;
  const rail = header.querySelector('.masthead-inner');
  const quietGlass = matchMedia('(prefers-reduced-transparency: reduce), (forced-colors: active), (prefers-contrast: more)');

  function updateScroll() { header.toggleAttribute('data-scrolled', scrollY > 12); }
  updateScroll();
  addEventListener('scroll', updateScroll, {passive: true});

  // CSS.supports only checks syntax. WebKit and Gecko accept the declaration
  // even on versions that do not paint SVG displacement in a backdrop filter.
  const chromium = navigator.userAgentData?.brands.some(({brand}) => brand === 'Chromium') ||
    (Boolean(window.chrome) && /(?:Chrome|Chromium)\//.test(navigator.userAgent));
  const backdropURL = chromium && CSS.supports('backdrop-filter', 'url(#optical-test)');
  const ordinaryURL = CSS.supports('filter', 'url(#optical-test)');
  if ((!backdropURL && !ordinaryURL) || !window.ResizeObserver) return;

  const ns = 'http://www.w3.org/2000/svg';
  function svgNode(tag, attributes) {
    const element = document.createElementNS(ns, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, String(value));
    return element;
  }
  const svg = svgNode('svg', {width: 0, height: 0, 'aria-hidden': true, focusable: false});
  svg.style.cssText = 'position:absolute;pointer-events:none;overflow:hidden;';
  const defs = svgNode('defs', {});
  svg.append(defs);
  document.body.append(svg);

  // The rounded rectangle's signed distance and surface normal determine each
  // ray's sampled pixel. A flat center is neutral; refraction builds along the
  // curved rim using Snell's law at an air/glass interface (n = 1.48).
  function displacement(width, height, radius, normalizedUnits) {
    const resolution = Math.min(1, 1280 / width, 180 / height);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(width * resolution));
    canvas.height = Math.max(1, Math.round(height * resolution));
    const context = canvas.getContext('2d');
    if (!context) return null;
    const pixels = context.createImageData(canvas.width, canvas.height);
    const bevel = Math.min(16, height * .24, radius);
    const scale = bevel * 2.7;
    const shortSide = Math.min(width, height);
    const normalX = normalizedUnits ? shortSide / width : 1;
    const normalY = normalizedUnits ? shortSide / height : 1;
    for (let y = 0; y < canvas.height; y++) {
      const py = (y + .5) * height / canvas.height - height / 2;
      const qy = Math.abs(py) - (height / 2 - radius);
      for (let x = 0; x < canvas.width; x++) {
        const px = (x + .5) * width / canvas.width - width / 2;
        const qx = Math.abs(px) - (width / 2 - radius);
        const ex = Math.max(qx, 0), ey = Math.max(qy, 0);
        const corner = Math.sqrt(ex * ex + ey * ey);
        const d = corner + Math.min(Math.max(qx, qy), 0) - radius;
        const i = (y * canvas.width + x) * 4;
        let red = 128, green = 128;
        if (d > -bevel && d <= 0) {
          const slope = Math.min(.995, 1 + d / bevel);
          const bend = Math.sin(Math.asin(slope) - Math.asin(slope / 1.48));
          const nx = corner ? ex / corner : Number(qx > qy);
          const ny = corner ? ey / corner : Number(qy >= qx);
          red -= 127 * bend * nx * Math.sign(px) * normalX;
          green -= 127 * bend * ny * Math.sign(py) * normalY;
        }
        pixels.data[i] = red;
        pixels.data[i + 1] = green;
        pixels.data[i + 2] = 128;
        pixels.data[i + 3] = 255;
      }
    }
    context.putImageData(pixels, 0, 0);
    return {image: canvas.toDataURL('image/png'), scale};
  }

  const records = new Map();
  const images = !backdropURL && ordinaryURL && window.IntersectionObserver
    ? [...document.querySelectorAll('main img')] : [];

  function register(element, id, sampleClass) {
    if (!element || records.has(element) || (!backdropURL && !sampleClass)) return;
    const filter = svgNode('filter', {id, x: 0, y: 0, width: 1, height: 1,
      filterUnits: 'objectBoundingBox', primitiveUnits: backdropURL ? 'userSpaceOnUse' : 'objectBoundingBox', 'color-interpolation-filters': 'sRGB'});
    const image = svgNode('feImage', {x: 0, y: 0, preserveAspectRatio: 'none', result: 'normals'});
    const bend = svgNode('feDisplacementMap', {in: 'SourceGraphic', in2: 'normals', xChannelSelector: 'R', yChannelSelector: 'G'});
    filter.append(image, bend);
    defs.append(filter);
    records.set(element, {id, image, bend, sampleClass, last: ''});
    observer.observe(element);
    updateSurface(element, records.get(element));
    if (sampleClass && images.length) installImageSampling(element, sampleClass);
  }

  function updateSurface(element, record) {
    if (quietGlass.matches) {
      element.style.removeProperty('--surface-refraction');
      element.style.removeProperty('--surface-sample-filter');
      return;
    }
    const width = element.offsetWidth, height = element.offsetHeight;
    if (width < 2 || height < 2) return;
    const radiusCSS = getComputedStyle(element).borderTopLeftRadius;
    const side = Math.min(width, height);
    const radius = Math.min(side / 2, radiusCSS.endsWith('%') ? side * parseFloat(radiusCSS) / 100 : parseFloat(radiusCSS) || 1);
    const size = [width, height, radius].join('/');
    if (size !== record.last) {
      // WebKit's ordinary filter uses fractions of each axis. Normalize to
      // the short side, including when the lens is taller than it is wide.
      const normalized = !backdropURL;
      const map = displacement(width, height, radius, normalized);
      if (!map) return;
      record.image.setAttribute('width', String(normalized ? 1 : width));
      record.image.setAttribute('height', String(normalized ? 1 : height));
      record.image.setAttribute('href', map.image);
      record.image.setAttributeNS('http://www.w3.org/1999/xlink', 'xlink:href', map.image);
      record.bend.setAttribute('scale', String(normalized ? map.scale / side : map.scale));
      record.last = size;
    }
    const url = 'url("#' + record.id + '")';
    if (backdropURL) element.style.setProperty('--surface-refraction', url);
    if (ordinaryURL && record.sampleClass) element.style.setProperty('--surface-sample-filter', url);
  }
  // A display:none panel first acquires a size when opened. ResizeObserver
  // delivers that geometry before paint, without polling hidden controls.
  let headerResize;
  const observer = new ResizeObserver(entries => {
    for (const {target} of entries) {
      if (target === rail) {
        clearTimeout(headerResize);
        headerResize = setTimeout(() => updateSurface(rail, records.get(rail)), 90);
      } else {
        updateSurface(target, records.get(target));
      }
    }
  });
  quietGlass.addEventListener('change', () => records.forEach((record, element) => updateSurface(element, record)));
  register(rail, 'surface-lens-0', 'nav-image-sample');
  register(document.querySelector('.detail-actions .button'), 'surface-lens-1');
  function addAppearance() {
    register(document.querySelector('.appearance-toggle'), 'surface-lens-appearance-toggle', 'appearance-sample');
    register(document.querySelector('.appearance-panel'), 'surface-lens-appearance-panel', 'appearance-sample');
  }
  addAppearance();
  if (document.readyState !== 'complete') {
    // theme.js mounts its controls in a DOMContentLoaded listener. Wait for
    // that event's dispatch to finish, independent of listener order.
    document.addEventListener('DOMContentLoaded', () => setTimeout(addAppearance, 0), {once:true});
  }

  // WebKit's ordinary SVG filter can operate on a real image. Reconstruct
  // just the image pixels directly under the sticky rim. The interior and
  // any non-image backdrop continue to use the platform's native material.
  function installImageSampling(element, sampleClass) {
    const sample = document.createElement('canvas');
    sample.className = sampleClass;
    sample.style.pointerEvents = 'none';
    sample.hidden = true;
    sample.setAttribute('aria-hidden', 'true');
    const ctx = sample.getContext('2d');
    if (!ctx) return;
    const legend = element.querySelector(':scope > legend');
    if (legend) legend.after(sample);
    else element.prepend(sample);
    const nearby = new Set();
    let region, frame = 0, regionBounds = '';
    let sampleFilter = null;

    function drawImage(image, lens) {
      const rect = image.getBoundingClientRect();
      if (rect.bottom <= lens.top || rect.top >= lens.bottom || rect.right <= lens.left || rect.left >= lens.right || !image.naturalWidth) return false;
      const style = getComputedStyle(image);
      if (style.visibility !== 'visible' || Number(style.opacity) === 0) return false;
      let width = rect.width, height = rect.height;
      if (style.objectFit === 'cover' || style.objectFit === 'contain') {
        const fit = style.objectFit === 'cover' ? Math.max : Math.min;
        const scale = fit(width / image.naturalWidth, height / image.naturalHeight);
        width = image.naturalWidth * scale; height = image.naturalHeight * scale;
      }
      const [px, py] = style.objectPosition.split(' ');
      const offset = (room, value) => value?.endsWith('px') ? parseFloat(value) : room * (parseFloat(value || '50%') / 100);
      const left = rect.left + offset(rect.width - width, px), top = rect.top + offset(rect.height - height, py);
      // All images on the site use centered fill or contain. Crop letterbox
      // space as well as the fitting box and draw only the intersecting tile.
      const x = Math.max(left, rect.left, lens.left), y = Math.max(top, rect.top, lens.top);
      const w = Math.min(left + width, rect.right, lens.right) - x;
      const h = Math.min(top + height, rect.bottom, lens.bottom) - y;
      if (w <= 0 || h <= 0) return false;
      // Match the printed artwork's night palette, including the filter on a
      // research card's wrapper. Portraits and original figures keep their color.
      const tone = image.parentElement.matches('.work-art') ? getComputedStyle(image.parentElement).filter : style.filter;
      if (!('filter' in ctx)) {
        if (sampleFilter !== null && sampleFilter !== tone) return false;
        sampleFilter = tone;
      }
      ctx.save();
      if ('filter' in ctx) ctx.filter = tone;
      for (let box = image; box && box.tagName !== 'MAIN'; box = box.parentElement) {
        const css = box === image ? style : getComputedStyle(box);
        if (box !== image && !['hidden', 'clip', 'auto', 'scroll'].includes(css.overflowX)) continue;
        const r = box.getBoundingClientRect();
        ctx.beginPath();
        const radius = Math.min(r.width / 2, r.height / 2, parseFloat(css.borderTopLeftRadius) || 0);
        if (ctx.roundRect) ctx.roundRect(r.left - lens.left, r.top - lens.top, r.width, r.height, radius);
        else ctx.rect(r.left - lens.left, r.top - lens.top, r.width, r.height);
        ctx.clip();
      }
      ctx.globalAlpha = Number(style.opacity);
      ctx.drawImage(image, (x - left) * image.naturalWidth / width, (y - top) * image.naturalHeight / height,
        w * image.naturalWidth / width, h * image.naturalHeight / height, x - lens.left, y - lens.top, w, h);
      ctx.restore();
      return true;
    }
    function paint() {
      frame = 0;
      if (quietGlass.matches || !nearby.size) { sample.hidden = true; return; }
      const lens = element.getBoundingClientRect();
      if (!lens.width || !lens.height) { sample.hidden = true; return; }
      const ratio = Math.min(devicePixelRatio || 1, 2);
      const width = Math.round(lens.width * ratio), height = Math.round(lens.height * ratio);
      if (sample.width !== width || sample.height !== height) { sample.width = width; sample.height = height; }
      ctx.setTransform(width / lens.width, 0, 0, height / lens.height, 0, 0);
      ctx.clearRect(0, 0, lens.width, lens.height);
      let visible = false;
      sampleFilter = null;
      for (const image of nearby) if (drawImage(image, lens)) visible = true;
      sample.style.filter = sampleFilter && sampleFilter !== 'none'
        ? sampleFilter + ' var(--surface-sample-filter, opacity(1))' : '';
      sample.hidden = !visible;
    }
    function schedule() {
      if (!frame && (nearby.size || !sample.hidden)) frame = requestAnimationFrame(paint);
    }
    function observeBand() {
      const lens = element.getBoundingClientRect();
      const viewport = document.documentElement;
      const pad = 12;
      const margins = [lens.top - pad, viewport.clientWidth - lens.right - pad,
        viewport.clientHeight - lens.bottom - pad, lens.left - pad].map(n => -Math.max(0, Math.floor(n)) + 'px').join(' ');
      const bounds = quietGlass.matches || !lens.width || !lens.height ? '' : margins;
      if (bounds === regionBounds) return;
      regionBounds = bounds;
      region?.disconnect();
      region = null;
      nearby.clear();
      sample.hidden = true;
      if (!bounds) return;
      region = new IntersectionObserver((entries, source) => {
        if (source !== region) return;
        for (const entry of entries) {
          if (entry.isIntersecting) nearby.add(entry.target);
          else nearby.delete(entry.target);
        }
        schedule();
      }, {rootMargin: margins});
      for (const image of images) region.observe(image);
    }
    addEventListener('scroll', schedule, {passive:true});
    new MutationObserver(schedule).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
    addEventListener('resize', observeBand);
    document.addEventListener('load', event => { if (nearby.has(event.target)) schedule(); }, true);
    quietGlass.addEventListener('change', observeBand);
    new ResizeObserver(observeBand).observe(element);
    observeBand();
  }
})();
