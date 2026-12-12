(() => {
  const header = document.querySelector('.masthead');
  if (!header) return;
  const disclosure = header.querySelector('.menu-disclosure');
  const trigger = disclosure.querySelector('summary');
  const mobileMenu = header.querySelector('.mobile-nav');
  const tracks = [...header.querySelectorAll('nav')];
  const links = tracks.map(track => [...track.querySelectorAll('a')]);
  const sections = links[0]
    .filter(link => link.getAttribute('href').startsWith('#'))
    .map(link => ({link, section: document.getElementById(link.hash.slice(1))}))
    .filter(({section}) => section);
  let current = header.querySelector('nav a[aria-current]')?.href;
  let selected = current;
  let pending = null;
  let replay = null;
  const lenses = new Map();

  function repaint(snap = false) {
    for (const lens of lenses.values()) lens.place(snap);
  }

  // Replay the real anchor once the glass lands, so history, fragments and
  // the destination's scroll position follow the browser's normal behavior.
  function navigatePending(track) {
    if (!pending || pending.track !== track) return;
    const {link} = pending;
    pending = null;
    replay = link;
    try { link.click(); } finally { replay = null; }
  }

  function cancelPending() {
    if (!pending) return;
    pending = null;
    selected = current;
    repaint();
  }

  const responsiveLight = matchMedia('(hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference) and (prefers-contrast: no-preference)');
  for (const [i, track] of tracks.entries()) {
    if (!window.createLiquidSelection) break;
    const mobile = track === mobileMenu;
    const glass = document.createElement('span');
    glass.className = 'nav-selection';
    glass.setAttribute('aria-hidden', 'true');
    track.prepend(glass);
    const lens = window.createLiquidSelection(track, {
      axis: mobile ? 'y' : 'x',
      getItem: () => (!mobile || disclosure.open) && links[i].find(a => a.href === selected),
      onRest: () => navigatePending(track)
    });
    lenses.set(track, lens);
    if (window.ResizeObserver) new ResizeObserver(() => lens.place()).observe(track);
    track.addEventListener('pointermove', event => {
      if (!responsiveLight.matches || event.pointerType === 'touch') return;
      const box = glass.getBoundingClientRect();
      if (!box.width || !box.height) return;
      const clamp = value => Math.min(1, Math.max(0, value));
      const x = clamp((event.clientX-box.left)/box.width), y = clamp((event.clientY-box.top)/box.height);
      track.style.setProperty('--nav-shine-x', (100*x).toFixed(1) + '%');
      track.style.setProperty('--nav-shine-y', (100*y).toFixed(1) + '%');
      track.style.setProperty('--nav-shine-angle', (90 + Math.atan2(y-.5, x-.5)*180/Math.PI).toFixed(1) + 'deg');
    }, {passive:true});
    track.addEventListener('pointerleave', () => {
      for (const prop of ['--nav-shine-x','--nav-shine-y','--nav-shine-angle']) track.style.removeProperty(prop);
    });
  }

  function setSection(href) {
    if (current === href) return;
    current = href;
    for (const group of links) for (const link of group) {
      if (link.href === current) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
  }

  function syncFromPage(snap = false) {
    if (sections.length) {
      const threshold = header.getBoundingClientRect().bottom + 32;
      const maxScroll = Math.max(0, document.documentElement.scrollHeight - innerHeight);
      const atEnd = maxScroll > 0 && scrollY >= maxScroll - 2;
      let active = sections[0];
      for (const entry of sections) {
        const top = entry.section.getBoundingClientRect().top;
        if (top <= threshold || (atEnd && top < innerHeight)) active = entry;
        // A short last section may never reach the sticky header. Honour the
        // actual anchor when the browser clamps its scroll position.
        if (entry.link.hash === location.hash) {
          const margin = parseFloat(getComputedStyle(entry.section).scrollMarginTop) || 0;
          const anchored = Math.min(maxScroll, Math.max(0, top + scrollY - margin));
          if (Math.abs(scrollY - anchored) <= 2) { active = entry; break; }
        }
      }
      setSection(active.link.href);
    }
    if (!pending) {
      selected = current;
      repaint(snap);
    }
  }

  function follow(link, mobile, sameDocument) {
    if (mobile) disclosure.open = false;
    if (!sameDocument) return;
    setSection(link.href);
    if (mobile) {
      const target = document.getElementById(link.hash.slice(1));
      if (!target) return;
      if (!target.hasAttribute('tabindex')) {
        target.tabIndex = -1;
        target.addEventListener('blur', () => target.removeAttribute('tabindex'), {once:true});
      }
      target.focus({preventScroll:true});
    }
  }

  for (const track of tracks) track.addEventListener('click', event => {
    const link = event.target.closest('a');
    if (!link || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey ||
        event.shiftKey || event.altKey || link.hasAttribute('download') ||
        (link.target && link.target !== '_self') || link.origin !== location.origin) return;
    const mobile = track === mobileMenu;
    const sameDocument = Boolean(link.hash) && link.pathname === location.pathname && link.search === location.search;
    if (link === replay) { follow(link, mobile, sameDocument); return; }
    pending = null;
    selected = link.href;
    repaint();
    if ((mobile || !sameDocument) && lenses.get(track)?.moving) {
      event.preventDefault();
      pending = {track, link};
      return;
    }
    follow(link, mobile, sameDocument);
  });

  disclosure.addEventListener('toggle', () => {
    if (!disclosure.open && pending?.track === mobileMenu) cancelPending();
    lenses.get(mobileMenu)?.place(true);
  });
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape') return;
    cancelPending();
    if (disclosure.open) { disclosure.open = false; trigger.focus(); }
  });
  document.addEventListener('click', event => {
    if (pending && !pending.track.contains(event.target)) cancelPending();
    if (disclosure.open && !disclosure.contains(event.target)) disclosure.open = false;
  });
  disclosure.addEventListener('focusout', event => {
    if (event.relatedTarget && !disclosure.contains(event.relatedTarget)) {
      if (pending?.track === mobileMenu) cancelPending();
      disclosure.open = false;
    }
  });
  matchMedia('(max-width: 730px)').addEventListener('change', () => {
    cancelPending();
    disclosure.open = false;
    repaint(true);
  });
  let scrollFrame = 0;
  function queueSync() {
    if (!scrollFrame) scrollFrame = requestAnimationFrame(() => { scrollFrame = 0; syncFromPage(); });
  }
  if (sections.length) {
    window.addEventListener('scroll', queueSync, {passive:true});
    window.addEventListener('hashchange', queueSync);
    window.addEventListener('resize', queueSync);
  }
  window.addEventListener('popstate', () => { cancelPending(); queueSync(); });
  window.addEventListener('pagehide', () => { pending = null; });
  window.addEventListener('pageshow', () => {
    pending = null; disclosure.open = false; syncFromPage(true);
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && pending) navigatePending(pending.track);
  });
  document.fonts?.ready.then(() => repaint());
  syncFromPage(true);
})();
