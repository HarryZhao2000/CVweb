(() => {
  const key = 'haoranzhao.newVersion.appearance';
  const labels = {light: 'Light', dark: 'Dark', auto: 'Auto'};
  const systemDark = matchMedia('(prefers-color-scheme: dark)');
  const root = document.documentElement;
  const chromeColors = document.querySelectorAll('meta[name="theme-color"]');
  let refreshControls;
  let storageWritable = true;

  function readMode(fallback = 'auto') {
    try {
      const value = localStorage.getItem(key);
      return Object.hasOwn(labels, value) ? value : 'auto';
    } catch {
      return fallback;
    }
  }

  let mode = readMode();
  function apply() {
    const dark = mode === 'dark' || (mode === 'auto' && systemDark.matches);
    root.dataset.theme = dark ? 'dark' : 'light';
    for (const tag of chromeColors) tag.content = dark ? '#222320' : '#f8f7f2';
    refreshControls?.();
  }

  // This script runs before the stylesheets so a saved preference applies on first paint.
  apply();
  systemDark.addEventListener('change', apply);
  window.addEventListener('storage', event => {
    if (event.key !== key && event.key !== null) return;
    mode = readMode(mode);
    apply();
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted && storageWritable) mode = readMode(mode);
    apply();
  });

  function followPointer(surface) {
    const quiet = matchMedia('(prefers-reduced-motion: reduce), (prefers-reduced-transparency: reduce), (prefers-contrast: more), (forced-colors: active)');
    let frame = 0, clientX, clientY;
    function reset() {
      cancelAnimationFrame(frame); frame = 0;
      surface.removeAttribute('data-lit');
      surface.removeAttribute('data-pressed');
      for (const prop of ['--shine-x', '--shine-y', '--shine-angle']) surface.style.removeProperty(prop);
    }
    function paint() {
      frame = 0;
      const b = surface.getBoundingClientRect();
      if (!b.width || !b.height) return;
      const x = Math.min(1, Math.max(0, (clientX-b.left)/b.width));
      const y = Math.min(1, Math.max(0, (clientY-b.top)/b.height));
      surface.style.setProperty('--shine-x', (x*100).toFixed(1) + '%');
      surface.style.setProperty('--shine-y', (y*100).toFixed(1) + '%');
      surface.style.setProperty('--shine-angle', (90 + Math.atan2(y-.5, x-.5)*180/Math.PI).toFixed(1) + 'deg');
    }
    function track(event) {
      if (quiet.matches || !event.isPrimary) return;
      if (event.pointerType === 'touch' && event.type !== 'pointerdown' && !surface.hasAttribute('data-pressed')) return;
      clientX = event.clientX; clientY = event.clientY;
      surface.setAttribute('data-lit', '');
      if (event.type === 'pointerdown' && event.button === 0) surface.setAttribute('data-pressed', '');
      if (!frame) frame = requestAnimationFrame(paint);
    }
    for (const type of ['pointerenter','pointermove','pointerdown']) surface.addEventListener(type, track, {passive:true});
    surface.addEventListener('pointerleave', reset);
    surface.addEventListener('pointercancel', reset);
    window.addEventListener('pointerup', event => {
      surface.removeAttribute('data-pressed');
      if (event.pointerType === 'touch') reset();
    }, {passive:true});
    window.addEventListener('blur', reset);
    quiet.addEventListener('change', reset);
  }

  document.addEventListener('DOMContentLoaded', () => {
    const compact = matchMedia('(max-width: 1349.98px), (max-height: 460px), (pointer: coarse)');
    const paths = {
      auto: '<circle cx="12" cy="12" r="8.3"/><path d="M12 3.7a8.3 8.3 0 0 1 0 16.6Z" fill="currentColor" stroke="none"/>',
      light: '<circle cx="12" cy="12" r="3.7"/><path d="M12 2.7v2.1m0 14.4v2.1M2.7 12h2.1m14.4 0h2.1M5.4 5.4l1.5 1.5m10.2 10.2 1.5 1.5M5.4 18.6l1.5-1.5M17.1 6.9l1.5-1.5"/>',
      dark: '<path d="M19.9 14.1a8.1 8.1 0 0 1-10-10 8.4 8.4 0 1 0 10 10Z"/>'
    };
    const icon = value => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + paths[value] + '</svg>';
    const aside = document.createElement('aside');
    aside.className = 'appearance';
    aside.setAttribute('aria-label', 'Appearance');
    const options = Object.entries(labels).map(([value, label]) =>
      '<label class="appearance-option"><input class="sr-only" type="radio" name="appearance" value="' + value + '"><span class="appearance-choice">' + icon(value) + '<span>' + label + '</span></span></label>'
    );
    aside.innerHTML = '<button type="button" class="appearance-toggle" aria-controls="appearance-options" aria-expanded="false"><span class="appearance-toggle-icon"></span></button>' +
      '<fieldset class="appearance-panel" id="appearance-options"><legend class="sr-only">Color scheme</legend>' +
      '<span class="appearance-lens" aria-hidden="true"></span>' + options.join('') + '</fieldset>';
    const toggle = aside.querySelector('button');
    const panel = aside.querySelector('fieldset');
    const radios = [...panel.querySelectorAll('input')];
    let open = false;
    let leaveTimer;
    const choice = window.createLiquidSelection?.(panel, {
      getItem: () => panel.querySelector(':checked')?.closest('label')
    });

    function cancelDismiss() { clearTimeout(leaveTimer); }

    function showOptions(show, focusToggle = false) {
      cancelDismiss();
      open = compact.matches && show;
      toggle.hidden = !compact.matches;
      toggle.setAttribute('aria-expanded', String(open));
      panel.hidden = compact.matches && !open;
      choice?.place(true);
      if (focusToggle && compact.matches) toggle.focus({preventScroll: true});
    }

    refreshControls = () => {
      for (const radio of radios) radio.checked = radio.value === mode;
      const description = 'Appearance: ' + labels[mode] + (mode === 'auto' ? ' (follow system)' : '');
      toggle.setAttribute('aria-label', description);
      toggle.title = description;
      toggle.querySelector('.appearance-toggle-icon').innerHTML = icon(mode);
      choice?.place();
    };

    function updateLayout() {
      const hadFocus = aside.contains(document.activeElement);
      root.toggleAttribute('data-compact-appearance', compact.matches);
      showOptions(false, hadFocus);
      if (hadFocus && !compact.matches) panel.querySelector(':checked').focus({preventScroll: true});
    }

    toggle.addEventListener('click', event => {
      showOptions(!open);
      if (open && event.detail === 0) panel.querySelector(':checked').focus({preventScroll: true});
    });
    panel.addEventListener('change', event => {
      if (!radios.includes(event.target)) return;
      mode = event.target.value;
      try {
        localStorage.setItem(key, mode);
        storageWritable = true;
      } catch {
        storageWritable = false;
      }
      apply();
    });
    aside.addEventListener('pointerenter', cancelDismiss);
    aside.addEventListener('focusin', cancelDismiss);
    aside.addEventListener('pointerleave', event => {
      if (!open || event.pointerType !== 'mouse' || event.sourceCapabilities?.firesTouchEvents) return;
      cancelDismiss();
      leaveTimer = setTimeout(() => showOptions(false), 220);
    });
    document.addEventListener('keydown', event => {
      if (!open || event.key !== 'Escape') return;
      event.preventDefault();
      showOptions(false, aside.contains(document.activeElement));
    });
    document.addEventListener('pointerdown', event => {
      if (open && !toggle.contains(event.target) && !panel.contains(event.target)) showOptions(false);
    });
    aside.addEventListener('focusout', event => {
      if (open && event.relatedTarget && !aside.contains(event.relatedTarget)) showOptions(false);
    });
    compact.addEventListener('change', updateLayout);
    document.body.append(aside);
    refreshControls();
    updateLayout();
    followPointer(panel);
    followPointer(toggle);
    if (window.ResizeObserver) new ResizeObserver(() => choice?.place()).observe(panel);
    document.fonts?.ready.then(() => choice?.place());
  }, {once: true});
})();
