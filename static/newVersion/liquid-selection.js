(() => {
  const quiet = matchMedia('(prefers-reduced-motion: reduce), (prefers-reduced-transparency: reduce), (prefers-contrast: more), (forced-colors: active)');

  window.createLiquidSelection = function (track, {getItem, axis = 'y', onRest = () => {}}) {
    const horizontal = axis === 'x';
    let frame = 0, lastTime = 0, startTime = 0;
    let center = 0, length = 0, velocity = 0, lengthVelocity = 0;
    let goalCenter = 0, goalLength = 0, crossStart = 0, crossSize = 0;
    track.removeAttribute('data-lens');

    function paint() {
      // Only stretch along the direction of travel. Even a jump across the
      // entire track keeps the same breadth and rounded sides as a short slide.
      const speed = Math.abs(velocity);
      const strain = speed / (speed + 360);
      const stretch = Math.min(length * .14, 10) * strain;
      const extent = length + stretch;
      const start = center - extent / 2;
      const px = n => n.toFixed(2) + 'px';
      track.style.setProperty('--lens-left', px(horizontal ? start : crossStart));
      track.style.setProperty('--lens-top', px(horizontal ? crossStart : start));
      track.style.setProperty('--lens-width', px(horizontal ? extent : crossSize));
      track.style.setProperty('--lens-height', px(horizontal ? crossSize : extent));
      track.style.setProperty('--lens-strain', strain.toFixed(3));
    }

    function settle() {
      const wasMoving = Boolean(frame);
      cancelAnimationFrame(frame);
      frame = 0;
      center = goalCenter;
      length = goalLength;
      velocity = lengthVelocity = 0;
      paint();
      if (wasMoving) onRest();
    }

    function advance(now) {
      const elapsed = now - startTime;
      const delta = Math.max(0, Math.min(.08, (now - lastTime) / 1000));
      lastTime = now;
      const steps = Math.max(1, Math.ceil(delta / .008));
      const dt = delta / steps;
      const frequency = 22, damping = 1.84 * frequency;
      for (let i = 0; i < steps; i++) {
        velocity += ((goalCenter - center) * frequency ** 2 - damping * velocity) * dt;
        lengthVelocity += ((goalLength - length) * frequency ** 2 - damping * lengthVelocity) * dt;
        center += velocity * dt;
        length += lengthVelocity * dt;
      }
      const error = Math.max(Math.abs(center - goalCenter), Math.abs(length - goalLength));
      const speed = Math.abs(velocity) + Math.abs(lengthVelocity);
      if (elapsed >= 500 || (error < .2 && speed < 6)) {
        settle();
      } else {
        paint();
        frame = requestAnimationFrame(advance);
      }
    }

    function place(snap = false) {
      const item = getItem();
      if (!track.clientWidth || !track.clientHeight || !item || !track.contains(item) ||
          !item.offsetWidth || !item.offsetHeight || getComputedStyle(item).visibility !== 'visible') {
        cancelAnimationFrame(frame);
        frame = 0;
        track.removeAttribute('data-lens');
        return;
      }
      const nextLength = horizontal ? item.offsetWidth : item.offsetHeight;
      const nextCenter = (horizontal ? item.offsetLeft : item.offsetTop) + nextLength / 2;
      const nextCross = horizontal ? item.offsetTop : item.offsetLeft;
      const nextSize = horizontal ? item.offsetHeight : item.offsetWidth;
      const first = !track.hasAttribute('data-lens');
      if (!first && !snap && goalCenter === nextCenter && goalLength === nextLength &&
          crossStart === nextCross && crossSize === nextSize) return;
      goalCenter = nextCenter; goalLength = nextLength;
      crossStart = nextCross; crossSize = nextSize;
      track.setAttribute('data-lens', '');
      if (first || snap || quiet.matches) {
        settle();
      } else {
        startTime = performance.now();
        if (!frame) {
          lastTime = startTime;
          frame = requestAnimationFrame(advance);
        }
      }
    }

    quiet.addEventListener('change', () => place(true));
    return {place, get moving() { return frame !== 0; }};
  };
})();
