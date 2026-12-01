/* Continuous, constant-speed source strips, with native scrolling for access. */
(() => {
  "use strict";
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  document.querySelectorAll("[data-marquee]").forEach(panel => {
    const viewport = panel.querySelector(".resource-window");
    const track = panel.querySelector(".resource-track");
    const originals = Array.from(track.children);
    originals.forEach(card => {
      const copy = card.cloneNode(true);
      copy.classList.add("marquee-copy");
      copy.setAttribute("aria-hidden", "true");
      copy.querySelectorAll("a").forEach(link => { link.tabIndex = -1; });
      track.append(copy);
    });
    const firstCopy = track.querySelector(".marquee-copy");
    const arrows = Array.from(panel.querySelectorAll("[data-scroll]"));
    const speed = 39; // 1.5 × the original 26 CSS pixels per second.
    let cycle = 0, position = 0, previous = 0, frame = 0, resumeTimer = 0;
    let visible = false, overLink = false, interacting = false;

    function canMove() {
      const focused = document.activeElement;
      const keyboardNavigation = viewport.contains(focused) || (arrows.includes(focused) && focused.matches(":focus-visible"));
      return cycle > 0 && visible && !overLink && !interacting && !document.hidden && !reduced.matches && !keyboardNavigation;
    }
    function tick(now) {
      frame = 0;
      if (!canMove()) { previous = 0; return; }
      if (previous) position = (position + speed * Math.min((now - previous) / 1000, .1)) % cycle;
      viewport.scrollLeft = position;
      previous = now;
      frame = requestAnimationFrame(tick);
    }
    function update() {
      cancelAnimationFrame(frame); frame = 0; previous = 0;
      position = viewport.scrollLeft;
      if (canMove()) frame = requestAnimationFrame(tick);
    }
    function measure() {
      cycle = reduced.matches ? 0 : firstCopy.offsetLeft - originals[0].offsetLeft;
      if (cycle > 0 && viewport.scrollLeft >= cycle) viewport.scrollLeft %= cycle;
      arrows.forEach(button => { button.disabled = viewport.scrollWidth <= viewport.clientWidth + 1; });
      update();
    }
    function manualScroll() {
      interacting = true; update(); clearTimeout(resumeTimer);
      resumeTimer = setTimeout(() => { interacting = false; update(); }, 1800);
    }
    panel.addEventListener("pointerover", event => {
      if (event.pointerType !== "touch" && event.target.closest(".resource-link")) { overLink = true; update(); }
    });
    panel.addEventListener("pointerout", event => {
      if (event.target.closest(".resource-link")) { overLink = false; update(); }
    });
    panel.addEventListener("pointerleave", () => { overLink = false; update(); });
    panel.addEventListener("focusin", update);
    panel.addEventListener("focusout", () => setTimeout(update, 0));
    viewport.addEventListener("pointerdown", manualScroll, {passive: true});
    viewport.addEventListener("touchmove", manualScroll, {passive: true});
    viewport.addEventListener("wheel", manualScroll, {passive: true});
    viewport.addEventListener("scroll", () => { if (!canMove()) position = viewport.scrollLeft; }, {passive: true});
    arrows.forEach(button => {
      button.hidden = false;
      button.addEventListener("click", () => {
        manualScroll();
        const direction = Number(button.dataset.scroll);
        const step = track.children[1] ? track.children[1].offsetLeft - track.children[0].offsetLeft : viewport.clientWidth;
        let start = viewport.scrollLeft;
        if (!reduced.matches && direction < 0 && start < step) {
          start += cycle;
          viewport.scrollLeft = start;
        }
        const max = viewport.scrollWidth - viewport.clientWidth;
        let end = start + direction * step;
        if (reduced.matches) {
          if (end < 0) end = max;
          else if (start >= max - 1 && direction > 0) end = 0;
        }
        viewport.scrollTo({left: end, behavior: reduced.matches ? "auto" : "smooth"});
      });
    });
    document.addEventListener("visibilitychange", update);
    reduced.addEventListener("change", measure);
    new ResizeObserver(measure).observe(viewport);
    new IntersectionObserver(entries => {
      visible = entries[0].isIntersecting; update();
    }, {threshold: .1}).observe(panel);
    panel.classList.add("marquee-ready");
    measure();
  });
})();
