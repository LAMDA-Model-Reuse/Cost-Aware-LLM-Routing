/* Orbiting planets gather into the existing SVG mark, then land in the header. */
(() => {
  "use strict";
  const root = document.documentElement;
  const overlay = document.querySelector("#orbit-arrival");
  const boot = window.ORBIT_ENTRANCE;
  if (!boot || !root.classList.contains("orbit-entering")) { overlay?.remove(); return; }

  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const logo = document.querySelector(".brand svg");
  const system = overlay.querySelector(".arrival-system");
  const field = overlay.querySelector(".arrival-field");
  const backdrop = overlay.querySelector(".arrival-backdrop");
  const wordmark = overlay.querySelector(".arrival-wordmark");
  const skip = overlay.querySelector(".arrival-skip");
  const ringA = overlay.querySelector(".arrival-orbit-a");
  const ringB = overlay.querySelector(".arrival-orbit-b");
  const outer = overlay.querySelector(".arrival-outer-orbit");
  const core = overlay.querySelector(".arrival-core");
  const planets = Array.from(overlay.querySelectorAll(".arrival-planets circle"));
  const content = Array.from(document.querySelectorAll(".site-header, main, footer"));
  const duration = 3200;
  let frame = 0, start = null, done = false, size = 0, origin = null, destination = null;

  const clamp = x => Math.max(0, Math.min(1, x));
  const smooth = x => { const p = clamp(x); return p * p * (3 - 2 * p); };
  const mix = (a, b, p) => a + (b - a) * p;
  const easeFlight = x => { const p = clamp(x); return p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2; };

  function finish() {
    if (done) return;
    done = true;
    cancelAnimationFrame(frame);
    clearTimeout(boot.timeout);
    root.classList.remove("orbit-entering", "orbit-revealing");
    root.style.removeProperty("--arrival-reveal");
    root.style.removeProperty("--arrival-page-shift");
    content.forEach(element => { element.inert = false; });
    logo.style.removeProperty("opacity");
    const focusWasOnSkip = document.activeElement === skip;
    overlay.remove();
    if (focusWasOnSkip) logo.closest("a").focus({preventScroll: true});
    document.removeEventListener("keydown", onKey);
    document.removeEventListener("visibilitychange", onVisibility);
    window.removeEventListener("resize", measure);
    window.removeEventListener("pagehide", finish);
    reduced.removeEventListener("change", finish);
    delete window.ORBIT_ENTRANCE;
  }
  // Install cleanup before locking content, including for the boot watchdog.
  boot.finish = finish;
  function onKey(event) { if (event.key === "Escape") { event.preventDefault(); finish(); } }
  function onVisibility() { if (document.hidden) finish(); }
  function measure() {
    size = Math.min(innerWidth * .76, innerHeight * .6, 500);
    origin = {x: document.documentElement.clientWidth / 2, y: innerHeight * .47};
    const rect = logo.getBoundingClientRect();
    destination = {x: rect.left + rect.width / 2, y: rect.top + rect.height / 2, size: rect.width};
    system.style.width = size + "px";
    system.style.height = size + "px";
    system.style.left = "0";
    system.style.top = "0";
    wordmark.style.top = (origin.y + size / 2 + 22) + "px";
  }
  function ellipsePoint(rx, ry, degrees, angle, gather) {
    const rotation = degrees * Math.PI / 180;
    const x = rx * Math.cos(angle), y = ry * Math.sin(angle);
    return [200 + (x * Math.cos(rotation) - y * Math.sin(rotation)) * (1 - gather),
      200 + (x * Math.sin(rotation) + y * Math.cos(rotation)) * (1 - gather)];
  }
  function draw(now) {
    if (done) return;
    try {
      if (start === null) start = now;
      const t = Math.min(now - start, duration), seconds = t / 1000;
      const gather = smooth((t - 1250) / 850);
      const flight = easeFlight((t - 2050) / 1150);
      const reveal = smooth((t - 2250) / 760);
      const appear = smooth(t / 300);
      const currentSize = mix(size, destination.size, flight);
      const x = mix(origin.x, destination.x, flight);
      const y = mix(origin.y, destination.y, flight);
      system.style.transform = `translate3d(${x - currentSize / 2}px,${y - currentSize / 2}px,0) scale(${currentSize / size})`;
      system.style.opacity = String(appear * (1 - smooth((t - 3090) / 110)));
      const a = [mix(178, 180, gather), mix(88, 100, gather), mix(-26, -35, gather)];
      const b = [mix(142, 100, gather), mix(174, 180, gather), mix(18, -35, gather)];
      [ringA, ringB].forEach((ring, index) => {
        const [rx, ry, angle] = index ? b : a;
        ring.setAttribute("rx", rx); ring.setAttribute("ry", ry);
        ring.setAttribute("transform", `rotate(${angle} 200 200)`);
        ring.style.strokeWidth = String(mix(1, destination.size * 1.7 / 40, flight) * 400 / currentSize);
        ring.style.opacity = String(mix(.7, 1, gather));
      });
      const specs = [a, b, [194, 194, 0], a];
      const phases = [.3, 2.2, 4.4, 3.7], rates = [1.2, -.85, .65, -1.1];
      planets.forEach((planet, index) => {
        const [rx, ry, angle] = specs[index];
        const [px, py] = ellipsePoint(rx, ry, angle, phases[index] + seconds * rates[index], gather);
        planet.setAttribute("cx", px); planet.setAttribute("cy", py);
        planet.style.opacity = String(1 - gather);
      });
      core.setAttribute("r", mix(5, 50, gather));
      outer.style.opacity = String(.24 * (1 - gather));
      field.style.opacity = String(.28 * appear * (1 - smooth((t - 1500) / 650)));
      wordmark.style.opacity = String(appear * (1 - smooth((t - 1350) / 650)));
      backdrop.style.opacity = String(1 - reveal);
      skip.style.opacity = String(1 - reveal);
      if (t >= 2250) root.classList.add("orbit-revealing");
      root.style.setProperty("--arrival-reveal", reveal);
      root.style.setProperty("--arrival-page-shift", ((1 - reveal) * 12) + "px");
      logo.style.opacity = String(smooth((t - 3090) / 110));
      overlay.dataset.phase = t < 1250 ? "orbit" : t < 2050 ? "gather" : "land";
      if (t >= duration) finish();
      else frame = requestAnimationFrame(draw);
    } catch (_) { finish(); }
  }

  if (reduced.matches || document.hidden || !logo || scrollY > 0) { finish(); return; }
  content.forEach(element => { element.inert = true; });
  measure();
  skip.addEventListener("click", finish);
  document.addEventListener("keydown", onKey);
  document.addEventListener("visibilitychange", onVisibility);
  window.addEventListener("resize", measure);
  window.addEventListener("pagehide", finish);
  reduced.addEventListener("change", finish);
  frame = requestAnimationFrame(draw);
})();
