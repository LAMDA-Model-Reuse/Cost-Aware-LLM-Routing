/* Apply the saved theme before the stylesheet loads to avoid a color flash. */
(() => {
  "use strict";
  const key = "orbit-theme";
  const root = document.documentElement;
  const apply = value => {
    const theme = value === "light" ? "light" : "dark";
    root.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", theme === "light" ? "#fafbf9" : "#171b15");
    document.querySelectorAll("[data-theme-value]").forEach(button => {
      button.setAttribute("aria-pressed", String(button.dataset.themeValue === theme));
    });
  };
  let saved;
  try { saved = localStorage.getItem(key); } catch (_) { /* Storage can be disabled. */ }
  apply(saved);
  document.addEventListener("DOMContentLoaded", () => {
    apply(root.dataset.theme);
    document.getElementById("theme-switch")?.addEventListener("click", event => {
      const button = event.target.closest("button[data-theme-value]");
      if (!button) return;
      apply(button.dataset.themeValue);
      try { localStorage.setItem(key, root.dataset.theme); } catch (_) { /* The toggle still works without persistence. */ }
    });
  });
  window.addEventListener("storage", event => {
    if (event.key === key || event.key === null) apply(event.newValue);
  });
})();
