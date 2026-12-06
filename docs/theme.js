/* Apply the saved theme before the stylesheet loads to avoid a color flash. */
(() => {
  "use strict";
  const key = "orbit-theme";
  const root = document.documentElement;
  const apply = value => {
    const theme = value === "light" ? "light" : "dark";
    root.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", theme === "light" ? "#f6f3e9" : "#171b15");
    const button = document.getElementById("theme-toggle");
    if (button) {
      button.setAttribute("aria-pressed", String(theme === "light"));
      button.title = theme === "light" ? "Switch to dark mode" : "Switch to light mode";
      button.querySelector(".theme-label").textContent = theme === "light" ? "Dark" : "Light";
    }
  };
  let saved;
  try { saved = localStorage.getItem(key); } catch (_) { /* Storage can be disabled. */ }
  apply(saved);
  document.addEventListener("DOMContentLoaded", () => {
    apply(root.dataset.theme);
    document.getElementById("theme-toggle")?.addEventListener("click", () => {
      apply(root.dataset.theme === "light" ? "dark" : "light");
      try { localStorage.setItem(key, root.dataset.theme); } catch (_) { /* The toggle still works without persistence. */ }
    });
  });
  window.addEventListener("storage", event => {
    if (event.key === key || event.key === null) apply(event.newValue);
  });
})();
