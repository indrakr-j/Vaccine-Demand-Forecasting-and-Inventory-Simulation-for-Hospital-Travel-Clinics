/** Theme controller: clean Light / Dark mode with localStorage persistence. */

const STORAGE_KEY = "vi.theme";

function preferredTheme() {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    /* storage blocked */
  }
  return "light";
}

function updateToggleButtons(theme) {
  document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
    const isDark = theme === "dark";
    btn.setAttribute("aria-pressed", String(isDark));
    btn.title = isDark ? "Switch to light mode" : "Switch to dark mode";
    const label = btn.querySelector("[data-theme-label]");
    if (label) label.textContent = isDark ? "Light" : "Dark";
  });
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.body?.classList.add("theme-ready");
  updateToggleButtons(theme);
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  try {
    window.localStorage.setItem(STORAGE_KEY, next);
  } catch {
    /* ignore */
  }
  applyTheme(next);
}

function init() {
  applyTheme(preferredTheme());
  document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
    btn.addEventListener("click", toggleTheme);
  });
}

applyTheme(preferredTheme());
document.addEventListener("DOMContentLoaded", init, { once: true });
