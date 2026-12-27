// Runs before the page is drawn, so that it never flashes in the wrong theme. Not a module on purpose.
(() => {
  const system = matchMedia("(prefers-color-scheme: dark)");
  const stored = () => { try { return localStorage.getItem("theme"); } catch { return null; } };
  const apply = () => {
    document.documentElement.dataset.theme = stored() || (system.matches ? "dark" : "light");
    dispatchEvent(new Event("themechange"));
  };
  window.toggleTheme = () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", next); } catch { /* private window: it lasts until the page is closed */ }
    document.documentElement.dataset.theme = next;
    dispatchEvent(new Event("themechange"));
  };
  // If the page's own scripts never get to run, say so: a blocked file leaves nothing else to see.
  setTimeout(() => {
    if (window.pageStarted) return;
    const p = document.querySelector("#app .loading");
    if (p) p.textContent = "The page's scripts did not start. If you use a content or ad blocker, allow it on this address (127.0.0.1), then reload.";
  }, 8000);
  system.addEventListener("change", apply);
  apply();
})();
