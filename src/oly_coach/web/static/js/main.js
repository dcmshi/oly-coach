// The page: which view is showing, the bar across the top, the shortcuts list.

import { button, h, hideTip, icon } from "./dom.js";
import { board } from "./board.js";
import { clipView } from "./clip.js";

const app = document.getElementById("app");
let leave = null;
let turn = 0;

// Addresses look like #/?lift=snatch and #/clip?id=day/clip&rep=2, so every view can be linked and reloaded.
function where() {
  const [path, search = ""] = location.hash.replace(/^#/, "").split("?");
  return { path: path || "/", query: new URLSearchParams(search) };
}
export const boardLink = (query = "") => `#/${query ? `?${query}` : ""}`;

function themeButton() {
  const dark = () => document.documentElement.dataset.theme === "dark";
  const b = button("Switch theme", { icon: "dark", onclick: () => window.toggleTheme() });
  const show = () => { b.replaceChildren(icon(dark() ? "light" : "dark")); b.title = dark() ? "Switch to the light theme" : "Switch to the dark theme"; b.setAttribute("aria-label", b.title); };
  addEventListener("themechange", show);
  show();
  return b;
}

const SHORTCUTS = [
  [["Space"], "Play or pause"],
  [["←", "→"], "One frame back or forward"],
  [["Shift", "←"], "Ten frames; also with →"],
  [["P", "N"], "Previous or next rep"],
  [["1–9"], "Go to that rep"],
  [["L"], "Repeat the current rep"],
  [["−", "+"], "Slower or faster"],
  [["Z"], "Charts: this rep or the whole clip"],
  [["[", "]"], "Previous or next clip of the day"],
  [["Esc"], "Back to the sessions"],
];
const help = h("dialog", { class: "help", "aria-labelledby": "help-title" },
  h("h2", { id: "help-title" }, "Keyboard shortcuts"),
  h("p", { class: "quiet", style: { marginBottom: "14px" } }, "These work while a clip is open."),
  h("dl", null, SHORTCUTS.map(([keys, what]) => [h("dt", null, keys.map((k) => h("kbd", null, k))), h("dd", null, what)])),
  h("form", { method: "dialog" }, h("button", { class: "button main" }, "Close")));
document.body.append(help);
export const showHelp = () => help.showModal();

export function pageBar(...middle) {
  return h("header", { class: "bar" },
    h("a", { class: "mark", href: boardLink() }, "oly-coach"), middle,
    middle.length ? null : h("span", { class: "gap" }),
    h("div", null, button("Keyboard shortcuts", { icon: "keys", onclick: showHelp }), themeButton()));
}

export function message(title, ...paragraphs) {
  return h("main", { class: "message" }, h("h1", null, title), paragraphs.map((p) => (typeof p === "string" ? h("p", null, p) : p)));
}

async function show() {
  const mine = ++turn;
  const { path, query } = where();
  leave?.();
  leave = null;
  hideTip();
  try {
    const view = path === "/clip" ? await clipView(query) : await board(query);
    if (mine !== turn) { view.leave?.(); return; } // the reader has already gone somewhere else
    leave = view.leave;
    document.title = view.title;
    app.replaceChildren(...view.nodes);
    scrollTo(0, view.scroll ?? 0);
    view.shown?.();
  } catch (e) {
    if (mine !== turn) return;
    document.title = "oly-coach";
    app.replaceChildren(pageBar(), message("This page could not be shown", e.message,
      h("p", null, h("a", { href: boardLink() }, "Go to all sessions"))));
  }
}

addEventListener("hashchange", show);
show();
