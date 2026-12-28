// The page: which view is showing, the bar across the top, the shortcuts list.

import { overview } from "./api.js";
import { active, install, isMine, onJobs, pill } from "./newclip.js";
import { button, h, hideTip, icon } from "./dom.js";
import { board, clipLink, stopChoosing } from "./board.js";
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
  [["B"], "Bar path or figure larger, without the charts"],
  [["[", "]"], "Previous or next clip of the day"],
  [["Ctrl", "Z"], "Take back the last change to clips' details, then the one before"],
  [["Esc"], "Back to all clips"],
];
const help = h("dialog", { class: "help", "aria-labelledby": "help-title" },
  h("h2", { id: "help-title" }, "Keyboard shortcuts"),
  h("p", { class: "quiet", style: { marginBottom: "14px" } }, "These work while a clip is open."),
  h("dl", null, SHORTCUTS.map(([keys, what]) => [h("dt", null, keys.map((k) => h("kbd", null, k))), h("dd", null, what)])),
  h("form", { method: "dialog" }, h("button", { class: "button main" }, "Close")));
document.body.append(help);
export const showHelp = () => help.showModal();

let analysing; // one for all pages: it follows the queue for as long as the page is open
export function pageBar(...middle) {
  analysing ??= pill();
  return h("header", { class: "bar" },
    h("a", { class: "mark", href: boardLink() }, "oly-coach"), middle,
    middle.length ? null : h("span", { class: "gap" }), where().path === "/clip" ? analysing.node : null,
    h("div", { class: "tools" },
    button("Keyboard shortcuts", { icon: "keys", onclick: showHelp }), themeButton()));
}

export function message(title, ...paragraphs) {
  return h("main", { class: "message" }, h("h1", null, title), paragraphs.map((p) => (typeof p === "string" ? h("p", null, p) : p)));
}

export async function show() {
  const mine = ++turn;
  const { path, query } = where();
  if (path === "/clip") stopChoosing();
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

// A finished analysis opens by itself if it was started here and nothing else is going on; otherwise the sheet
// shows the new clip. A reader looking at another clip is left alone.
onJobs((ended, begun) => {
  if (!ended.length && !begun) return;
  overview(true).catch(() => {});
  if (where().path === "/clip") {
    if (ended.some((j) => j.state === "done" && j.run === where().query.get("id"))) show(); // this very clip, analysed again
    return;
  }
  const last = ended.findLast((j) => j.state === "done" && isMine(j) && !j.skipped.length);
  if (last && !active().length && !document.querySelector("dialog[open]")) location.hash = clipLink(last.run).slice(1);
  else show();
});

window.pageStarted = true;
install();
addEventListener("hashchange", show);
// Labels are measured before they are placed, so the page waits for its typeface. It comes from the same server.
document.fonts.load(`600 14px ${getComputedStyle(document.documentElement).getPropertyValue("--f-text")}`).catch(() => {}).then(show);
