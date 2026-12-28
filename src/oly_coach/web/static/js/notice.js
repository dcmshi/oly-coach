// A line at the foot of the page that says what was just done, and takes it back.

import { h } from "./dom.js";

const node = h("div", { class: "notice", role: "status", hidden: true });
let timer = null;
let undo = null;
let always = null; // what Ctrl+Z does once the line has gone: the server remembers the last changes
export const undoWith = (back) => { always = back; };

export function notice(text, back = null, label = "Undo") {
  if (!node.isConnected) document.body.append(node);
  undo = back;
  node.replaceChildren(h("span", null, text), ...(back ? [h("button", { type: "button", onclick: takeBack }, label)] : []));
  const bar = document.querySelector(".chooser"); // the line stays clear of it, however many rows it takes
  node.style.bottom = bar ? `${innerHeight - bar.getBoundingClientRect().top + 12}px` : "";
  node.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => { node.hidden = true; }, back ? 9000 : 5000);
}
export async function takeBack() {
  const back = undo ?? always;
  if (!back) return;
  undo = null;
  node.hidden = true;
  await back();
}
// Ctrl+Z takes back the last change, then the one before it, but not inside a field, which has its own.
addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z" && (undo || always) && !e.target.closest?.("input, textarea, select")) { e.preventDefault(); takeBack(); }
});
