// A line at the foot of the page that says what was just done, and takes it back.

import { h } from "./dom.js";

const node = h("div", { class: "notice", role: "status", hidden: true });
let timer = null;
let undo = null;

export function notice(text, back = null) {
  if (!node.isConnected) document.body.append(node);
  undo = back;
  node.replaceChildren(h("span", null, text), ...(back ? [h("button", { type: "button", onclick: takeBack }, "Undo")] : []));
  node.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => { node.hidden = true; }, back ? 9000 : 5000);
}
export async function takeBack() {
  const back = undo;
  if (!back) return;
  undo = null;
  node.hidden = true;
  await back();
}
// Ctrl+Z works for as long as nothing else has been changed, but not inside a field, which has its own.
addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z" && undo && !e.target.closest?.("input, textarea, select")) { e.preventDefault(); takeBack(); }
});
