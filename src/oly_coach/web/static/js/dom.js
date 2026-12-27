// Small helpers for building the page. Text always goes in as text nodes: file names and messages are data.

const SVG = "http://www.w3.org/2000/svg";

function build(node, props, children) {
  for (const [name, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "class") node.setAttribute("class", value);
    else if (name === "style") Object.assign(node.style, value); // through the CSSOM: the page's policy forbids style attributes
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

export const h = (tag, props, ...children) => build(document.createElement(tag), props, children);
export const s = (tag, props, ...children) => build(document.createElementNS(SVG, tag), props, children);

const ICONS = {
  play: () => [s("path", { class: "solid", d: "M4 2.500v11l9.500-5.500z" })],
  pause: () => [s("path", { class: "solid", d: "M3.500 2.500h3v11h-3zM9.500 2.500h3v11h-3z" })],
  back: () => [s("path", { d: "M10 3.500 5.500 8l4.500 4.500" })],
  forward: () => [s("path", { d: "M6 3.500 10.500 8 6 12.500" })],
  previous: () => [s("path", { d: "M11.500 3.500 7 8l4.500 4.500M4 3.500v9" })],
  next: () => [s("path", { d: "M4.500 3.500 9 8l-4.500 4.500M12 3.500v9" })],
  loop: () => [s("path", { d: "M3 9.500V7a2.500 2.500 0 0 1 2.500-2.500H13M10.500 2 13 4.500 10.500 7M13 6.500V9a2.500 2.500 0 0 1-2.500 2.500H3M5.500 14 3 11.500 5.500 9" })],
  light: () => [s("circle", { cx: 8, cy: 8, r: 3 }), s("path", { d: "M8 1.500v1M8 13.500v1M1.500 8h1M13.500 8h1M3.400 3.400l.7.7M11.900 11.900l.7.7M12.600 3.400l-.7.7M4.100 11.900l-.7.7" })],
  dark: () => [s("path", { d: "M13 9.700A5.500 5.500 0 0 1 6.300 3 5.500 5.500 0 1 0 13 9.700z" })],
  keys: () => [s("rect", { x: 1.5, y: 4, width: 13, height: 8.5, rx: 1.5 }), s("path", { d: "M4 6.800h.01M6.700 6.800h.01M9.300 6.800h.01M12 6.800h.01M5 9.800h6" })],
};
export const icon = (name) => s("svg", { viewBox: "0 0 16 16", "aria-hidden": "true" }, ICONS[name]());

export function button(label, { icon: name, text, ...props } = {}) {
  return h("button", { type: "button", class: name && !text ? "button icon" : "button", title: props.title ?? (text ? null : label),
    "aria-label": text === label ? null : label, ...props }, name && icon(name), text);
}

// One tooltip for the whole page; `rows` are nodes or strings.
let tip;
export function showTip(x, y, ...rows) {
  tip ??= document.body.appendChild(h("div", { class: "tip", role: "status" }));
  tip.hidden = false;
  tip.replaceChildren(...rows.filter(Boolean).map((r) => h("div", null, r)));
  const { width, height } = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(6, Math.min(innerWidth - width - 6, x - width / 2))}px`;
  tip.style.top = `${y - height - 12 < 6 ? y + 16 : y - height - 12}px`;
}
export const hideTip = () => { if (tip) tip.hidden = true; };

export const themeColours = () => {
  const css = getComputedStyle(document.documentElement);
  return Object.fromEntries(["ink", "ink-2", "ink-3", "line", "line-strong", "panel", "raised", "stage", "stage-line", "red", "by-plate", "by-shaft", "by-hands"]
    .map((n) => [n.replace(/-(\w)/g, (_, c) => c.toUpperCase()), css.getPropertyValue(`--${n}`).trim()]));
};
