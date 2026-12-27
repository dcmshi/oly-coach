// One lift's metric over the sets shown: a column per set, a dot per rep, a bar at the set's median.

import { clipLink, dayName, median } from "./board.js";
import { h, hideTip, s, showTip } from "./dom.js";
import { METRIC_ORDER, SPEED_KEYS, flag, metric, value } from "./labels.js";

export function ticks(low, high, about = 4) {
  const rough = (high - low) / about || 1;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((v) => v >= rough);
  const out = [];
  for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + 1e-9 * step; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  return out;
}

const HEIGHT = 190, TOP = 10, LEFT = 46, GAP = 18;

function draw(width, groups, m) {
  const sets = groups.flatMap((g) => g.sets);
  const values = sets.flatMap((c) => c.reps.map((r) => r.metrics[m.key]).filter((v) => v !== undefined && v !== null)).map((v) => v * m.scale);
  if (!values.length) return h("p", { class: "quiet" }, "None of these sets has this measurement.");
  let [low, high] = [Math.min(...values), Math.max(...values)];
  const pad = (high - low) * 0.12 || Math.abs(high) * 0.1 || 1;
  [low, high] = [low - pad, high + pad];
  const y = (v) => TOP + (high - v) / (high - low) * (HEIGHT - TOP);
  const wide = Math.min(76, (width - LEFT - GAP * (groups.length - 1)) / sets.length);
  const marks = ticks(low, high);
  const decimals = Math.max(0, -Math.floor(Math.log10((marks[1] ?? 1) - (marks[0] ?? 0)) + 1e-9));

  const svg = s("svg", { viewBox: `0 0 ${width} ${HEIGHT + 66}`, height: HEIGHT + 66, role: "group", "aria-label": `${m.label} by set` });
  for (const v of marks) {
    svg.append(s("line", { class: "grid", x1: LEFT, x2: width, y1: y(v), y2: y(v) }),
      s("text", { x: LEFT - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(decimals)));
  }
  let x = LEFT, day = null;
  for (const group of groups) {
    const x0 = x;
    const every = Math.ceil(30 / wide); // when columns are narrow, only every so many loads are written out
    group.sets.forEach((c, i) => {
      const middle = x + wide / 2, step = Math.min(11, (wide - 12) / Math.max(1, c.reps.length - 1));
      const got = c.reps.filter((r) => r.metrics[m.key] !== undefined && r.metrics[m.key] !== null);
      const column = s("a", { class: "column", href: clipLink(c.id), "aria-label": `${c.name}: ${got.map((r) => value(m, r.metrics[m.key], true)).join(", ") || "not measured"}` },
        s("rect", { class: "hit", x: x + 1, y: TOP, width: wide - 2, height: HEIGHT - TOP + 22, rx: 2 }));
      if (got.length > 1) {
        const mid = y(median(got.map((r) => r.metrics[m.key] * m.scale)));
        const half = Math.min(wide / 2 - 3, 22);
        column.append(s("line", { class: "middle", x1: middle - half, x2: middle + half, y1: mid, y2: mid }));
      }
      c.reps.forEach((r, k) => {
        const v = r.metrics[m.key];
        if (v === undefined || v === null) return;
        const cx = middle + (k - (c.reps.length - 1) / 2) * step, cy = y(v * m.scale);
        column.append(r.failed
          ? s("path", { class: "cross", d: `M${cx - 4} ${cy - 4}l8 8M${cx + 4} ${cy - 4}l-8 8` })
          : s("circle", { class: "dot", cx, cy, r: 4.5 }));
      });
      if (c.load && i % every === 0) column.append(s("text", { class: "load", x: middle, y: HEIGHT + 16, "text-anchor": "middle" }, c.load.split(" ")[0]));
      const tell = () => {
        const box = column.querySelector(".hit").getBoundingClientRect();
        showTip(box.left + box.width / 2, box.top, h("b", null, c.name),
          ...c.reps.map((r) => `Rep ${r.index}: ${value(m, r.metrics[m.key], true)}${r.failed ? ", failed attempt" : r.flags.length ? `, ${r.flags.map(([f]) => flag(f).toLowerCase()).join(", ")}` : ""}`));
      };
      column.addEventListener("mouseenter", tell);
      column.addEventListener("focus", tell);
      column.addEventListener("mouseleave", hideTip);
      column.addEventListener("blur", hideTip);
      svg.append(column);
      x += wide;
    });
    svg.append(s("line", { class: "part", x1: x0 + 2, x2: x - 2, y1: HEIGHT + 25, y2: HEIGHT + 25 }));
    svg.append(s("text", { class: "exercise", x: x0 + 2, y: HEIGHT + 41 }, group.name));
    if (group.folder !== day) svg.append(s("text", { x: x0 + 2, y: HEIGHT + 58 }, dayName(group.folder)));
    day = group.folder;
    x += GAP;
  }
  // Labels under narrow groups are cut to the room there is, once their size is known.
  requestAnimationFrame(() => {
    const names = [...svg.querySelectorAll("text.exercise, text.exercise + text:not(.exercise)")];
    for (const t of names) {
      const same = names.filter((o) => o !== t && o.getAttribute("y") === t.getAttribute("y") && +o.getAttribute("x") > +t.getAttribute("x"));
      const room = Math.min(width, ...same.map((o) => +o.getAttribute("x"))) - t.getAttribute("x") - 8;
      const full = t.textContent;
      for (let n = full.length; n > 1 && t.getComputedTextLength() > room; n--) t.textContent = `${full.slice(0, n - 1).trimEnd()}…`;
      if (t.textContent !== full) t.append(s("title", null, full));
    }
  });
  return svg;
}

function table(groups, m) {
  const most = Math.max(...groups.flatMap((g) => g.sets.map((c) => c.reps.length)));
  return h("table", null,
    h("thead", null, h("tr", null, ["Day", "Set", "Load"].map((t) => h("th", null, t)), Array.from({ length: most }, (_, i) => h("th", null, `Rep ${i + 1}`)))),
    h("tbody", null, groups.flatMap((g) => g.sets.map((c) => h("tr", null, h("td", null, dayName(g.folder)), h("td", null, h("a", { href: clipLink(c.id) }, c.name)),
      h("td", null, c.load || "–"), Array.from({ length: most }, (_, i) => h("td", { class: "num" },
        c.reps[i] ? value(m, c.reps[i].metrics[m.key]) + (c.reps[i].failed ? " (failed)" : "") : "")))))));
}

export function trend(name, days, wanted, choose) {
  const groups = days.flatMap((d) => d.rows.map((r) => ({ folder: d.folder, name: r.name, sets: r.sets })));
  const present = new Set(groups.flatMap((g) => g.sets.flatMap((c) => c.reps.flatMap((r) => Object.keys(r.metrics)))));
  const keys = [...METRIC_ORDER.filter((k) => present.has(k)), ...[...present].filter((k) => !METRIC_ORDER.includes(k))];
  const chosen = keys.includes(wanted) ? wanted : SPEED_KEYS.find((k) => present.has(k)) ?? keys[0];
  if (!chosen) return null;
  const lift = days[0].rows[0].sets[0].lift;
  const m = metric(chosen, lift);
  const plot = h("div");
  let width = 0;
  new ResizeObserver(([e]) => {
    const now = Math.round(e.contentRect.width);
    if (now && now !== width) { width = now; plot.replaceChildren(draw(width, groups, m)); }
  }).observe(plot);
  return h("section", { class: "trend" },
    h("header", null, h("h2", null, `${name}, set by set`),
      h("select", { class: "select", "aria-label": "Measurement", onchange: (e) => choose(e.target.value) },
        keys.map((k) => h("option", { value: k, selected: k === chosen }, metric(k, lift).label))),
      h("p", { class: "about" }, `${m.about ? `${m.about}${m.unit ? `, in ${m.unit}` : ""}. ` : ""}A dot is a rep, the bar is the set's median, the number below is the load. The scale does not start at zero.`)),
    plot,
    h("details", null, h("summary", null, "Show as a table"), h("div", { class: "scroll" }, table(groups, m))));
}
