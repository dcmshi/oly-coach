// One lift's metric over the sets shown: a column per set, a dot per rep, a bar at the set's median. What is measured
// of a set as a whole has one dot.

import { clipLink } from "./board.js";
import { h, hideTip, s, showTip, ticks } from "./dom.js";
import { dateText } from "./groups.js";
import { FORWARD, METRIC_GROUPS, SET_KEYS, SPEED_KEYS, flag, margins, metric, plural, value } from "./labels.js";

const FORWARD_KEYS = new Set(METRIC_GROUPS.find(([title]) => title === FORWARD)[1]);
const given = (v) => v !== undefined && v !== null;
const lost = (c, key) => FORWARD_KEYS.has(key) && c.forward.quality === "left_out"; // numbers its analysis does not stand behind
// What a clip has of a metric: [{ v, rep }], without `rep` where the number is the set's.
const pointsOf = (c, key) => (SET_KEYS.includes(key) ? [{ v: c.consistency[key] }] : lost(c, key) ? [] : c.reps.map((rep) => ({ v: rep.metrics[key], rep }))).filter((p) => given(p.v));
const median = (v) => { const o = [...v].sort((a, b) => a - b); return o.length % 2 ? o[(o.length - 1) / 2] : (o[o.length / 2 - 1] + o[o.length / 2]) / 2; };

const HEIGHT = 190, TOP = 10, LEFT = 46, GAP = 18;

function draw(width, groups, m) {
  const sets = groups.flatMap((g) => g.sets);
  const mixed = new Set(sets.filter((c) => c.load).map((c) => c.load.split(" ")[1])).size > 1;
  const values = sets.flatMap((c) => pointsOf(c, m.key)).map((p) => p.v * m.scale);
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
    svg.append(s("line", { class: v === 0 ? "grid zero" : "grid", x1: LEFT, x2: width, y1: y(v), y2: y(v) }),
      s("text", { x: LEFT - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(decimals).replace("-", "−")));
  }
  let x = LEFT, day = null;
  for (const group of groups) {
    const x0 = x;
    const every = Math.ceil(30 / wide); // when columns are narrow, only every so many loads are written out
    group.sets.forEach((c, i) => {
      const middle = x + wide / 2, step = Math.min(11, (wide - 12) / Math.max(1, c.reps.length - 1));
      const got = pointsOf(c, m.key);
      const column = s("a", { class: "column", href: clipLink(c.id), "aria-label": `${c.name}: ${got.map((p) => value(m, p.v, true)).join(", ") || "not measured"}` },
        s("rect", { class: "hit", x: x + 1, y: TOP, width: wide - 2, height: HEIGHT - TOP + 22, rx: 2 }));
      if (got.length > 1) {
        const mid = y(median(got.map((p) => p.v * m.scale)));
        const half = Math.min(wide / 2 - 3, 22);
        column.append(s("line", { class: "middle", x1: middle - half, x2: middle + half, y1: mid, y2: mid }));
      }
      got.forEach(({ v, rep }) => {
        const cx = middle + (rep ? c.reps.indexOf(rep) - (c.reps.length - 1) / 2 : 0) * step, cy = y(v * m.scale);
        column.append(rep?.failed
          ? s("path", { class: "cross", d: `M${cx - 4} ${cy - 4}l8 8M${cx + 4} ${cy - 4}l-8 8` })
          : s("circle", { class: "dot", cx, cy, r: 4.5 }));
      });
      if (c.load && i % every === 0) column.append(s("text", { class: "load", x: middle, y: HEIGHT + 16, "text-anchor": "middle" }, mixed ? c.load : c.load.split(" ")[0]));
      const tell = () => {
        const box = column.querySelector(".hit").getBoundingClientRect();
        showTip(box.left + box.width / 2, box.top, h("b", null, c.name), ...SET_KEYS.includes(m.key)
          ? [got.length ? `${m.label} ${value(m, got[0].v, true)}, over ${Math.round(c.consistency.reps)} ${c.consistency.of ?? "reps"}` : "It takes three completed reps, and a camera near enough to side-on"]
          : lost(c, m.key) ? [`Left out: ${c.forward.why}`] : c.reps.map((r) => `Rep ${r.index}: ${value(m, r.metrics[m.key], true)}${r.failed ? ", failed attempt" : r.flags.length ? `, ${r.flags.map(([f]) => flag(f).toLowerCase()).join(", ")}` : ""}`));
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
    if (group.key !== day) svg.append(s("text", { x: x0 + 2, y: HEIGHT + 58 }, group.title));
    day = group.key;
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
  if (SET_KEYS.includes(m.key)) {
    return h("table", null, h("thead", null, h("tr", null, ["Day", "Set", "Load", m.label].map((t) => h("th", null, t)))),
      h("tbody", null, groups.flatMap((g) => g.sets.map((c) => h("tr", null, h("td", null, g.title), h("td", null, h("a", { href: clipLink(c.id) }, c.name)),
        h("td", null, c.load || "–"), h("td", { class: "num" }, value(m, c.consistency[m.key])))))));
  }
  const most = Math.max(...groups.flatMap((g) => g.sets.map((c) => c.reps.length)));
  return h("table", null,
    h("thead", null, h("tr", null, ["Day", "Set", "Load"].map((t) => h("th", null, t)), Array.from({ length: most }, (_, i) => h("th", null, `Rep ${i + 1}`)))),
    h("tbody", null, groups.flatMap((g) => g.sets.map((c) => h("tr", null, h("td", null, g.title), h("td", null, h("a", { href: clipLink(c.id) }, c.name)),
      h("td", null, c.load || "–"), Array.from({ length: most }, (_, i) => h("td", { class: "num" },
        c.reps[i] ? value(m, lost(c, m.key) ? null : c.reps[i].metrics[m.key]) + (c.reps[i].failed ? " (failed)" : "") : "")))))));
}

// What to keep in mind when comparing sets by a number of the bar's path.
function doubt(key, sets) {
  if (SET_KEYS.includes(key)) return " About 1 cm of it is the measurement, and there is no published norm.";
  const near = sets.map((c) => c.forward).filter((f) => f.quality !== "left_out" && given(f.margin_low_m) && given(f.margin_overhead_m));
  if (!FORWARD_KEYS.has(key) || key === "bar_turn_deg" || !near.length) return "";
  const about = margins({ margin_low_m: median(near.map((f) => f.margin_low_m)), margin_overhead_m: median(near.map((f) => f.margin_overhead_m)) });
  return ` From these camera angles it is good to about ${about}, so a smaller difference between sets means little.`;
}

export function trend(name, days, wanted, choose) {
  const groups = days.flatMap((d) => d.rows.map((r) => ({ key: d.key, title: d.dated ? dateText(d.days[0], "short") : d.title, name: r.name, sets: r.sets })));
  const sets = groups.flatMap((g) => g.sets), listed = METRIC_GROUPS.flatMap(([, keys]) => keys);
  const others = [...new Set(sets.flatMap((c) => c.reps.flatMap((r) => Object.keys(r.metrics))))].filter((k) => !listed.includes(k));
  const offered = [...METRIC_GROUPS, ["Other", others]].map(([title, keys]) => [title, keys.filter((k) => sets.some((c) => pointsOf(c, k).length))]).filter(([, keys]) => keys.length);
  const keys = offered.flatMap(([, some]) => some);
  const chosen = keys.includes(wanted) ? wanted : SPEED_KEYS.find((k) => keys.includes(k)) ?? keys[0];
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
        offered.map(([title, some]) => h("optgroup", { label: title }, some.map((k) => h("option", { value: k, selected: k === chosen }, metric(k, lift).label))))),
      h("p", { class: "about" }, `${m.about ? `${m.about}${m.unit ? `, in ${m.unit}` : ""}. ` : ""}${SET_KEYS.includes(chosen) ? "A dot is a set of three reps or more" : "A dot is a rep, the bar is the set's median"}, the number below is the load. The scale does not start at zero.${doubt(chosen, sets)}`)),
    plot,
    h("details", null, h("summary", null, "Show as a table"), h("div", { class: "scroll" }, table(groups, m))));
}
