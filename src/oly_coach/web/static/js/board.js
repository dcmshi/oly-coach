// The overview: a result sheet with a tile per set and a light per rep.

import { overview } from "./api.js";
import { button, h, hideTip, showTip } from "./dom.js";
import { LIFTS, LIFT_ORDER, flag, plural, sentence, tidy } from "./labels.js";
import { boardLink, message, pageBar } from "./main.js";
import { trend } from "./trend.js";

const liftName = (key) => LIFTS[key] ?? tidy(key);
export const clipLink = (id, rep) => `#/clip?${new URLSearchParams(rep ? { id, rep } : { id })}`;
const inside = (folder, scope) => !scope || folder === scope || folder.startsWith(`${scope}/`);
export const median = (v) => { const s = [...v].sort((a, b) => a - b); return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2; };

// In the order they were lifted, as far as names tell: by set number, unless numbers restart at each weight.
function inOrder(sets) {
  const numbers = sets.map((c) => c.set);
  const restart = new Set(numbers).size < numbers.length || numbers.includes(null);
  return sets.map((c, i) => [c, i]).sort(([a, i], [b, j]) =>
    (restart ? (a.load_kg ?? 0) - (b.load_kg ?? 0) : 0) || (a.set ?? 0) - (b.set ?? 0) || i - j).map(([c]) => c);
}

// Days in folder order, each with its exercises, each with its sets.
export function byDay(clips) {
  const days = new Map();
  for (const c of clips) {
    if (!days.has(c.folder)) days.set(c.folder, new Map());
    const rows = days.get(c.folder);
    const name = c.recognised ? c.exercise : liftName(c.lift);
    if (!rows.has(name)) rows.set(name, []);
    rows.get(name).push(c);
  }
  return [...days].map(([folder, rows]) => ({ folder, rows: [...rows].map(([name, sets]) => ({ name: sentence(name), sets: inOrder(sets) })) }));
}

const parts = (folder) => (folder === "." ? [] : folder.split("/").map(sentence));
export const dayName = (folder) => parts(folder).at(-1) ?? "Clips";

export function light(rep) {
  return h("span", { class: `light ${rep.failed ? "failed" : rep.worst || (rep.unjudged ? "unjudged" : "")}` });
}
const repWords = (rep) => (rep.failed ? "failed attempt" : rep.flags.length ? rep.flags.map(([code]) => flag(code).toLowerCase()).join(", ") : "no flags");

function tile(clip, position, fastest) {
  const [amount, unit] = clip.load ? clip.load.split(" ") : [];
  const done = clip.reps.filter((r) => !r.failed);
  const best = clip.unreliable ? 0 : Math.max(0, ...clip.reps.map((r) => r.speed ?? 0));
  const flags = [...new Map(clip.reps.flatMap((r) => r.flags).sort((a, b) => (b[1] === "fault") - (a[1] === "fault")).map((f) => [f[0], f])).keys()];
  const setName = clip.set && clip.recognised ? `Set ${clip.set}` : `Clip ${position + 1}`;
  const spoken = [setName, clip.load || "load not given", `${plural(done.length, "rep")} completed`,
    clip.reps.length - done.length ? `${clip.reps.length - done.length} failed` : "", best ? `peak speed ${best.toFixed(2)} metres per second` : "",
    flags.length ? `flags: ${flags.map(flag).join(", ")}` : "", clip.unreliable ? "numbers unreliable" : ""].filter(Boolean).join(", ");
  const node = h("a", { class: `set${clip.reps.length && !done.length ? " missed" : ""}${clip.unreliable ? " unreliable" : ""}`, href: clipLink(clip.id), "aria-label": spoken },
    h("div", { class: "set-top" },
      amount ? h("span", { class: "set-load" }, amount, h("small", null, unit)) : h("span", { class: "set-load plain" }, setName),
      h("span", { class: "set-side" }, amount ? h("span", null, setName) : null, best ? h("span", { class: "num" }, best.toFixed(2)) : null)),
    clip.reps.length
      ? h("ol", { class: "set-reps", "aria-hidden": "true" }, clip.reps.map((r) =>
        h("li", { class: r.failed ? "failed" : null }, h("i", { style: { height: `${r.speed && fastest ? Math.max(3, 30 * r.speed / fastest) : 3}px` } }), light({ ...r, unjudged: clip.unreliable }))))
      : h("p", { class: "quiet", style: { alignSelf: "end" } }, "No rep found"),
    h("p", { class: "set-foot", "aria-hidden": "true" }, clip.unreliable ? "Unreliable" : flags.length ? flag(flags[0]) + (flags.length > 1 ? `, ${flags.length - 1} more` : "") : ""));
  const tell = () => {
    const box = node.getBoundingClientRect();
    showTip(box.left + box.width / 2, box.top, h("b", null, clip.name), amount || !clip.recognised ? "" : "No load in the file name",
      ...clip.unreliable ? ["The bar was hardly seen, so the reps were not judged."] : clip.reps.map((r) => `Rep ${r.index}: ${r.speed ? `${r.speed.toFixed(2)} m/s, ` : ""}${repWords(r)}`),
      clip.review?.length ? `Vision check: ${clip.review.join("; ")}` : "", clip.video ? "" : "Video not found");
  };
  node.addEventListener("mouseenter", tell);
  node.addEventListener("focus", () => node.matches(":focus-visible") && tell());
  node.addEventListener("mouseleave", hideTip);
  node.addEventListener("blur", hideTip);
  return h("li", null, node);
}

function row({ name, sets }) {
  const speeds = sets.flatMap((c) => c.reps.map((r) => r.speed ?? 0));
  const lifts = [...new Set(sets.map((c) => c.lift))];
  const loads = sets.filter((c) => c.load_kg).sort((a, b) => a.load_kg - b.load_kg);
  const [low, high] = [loads[0]?.load, loads.at(-1)?.load];
  const as = lifts.map(liftName).join(", ");
  return h("div", { class: "lift-row" },
    h("div", { class: "lift-name" }, h("h3", null, name),
      h("p", null, plural(sets.length, "set"), low ? `, ${low === high ? low : `${low.split(" ")[1] === high.split(" ")[1] ? low.split(" ")[0] : low} to ${high}`}` : ""),
      as.toLowerCase() === name.toLowerCase() ? null : h("p", null, `Read as ${as.toLowerCase()}`),
      sets.some((c) => c.lift_from) ? h("p", null, "Lift type recognised from the movement") : null),
    h("ol", { class: "sets" }, sets.map((c, i) => tile(c, i, Math.max(...speeds)))));
}

function without(missing) {
  if (!missing.length) return null;
  const kinds = new Map();
  for (const m of missing) kinds.set(m.why, (kinds.get(m.why) ?? 0) + 1);
  const only = kinds.size === 1 ? missing[0].why : "";
  return h("details", { class: "without" },
    h("summary", null, `${plural(missing.length, "clip")} without results${only ? `: ${only}` : ""}`),
    h("ul", null, missing.map((m) => h("li", null, m.name, only ? null : h("span", null, `, ${m.why}`)))));
}

const key = () => h("div", { class: "key", "aria-label": "How to read the tiles" },
  h("span", null, h("i", { class: "speed" }), "Peak bar speed of a rep; the set's best in m/s"),
  h("span", null, h("span", { class: "light" }), "Nothing flagged"),
  h("span", null, h("span", { class: "light warn" }), "Warning"),
  h("span", null, h("span", { class: "light fault" }), "Fault"),
  h("span", null, h("span", { class: "light failed" }), "Failed attempt"));

function scopes(clips) {
  const seen = new Map();
  for (const { folder } of clips) {
    if (folder === ".") continue;
    const p = folder.split("/");
    p.forEach((name, i) => seen.set(p.slice(0, i + 1).join("/"), [i, sentence(name)]));
  }
  return [...seen];
}

let lastScroll = { at: 0, address: "" };

export async function board(query) {
  const data = await overview(true);
  const { clips, missing } = data;
  if (!clips.length) {
    return { title: data.title, nodes: [pageBar(), message("There are no analysed clips in this folder",
      "Analyse a video, or a folder of them, then reload this page:",
      h("p", null, h("code", null, "oly-coach batch <folder of videos>")),
      missing.length ? `${plural(missing.length, "clip")} here ${missing.length === 1 ? "has" : "have"} no results: ${missing[0].why}.` : null)] };
  }
  const lift = clips.some((c) => c.lift === query.get("lift")) ? query.get("lift") : "";
  const known = scopes(clips);
  const scope = known.some(([k]) => k === query.get("in")) ? query.get("in") : "";
  const go = (changes) => {
    const next = new URLSearchParams(query);
    for (const [k, v] of Object.entries(changes)) if (v) next.set(k, v); else next.delete(k);
    location.hash = boardLink(next.toString());
  };

  const scoped = clips.filter((c) => inside(c.folder, scope));
  const shown = scoped.filter((c) => !lift || c.lift === lift);
  const reps = shown.flatMap((c) => c.reps);
  const failed = reps.filter((r) => r.failed).length;
  const days = byDay(shown);
  const present = [...LIFT_ORDER, ...new Set(clips.map((c) => c.lift).filter((l) => !LIFT_ORDER.includes(l)))].filter((l) => clips.some((c) => c.lift === l));

  const choices = [["", "All lifts"], ...present.map((l) => [l, liftName(l)])];
  const filters = h("div", { class: "filters" },
    h("div", { class: "lifts", role: "group", "aria-label": "Lift" }, choices.map(([k, name]) => {
      const n = scoped.filter((c) => !k || c.lift === k).length;
      return button(name, { text: [name, " ", h("span", { class: "count" }, String(n))], "aria-pressed": String(k === lift), title: null, disabled: !n && k !== lift,
        "aria-label": `${name}, ${plural(n, "clip")}`, onclick: () => go({ lift: k, metric: "" }) });
    })),
    known.length > 1 ? h("label", null, "Show",
      h("select", { class: "select", onchange: (e) => go({ in: e.target.value }) },
        h("option", { value: "" }, "every day"),
        known.map(([k, [depth, name]]) => h("option", { value: k, selected: k === scope }, "\u00a0".repeat(depth * 3) + name)))) : null);

  const inScope = missing.filter((m) => inside(m.folder, scope));
  const folders = new Set(days.map((d) => d.folder));
  const extra = lift ? [] : [...new Set(inScope.map((m) => m.folder))].filter((f) => !folders.has(f)).map((folder) => ({ folder, rows: [] }));
  const nodes = [pageBar(), h("main", { class: "board" },
    h("div", { class: "board-head" },
      h("h1", null, sentence(data.title)),
      h("div", null, h("p", null, plural(shown.length, "clip"), days.some((d) => d.folder !== ".") ? ` from ${plural(days.length, "training day")}: ` : ": ",
        `${plural(reps.length - failed, "rep")} completed`, failed ? `, ${plural(failed, "failed attempt")}.` : "."), key())),
    filters,
    lift && shown.length ? trend(liftName(lift), days, query.get("metric"), (metric) => go({ metric })) : null,
    shown.length ? null : h("p", { class: "quiet" }, "No clips of this lift in the days chosen. Pick another lift, or show every day."),
    [...days, ...extra].map(({ folder, rows }) => h("section", { class: "day" },
      h("h2", null, dayName(folder), parts(folder).length > 1 ? h("small", null, parts(folder).slice(0, -1).join(", ")) : null),
      rows.map(row), lift ? null : without(inScope.filter((m) => m.folder === folder)))))];

  const address = location.hash;
  return { title: `${sentence(data.title)} | oly-coach`, nodes, scroll: lastScroll.address === address ? lastScroll.at : 0,
    leave: () => { lastScroll = { at: scrollY, address }; hideTip(); } };
}
