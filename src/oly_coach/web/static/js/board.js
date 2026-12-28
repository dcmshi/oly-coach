// The sessions page: a result sheet with a tile per set and a light per rep.

import { labelClip, loadInputs, loadValue, onAbout, parseTags, renameTag, save, suggest } from "./about.js";
import { overview } from "./api.js";
import { button, h, hideTip, icon, showTip } from "./dom.js";
import { GROUPINGS, dateText, group, inside, liftName, sessions, span } from "./groups.js";
import { LIFT_ORDER, flag, plural, sentence } from "./labels.js";
import { boardLink, pageBar, show } from "./main.js";
import { active, openAnalyse, queue } from "./newclip.js";
import { notice } from "./notice.js";
import { trend } from "./trend.js";

export const clipLink = (id, rep) => `#/clip?${new URLSearchParams(rep ? { id, rep } : { id })}`;

export function light(rep) {
  return h("span", { class: `light ${rep.failed ? "failed" : rep.worst || (rep.unjudged ? "unjudged" : "")}` });
}
const repWords = (rep) => (rep.failed ? "failed attempt" : rep.flags.length ? rep.flags.map(([code]) => flag(code).toLowerCase()).join(", ") : "no flags");

// ------------------------------------------------------------------- choosing several

const chosen = new Set(); // clip ids; kept while the page is redrawn after a change
let choosing = false;

function chooser(clips) {
  const here = clips.filter((c) => chosen.has(c.id));
  const tag = h("input", { class: "input", list: "known-tags", maxlength: "160", placeholder: "Tag", "aria-label": "Tag for the clips chosen" });
  const session = h("input", { class: "input", list: "known-sessions", maxlength: "80", placeholder: "Session", "aria-label": "Session for the clips chosen" });
  const [amount, unit] = loadInputs("");
  amount.placeholder = "Load";
  amount.setAttribute("aria-label", "Load for the clips chosen");
  const date = h("input", { class: "input", type: "date", min: "1970-01-01", max: "2100-12-31", "aria-label": "Date for the clips chosen" });
  const both = () => { // whichever of the two is filled in, as one change
    const load = loadValue(amount, unit), set = { ...(load ? { load } : {}), ...(date.value ? { date: date.value } : {}) };
    const words = [load ? `load ${load.value} ${load.unit}` : "", date.value ? `dated ${dateText(date.value)}` : ""].filter(Boolean).join(", ");
    if (words) run({ set }, `${n}: ${words}`);
  };
  const run = (change, words) => save([...chosen].map((id) => ({ id, change })), words).catch((e) => notice(e.message));
  const common = here.length ? here.map((c) => c.tags).reduce((a, b) => a.filter((t) => b.includes(t))) : [];
  const n = plural(here.length, "clip");
  return h("section", { class: "chooser", "aria-label": "Change the clips chosen" },
    h("b", null, here.length ? `${n} chosen` : "Choose clips by pressing them"),
    here.length ? [
      h("form", { onsubmit: (e) => { e.preventDefault(); const tags = parseTags(tag.value); if (tags.length) run({ add_tags: tags }, `Tagged ${n} “${tags.join("”, “")}”`); } }, tag, h("button", { class: "button" }, "Add tag")),
      h("form", { onsubmit: (e) => { e.preventDefault(); const s = session.value.trim(); if (s) run({ set: { session: s } }, `${n} put in session ${s}`); } }, session, h("button", { class: "button" }, "Set session")),
      h("form", { onsubmit: (e) => { e.preventDefault(); both(); } }, amount, unit, date, h("button", { class: "button", title: "Gives the clips the load, the date, or both: whichever is filled in" }, "Set load, date")),
      common.length ? h("span", { class: "common" }, common.map((t) => button(`Remove the tag ${t} from ${n}`, { text: [t, " ×"], class: "tag", title: "Remove from these clips", onclick: () => run({ remove_tags: [t] }, `Tag “${t}” removed from ${n}`) }))) : null,
    ] : null,
    h("span", { class: "gap" }),
    here.length ? button("Choose none", { text: "Choose none", onclick: () => { chosen.clear(); show(); } }) : null,
    button("Done choosing", { text: "Done", class: "button main", onclick: () => { choosing = false; chosen.clear(); show(); } }));
}

// ------------------------------------------------------------------------------ tiles

function tile(clip, position, fastest, by) {
  const [amount, unit] = clip.load ? clip.load.split(" ") : [];
  const done = clip.reps.filter((r) => !r.failed);
  const best = clip.unreliable ? 0 : Math.max(0, ...clip.reps.map((r) => r.speed ?? 0));
  const raised = clip.reps.flatMap((r) => r.flags).sort((a, b) => (b[1] === "fault") - (a[1] === "fault"));
  const flags = [...new Set(raised.map(([code]) => code))];
  // What to call a clip without a load: its set, else the time it was filmed, which is how one looks for it.
  const setName = clip.set ? `Set ${clip.set}` : "";
  const across = by === "lift" || by === "tag";
  const day = across ? dateText(clip.date, "short") : "", bare = !clip.labelled && !amount;
  const side = bare ? "" : across ? day : amount ? setName : "";
  const big = amount ? [amount, h("small", null, unit)] : [setName || clip.time || `Clip ${position + 1}`, bare && day ? h("small", null, day) : null];
  const name = [clip.load, setName].filter(Boolean).join(", ") || (clip.time ? `filmed at ${clip.time}` : `clip ${position + 1}`);
  const spoken = [name, `${plural(done.length, "rep")} completed`, clip.reps.length - done.length ? `${clip.reps.length - done.length} failed` : "",
    best ? `peak speed ${best.toFixed(2)} metres per second` : "", flags.length ? `flags: ${flags.map(flag).join(", ")}` : "",
    clip.unreliable ? "numbers unreliable" : "", clip.tags.length ? `tags: ${clip.tags.join(", ")}` : ""].filter(Boolean).join(", ");
  const node = h("a", { class: `set${clip.reps.length && !done.length ? " missed" : ""}${clip.unreliable ? " unreliable" : ""}`, href: clipLink(clip.id),
    ...(choosing ? { role: "checkbox", "aria-checked": String(chosen.has(clip.id)) } : {}), "aria-label": spoken },
  h("div", { class: "set-top" },
    h("span", { class: `set-load${amount ? "" : " plain"}` }, big),
    choosing ? h("span", { class: "tick" }) : h("span", { class: "set-side" }, side)),
  clip.reps.length
    ? h("ol", { class: "set-reps", "aria-hidden": "true" }, clip.reps.map((r) =>
      h("li", { class: r.failed ? "failed" : null }, h("i", { style: { height: `${r.speed && fastest ? Math.max(3, 30 * r.speed / fastest) : 3}px` } }), light({ ...r, unjudged: clip.unreliable }))))
    : h("p", { class: "set-none" }, "No rep found"),
  h("div", { class: "set-foot", "aria-hidden": "true" },
    h("span", { class: "speed" }, best ? best.toFixed(2) : ""),
    h("span", { class: `flag${clip.unreliable || raised[0]?.[1] === "fault" ? " fault" : ""}` }, h("span", null, clip.unreliable ? "Unreliable" : flags.length ? flag(flags[0]) : ""), !clip.unreliable && flags.length > 1 ? h("small", null, `+${flags.length - 1}`) : null)),
  clip.tags.length ? h("p", { class: "set-tags", "aria-hidden": "true" }, clip.tags.map((t) => h("span", { class: "tag" }, t))) : null);
  const tell = () => {
    const box = node.getBoundingClientRect();
    showTip(box.left + box.width / 2, box.top, h("b", null, clip.name), clip.date ? `${dateText(clip.date)}${clip.time ? `, ${clip.time}` : ""}` : "",
      ...clip.unreliable ? ["The bar was hardly seen, so the reps were not judged."] : clip.reps.map((r) => `Rep ${r.index}: ${r.speed ? `${r.speed.toFixed(2)} m/s, ` : ""}${repWords(r)}`),
      clip.lift !== clip.analysed_as ? `Analysed as a ${liftName(clip.analysed_as).toLowerCase()}` : "",
      clip.review?.length ? `Vision check: ${clip.review.join("; ")}` : "", clip.notes_typed, clip.video ? "" : "Video not found");
  };
  if (choosing) {
    node.addEventListener("click", (e) => { e.preventDefault(); toggle([clip.id]); });
    node.addEventListener("keydown", (e) => { if (e.key === " ") { e.preventDefault(); toggle([clip.id]); } });
  } else {
    node.addEventListener("mouseenter", tell);
    node.addEventListener("focus", () => node.matches(":focus-visible") && tell());
    node.addEventListener("mouseleave", hideTip);
    node.addEventListener("blur", hideTip);
  }
  return h("li", { class: bare ? "one-off" : null }, node,
    choosing ? null : h("button", { type: "button", class: "label-it", "aria-label": `Edit what is said about ${clip.name}`, title: "Exercise, load, tags and more", onclick: () => { hideTip(); labelClip(clip); } }, icon("pen")));
}
function toggle(ids, on = !ids.every((id) => chosen.has(id))) {
  for (const id of ids) if (on) chosen.add(id); else chosen.delete(id);
  show();
}

function row({ name, sets }, by, under) {
  const speeds = sets.flatMap((c) => c.reps.map((r) => r.speed ?? 0));
  const loads = sets.filter((c) => c.load_kg).sort((a, b) => a.load_kg - b.load_kg);
  const [low, high] = [loads[0]?.load, loads.at(-1)?.load];
  const as = [...new Set(sets.map((c) => c.lift))].map(liftName).join(", ").toLowerCase();
  const range = !low ? "" : low === high ? low : `${low.split(" ")[1] === high.split(" ")[1] ? low.split(" ")[0] : low} to ${high}`;
  return h("div", { class: "lift-row" },
    h("div", { class: "lift-name" }, name === under ? null : h("h3", null, name),
      h("p", null, plural(sets.length, sets.every((c) => c.labelled) ? "set" : "clip"), range ? `, ${range}` : ""),
      as === name.toLowerCase() ? null : h("p", null, `Read as ${as}`),
      sets.some((c) => c.lift_from && !c.exercise) ? h("p", null, "Recognised from the movement") : null,
      !choosing && sets.length > 1 && sets.every((c) => !c.labelled) ? h("p", null, h("button", { type: "button", class: "link", onclick: () => { choosing = true; chosen.clear(); toggle(sets.map((c) => c.id), true); } }, "Label them together")) : null),
    h("ol", { class: "sets" }, sets.map((c, i) => tile(c, i, Math.max(...speeds), by))));
}

function without(missing) {
  if (!missing.length) return null;
  const only = missing.every((m) => m.why === missing[0].why) ? missing[0].why : "";
  const waiting = missing.filter((m) => m.video && m.kind !== "skipped");
  return h("div", { class: "without" },
    h("details", null,
      h("summary", null, `${plural(missing.length, "clip")} without results${only ? `: ${only}` : ""}`),
      h("ul", null, missing.map((m) => h("li", null, h("span", null, m.name, only ? null : h("small", null, `, ${m.why}`)),
        m.video && button(`Analyse ${m.name}`, { text: "Analyse", title: null, onclick: () => openAnalyse({ clips: [m] }) }))))),
    waiting.length ? button("Analyse the clips that have no results", { text: waiting.length === 1 ? "Analyse it" : `Analyse ${waiting.length} clips`, title: null, onclick: () => openAnalyse({ clips: waiting }) }) : null);
}

const key = () => h("div", { class: "key", "aria-label": "How to read the tiles" },
  h("span", null, h("i", { class: "speed" }), "Peak bar speed of each rep, and the best of them in m/s"),
  h("span", null, h("span", { class: "light" }), "Nothing flagged"),
  h("span", null, h("span", { class: "light warn" }), "Warning"),
  h("span", null, h("span", { class: "light fault" }), "Fault"),
  h("span", null, h("span", { class: "light failed" }), "Failed attempt"));

// ------------------------------------------------------------------------------- page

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
  suggest(clips);
  const lift = clips.some((c) => c.lift === query.get("lift")) ? query.get("lift") : "";
  const folders = scopes(clips);
  const scope = folders.some(([k]) => k === query.get("in")) ? query.get("in") : "";
  const tags = [...new Map(clips.flatMap((c) => c.tags).map((t) => [t.toLowerCase(), t])).values()].sort((a, b) => a.localeCompare(b));
  const tagged = (c, t) => c.tags.some((x) => x.toLowerCase() === t.toLowerCase());
  const tag = tags.find((t) => t.toLowerCase() === (query.get("tag") ?? "").toLowerCase()) ?? "";
  const by = GROUPINGS.some(([k]) => k === query.get("by")) ? query.get("by") : "session";
  const newest = query.get("order") !== "oldest";
  const go = (changes) => {
    const next = new URLSearchParams(query);
    for (const [k, v] of Object.entries(changes)) if (v) next.set(k, v); else next.delete(k);
    location.hash = boardLink(next.toString());
  };

  const scoped = clips.filter((c) => inside(c.folder, scope) && (!tag || tagged(c, tag)));
  const shown = scoped.filter((c) => !lift || c.lift === lift);
  const reps = shown.flatMap((c) => c.reps);
  const failed = reps.filter((r) => r.failed).length;
  const known = sessions([...clips, ...missing]);
  const left = lift || tag ? [] : missing.filter((m) => inside(m.folder, scope));
  const groups = group(shown, by, { missing: left, newest, known });
  const present = [...LIFT_ORDER, ...new Set(clips.map((c) => c.lift).filter((l) => !LIFT_ORDER.includes(l)))].filter((l) => clips.some((c) => c.lift === l));

  const pickFrom = (label, value, options, act) => h("label", null, label, h("select", { class: "select", onchange: (e) => act(e.target.value) },
    options.map(([k, name]) => h("option", { value: k, selected: k === value }, name))));
  const filters = h("div", { class: "filters" },
    h("div", { class: "lifts", role: "group", "aria-label": "Lift" }, [["", "All lifts"], ...present.map((l) => [l, liftName(l)])].map(([k, name]) => {
      const n = scoped.filter((c) => !k || c.lift === k).length;
      return button(name, { text: [name, " ", h("span", { class: "count" }, String(n))], "aria-pressed": String(k === lift), title: null, disabled: !n && k !== lift,
        "aria-label": `${name}, ${plural(n, "clip")}`, onclick: () => go({ lift: k, metric: "" }) });
    })),
    h("div", { class: "sorting" },
      pickFrom("Group by", by, GROUPINGS.map(([k, name]) => [k, name.toLowerCase()]), (v) => go({ by: v === "session" ? "" : v })),
      by === "session" || by === "date" ? pickFrom("Order", newest ? "" : "oldest", [["", "newest first"], ["oldest", "oldest first"]], (v) => go({ order: v })) : null,
      folders.length > 1 ? pickFrom("Show", scope, [["", "every folder"], ...folders.map(([k, [depth, name]]) => [k, "\u00a0".repeat(depth * 3) + name])], (v) => go({ in: v })) : null,
      button("Choose several clips", { text: "Choose clips", "aria-pressed": String(choosing), title: "Tag several clips, give them a load or a date, or put them in a session", onclick: () => { choosing = !choosing; chosen.clear(); show(); } })),
    tags.length ? h("div", { class: "tag-filter", role: "group", "aria-label": "Tag" }, h("span", null, "Tags"), tags.map((t) =>
      button(t, { text: t, class: "tag", title: null, "aria-pressed": String(t === tag), onclick: () => go({ tag: t === tag ? "" : t }) })),
    tag ? h("button", { type: "button", class: "link", onclick: () => renameTag(tag, clips, (to) => go({ tag: to })) }, `Rename “${tag}”`) : null) : null);

  const jobs = queue();
  const count = by === "session" ? "session" : "date";
  const over = group(shown, count, { known }).length;
  const bar = pageBar(h("span", { class: "gap" }), button("Analyse a video", { icon: "add", text: "Analyse a video", class: "button main", title: null, onclick: () => openAnalyse() }));
  const nodes = [bar, h("main", { class: `board${choosing ? " choosing" : ""}` },
    h("div", { class: "board-head" },
      h("h1", null, sentence(data.title)),
      clips.length ? h("p", null, `${plural(shown.length, "clip")} over ${count === "session" ? plural(over, "session") : plural(over, "day")}, `,
        `${plural(reps.length - failed, "rep")} completed`, failed ? `, ${plural(failed, "failed attempt")}.` : ".") : null),
    jobs.node,
    clips.length ? filters : active().length ? null : h("div", { class: "first" }, h("h2", null, "Nothing here has been analysed yet"),
      h("p", null, "Drop a video anywhere on this page, or choose one. Any name will do: you can say what it shows before or after."),
      h("p", null, button("Choose a video to analyse", { text: "Choose a video", class: "button main", onclick: () => openAnalyse() }))),
    clips.length ? key() : null,
    lift && shown.length ? trend(liftName(lift), group(shown, "session", { newest: false, known }), query.get("metric"), (metric) => go({ metric })) : null,
    shown.length || !clips.length ? null : h("p", { class: "nothing" }, "No clips match. ", h("a", { href: boardLink() }, "Show all of them")),
    groups.map((g) => h("section", { class: "day" },
      h("h2", null, g.title, h("small", null, [g.under, g.dated || by === "tag" ? "" : span(g.days), g.guessed && g.dated ? "by the files' own dates" : ""].filter(Boolean).join(", "))),
      choosing && g.clips.length ? button("Choose all of these", { text: g.clips.every((c) => chosen.has(c.id)) ? "Choose none of these" : "Choose all of these", title: null, class: "button all", onclick: () => toggle(g.clips.map((c) => c.id)) }) : null,
      g.rows.map((r) => row(r, by, g.title)), without(g.missing))),
    choosing ? chooser(clips) : null)];

  const address = location.hash;
  const redraw = onAbout(() => show());
  return { title: `${sentence(data.title)} | oly-coach`, nodes, scroll: lastScroll.address === address ? lastScroll.at : 0,
    leave: () => { jobs.leave(); redraw(); lastScroll = { at: scrollY, address }; hideTip(); } };
}
export const stopChoosing = () => { choosing = false; chosen.clear(); };
