// What a person says about a clip: exercise, load, set, date, session, tags, notes. Saved as soon as it is typed, and
// the last changes can be taken back, the newest first.

import * as api from "./api.js";
import { button, h } from "./dom.js";
import { dateText, dayName, sessions } from "./groups.js";
import { LIFTS, plural, sentence } from "./labels.js";
import { notice, undoWith } from "./notice.js";

const listeners = new Set();
export function onAbout(fn) { listeners.add(fn); return () => listeners.delete(fn); }

// Suggestions come from what is there already, so that the same thing gets the same name.
const lists = Object.fromEntries(["tags", "sessions", "exercises"].map((k) => [k, h("datalist", { id: `known-${k}` })]));
export function suggest(clips) {
  if (!lists.tags.isConnected) document.body.append(...Object.values(lists));
  const count = new Map();
  for (const t of clips.flatMap((c) => c.tags)) count.set(t, (count.get(t) ?? 0) + 1);
  const fill = (k, values) => lists[k].replaceChildren(...values.map((value) => h("option", { value })));
  fill("tags", [...count].sort((a, b) => b[1] - a[1]).map(([t]) => t));
  fill("sessions", sessions(clips).names);
  fill("exercises", [...new Set([...clips.map((c) => c.exercise).filter(Boolean).map(sentence), ...Object.values(LIFTS)])]);
}

// `clips` are {id, change}; `words` say what was done, for the line that offers to undo it.
export async function save(clips, words) {
  const { clips: now } = await api.change(clips, words);
  tell(now);
  notice(words, undo);
  return now;
}
const tell = (list) => { for (const fn of listeners) fn(list); };

// The server keeps the last changes, each with the words it was told with. A change to many clips is one of them.
export async function undo() {
  try {
    const { clips, note, undo: left } = await api.undo();
    tell(clips);
    notice(note ? `Taken back: ${note}` : "Put back as it was", left ? undo : null, "Undo the one before");
  } catch (e) { notice(`${sentence(e.message)}.`); }
}
undoWith(undo);

const parseTags = (text) => text.split(",").map((t) => t.trim().replace(/^#/, "")).filter(Boolean);
const loadValue = (amount, unit) => (amount.value.trim() === "" ? null : { value: Number(amount.value), unit: unit.value });
export const lastUnit = () => { try { return localStorage.getItem("unit") || "kg"; } catch { return "kg"; } };
const keepUnit = (u) => { try { localStorage.setItem("unit", u); } catch { /* private window */ } };

function loadInputs(load) {
  const [value, unit] = load ? load.split(" ") : ["", lastUnit()];
  const amount = h("input", { type: "number", min: "0.5", max: "1000", step: "any", value, "aria-label": "Load", class: "input short" });
  const units = h("select", { class: "input", "aria-label": "Unit", onchange: (e) => keepUnit(e.target.value) }, ["kg", "lb"].map((u) => h("option", { value: u, selected: u === unit }, u)));
  return [amount, units];
}

// ------------------------------------------------------------------ one field, in place

// Reads as text; pressing it turns it into its input. Enter or leaving it saves, Escape does not.
function field({ name, shown, empty, inputs, read, back }) {
  const node = h("span", { class: `field is-${name}` });
  const rest = (focus = false) => {
    const text = shown();
    const b = h("button", { type: "button", class: text ? "value" : "value unset", "aria-label": text ? `${empty.replace(/^Add (a |an )?/, "Change ")}: ${text.textContent ?? text}` : empty, onclick: edit }, text || empty);
    node.replaceChildren(b);
    if (focus) b.focus();
  };
  function edit() {
    const fields = inputs();
    let over = false;
    const end = async (keep, focus) => {
      if (over) return;
      over = true;
      if (keep && form.checkValidity()) await read(fields).catch((e) => notice(e.message));
      rest(focus);
    };
    const reset = back?.();
    const form = h("form", { onsubmit: (e) => { e.preventDefault(); if (form.reportValidity()) end(true, true); }, onkeydown: (e) => { if (e.key === "Escape") { e.stopPropagation(); end(false, true); } },
      onfocusout: (e) => { if (!form.contains(e.relatedTarget)) end(true, false); } }, fields,
    reset && h("button", { type: "button", class: "back", onclick: async () => { over = true; await reset.act(); rest(true); } }, reset.text));
    node.replaceChildren(form);
    fields[0].focus();
    fields[0].select?.();
  }
  rest();
  return { node, rest };
}

// The fields of one clip, as they stand in its page's head. `now()` gives the clip as it is at the moment.
export function fields(now) {
  const put = (change, words) => save([{ id: now().id, change }], words);
  const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
  const names = (key, text) => () => (key in now().said && now().names[key] ? { text: `Use ${text(now().names[key])}`, act: () => put({ forget: [key] }, "Back to what the file name says") } : null);
  const exercise = field({
    name: "exercise", empty: "Name the exercise", shown: () => (now().exercise ? sentence(now().exercise) : LIFTS[now().lift] ?? now().lift),
    inputs: () => [h("input", { class: "input", list: "known-exercises", maxlength: "80", value: now().exercise ? sentence(now().exercise) : "", placeholder: LIFTS[now().lift] ?? "Exercise", "aria-label": "Exercise" }),
      h("select", { class: "input", "aria-label": "Which lift it is" }, Object.entries(LIFTS).map(([k, t]) => h("option", { value: k, selected: k === now().lift }, t)))],
    read: async ([text, lift]) => {
      const set = {}, forget = [], c = now(), typed = text.value.trim();
      if (typed.toLowerCase() !== (c.exercise || "").toLowerCase()) { if (typed) set.exercise = typed; else forget.push("exercise"); }
      if (lift.value !== c.lift) { if (lift.value === c.analysed_as) forget.push("lift"); else set.lift = lift.value; }
      if (Object.keys(set).length || forget.length) await put({ set, forget }, typed ? `Named ${typed}` : "Exercise changed");
    },
    back: names("exercise", (t) => `“${sentence(t)}”`),
  });
  const load = field({
    name: "load", empty: "Add load", shown: () => now().load, inputs: () => loadInputs(now().load),
    read: async (inputs) => {
      const v = loadValue(...inputs), text = v ? `${v.value} ${v.unit}` : "";
      if (text === now().load) return;
      if (v) await put({ set: { load: v } }, `Load set to ${text}`);
      else await put(now().names.load ? { set: { load: null } } : { forget: ["load"] }, "Load removed");
    },
    back: names("load", (t) => t),
  });
  const set = field({
    name: "set", empty: "Add set", shown: () => (now().set ? `Set ${now().set}` : ""),
    inputs: () => [h("input", { class: "input short", type: "number", min: "1", max: "99", step: "1", value: now().set ?? "", "aria-label": "Set number" })],
    read: async ([n]) => {
      const v = n.value.trim() === "" ? null : Number(n.value);
      if (same(v, now().set)) return;
      if (v) await put({ set: { set: v } }, `Set number ${v}`);
      else await put(now().names.set ? { set: { set: null } } : { forget: ["set"] }, "Set number removed");
    },
    back: names("set", (t) => `set ${t}`),
  });
  const how = () => ({ recorded: now().time ? `, ${now().time}` : "", file: " (the file's own date)" }[now().date_from] ?? "");
  const date = field({
    name: "date", empty: "Add a date", shown: () => (now().date ? `${dateText(now().date)}${how()}` : ""),
    inputs: () => [h("input", { class: "input", type: "date", min: "1970-01-01", max: "2100-12-31", value: now().date ?? "", "aria-label": "Date" })],
    read: async ([d]) => {
      if (d.value === (now().date ?? "")) return;
      if (d.value) await put({ set: { date: d.value } }, `Dated ${dateText(d.value)}`); else await put({ forget: ["date"] }, "Back to the video's own date");
    },
    back: () => ("date" in now().said && now().names.date ? { text: `Use the video's: ${dateText(now().names.date)}`, act: () => put({ forget: ["date"] }, "Back to the video's own date") } : null),
  });
  const session = field({
    name: "session", empty: "Add a session", shown: () => now().session || (now().no_session ? "" : dayName(now().folder)),
    inputs: () => [h("input", { class: "input", list: "known-sessions", maxlength: "80", value: now().session, placeholder: dayName(now().folder) || "Session or group", "aria-label": "Session" })],
    read: async ([t]) => {
      const v = t.value.trim();
      if (v === now().session) return;
      await put(v ? { set: { session: v } } : { forget: ["session"] }, v ? `In session ${v}` : "Session removed");
    },
    back: () => ("session" in now().said && dayName(now().folder) ? { text: `Use the folder's: ${dayName(now().folder)}`, act: () => put({ forget: ["session"] }, "Back to the folder's session") } : null),
  });
  const notes = field({
    name: "notes", empty: "Add a note", shown: () => (now().notes_typed ? h("span", { class: "one-line" }, now().notes_typed) : ""),
    inputs: () => [h("textarea", { class: "input", rows: "4", maxlength: "4000", "aria-label": "Notes", onkeydown: (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) e.target.form.requestSubmit(); } }, now().notes_typed)],
    read: async ([t]) => {
      const v = t.value.trim();
      if (v !== now().notes_typed) await put(v ? { set: { notes: v } } : { forget: ["notes"] }, v ? "Note saved" : "Note removed");
    },
  });
  const all = [exercise, load, set, date, session, notes];
  return { exercise, load, set, date, session, notes, tags: tagField(now, put), refresh() { for (const f of all) if (!f.node.querySelector("form")) f.rest(); this.tags.rest(); } };
}

function tagField(now, put) {
  const node = h("span", { class: "field is-tags" });
  const rest = (typing = false) => {
    if (node.querySelector("form") && !typing) { node.querySelectorAll(".tag").forEach((t) => t.remove()); node.prepend(...chips()); return; }
    const add = h("button", { type: "button", class: "value unset", onclick: () => edit() }, now().tags.length ? "Add tag" : "Add a tag");
    node.replaceChildren(...chips(), add);
  };
  const chips = () => now().tags.map((t) => h("span", { class: "tag" }, t,
    h("button", { type: "button", "aria-label": `Remove the tag ${t}`, title: "Remove", onclick: () => put({ remove_tags: [t] }, `Tag “${t}” removed`).catch((e) => notice(e.message)) }, "×")));
  function edit() {
    const input = h("input", { class: "input", list: "known-tags", maxlength: "160", placeholder: "Tag, or several with commas", "aria-label": "Tags to add" });
    let over = false;
    const end = async (keep, more) => {
      const tags = parseTags(input.value);
      if (over) return;
      over = !more;
      input.value = "";
      if (keep && tags.length) await put({ add_tags: tags }, tags.length === 1 ? `Tagged “${tags[0]}”` : `${tags.length} tags added`).catch((e) => notice(e.message));
      if (!more) { node.querySelector("form")?.remove(); rest(); }
    };
    const form = h("form", { onsubmit: (e) => { e.preventDefault(); end(true, Boolean(input.value.trim())); }, onkeydown: (e) => { if (e.key === "Escape") { e.stopPropagation(); end(false, false); } },
      onfocusout: (e) => { if (!node.contains(e.relatedTarget)) end(true, false); } }, input);
    node.replaceChildren(...chips(), form);
    input.focus();
  }
  rest();
  return { node, rest };
}

// ---------------------------------------------------------- all of them at once, as a form

// For the sessions page and for clips that are still to be analysed. `change()` is null if nothing was altered.
export function form(clip = {}, { several = false, typed = {} } = {}) {
  const c = { exercise: "", lift: "", load: "", set: null, date: "", session: "", tags: [], notes_typed: "", said: {}, names: {}, ...clip };
  const [amount, unit] = loadInputs(c.load);
  const input = (props) => h("input", { class: "input", ...props });
  const el = {
    exercise: input({ list: "known-exercises", maxlength: "80", value: c.exercise ? sentence(c.exercise) : "", placeholder: LIFTS[c.lift] ?? "Such as pause snatch" }),
    set: input({ type: "number", min: "1", max: "99", step: "1", value: c.set ?? "", class: "input short" }),
    date: input({ type: "date", min: "1970-01-01", max: "2100-12-31", value: c.date ?? "" }),
    session: input({ list: "known-sessions", maxlength: "80", value: typed.session ?? c.session, placeholder: dayName(c.folder) || "Optional" }),
    tags: input({ list: "known-tags", maxlength: "400", value: (typed.tags ?? c.tags).join(", "), placeholder: "Separate with commas" }),
    notes: h("textarea", { class: "input", rows: "2", maxlength: "4000" }, c.notes_typed),
  };
  const row = (label, ...of) => h("label", { class: "row" }, h("span", null, label), h("span", null, of));
  const node = h("div", { class: "about-form" }, several ? null : [row("Exercise", el.exercise), h("div", { class: "row pair" }, row("Load", amount, unit), row("Set", el.set))],
    several ? null : row("Date", el.date), row("Session", el.session), row("Tags", el.tags), several ? null : row("Notes", el.notes));
  return {
    node,
    about() { // for a clip that is still to be analysed: only what was typed, not what its name says already
      const { set } = this.change() ?? { set: {} };
      return Object.fromEntries(Object.entries(set).filter(([k, v]) => v !== null && (!several || k === "session" || k === "tags")));
    },
    change() {
      const set = {}, forget = [];
      const text = (k, value, was) => { if (value !== was) { if (value) set[k] = value; else forget.push(k); } };
      text("exercise", el.exercise.value.trim(), c.exercise ? sentence(c.exercise) : "");
      text("session", el.session.value.trim(), c.session);
      text("notes", el.notes.value.trim(), c.notes_typed);
      if (el.date.value !== (c.date ?? "")) { if (el.date.value) set.date = el.date.value; else forget.push("date"); }
      const l = loadValue(amount, unit);
      if ((l ? `${l.value} ${l.unit}` : "") !== c.load) { if (l) set.load = l; else if (c.names.load) set.load = null; else forget.push("load"); }
      const n = el.set.value ? Number(el.set.value) : null;
      if (n !== (c.set ?? null)) { if (n) set.set = n; else if (c.names.set) set.set = null; else forget.push("set"); }
      const tags = parseTags(el.tags.value);
      if (tags.join() !== c.tags.join()) { if (tags.length) set.tags = tags; else forget.push("tags"); }
      return Object.keys(set).length || forget.length ? { set, forget } : null;
    },
  };
}

let dialog;
export function labelClip(clip) {
  dialog ??= document.body.appendChild(h("dialog", { class: "sheet-dialog", "aria-labelledby": "label-title" }));
  const f = form(clip);
  const problem = h("p", { class: "problem", role: "alert", hidden: true });
  dialog.replaceChildren(h("form", { method: "dialog", onsubmit: async (e) => {
    e.preventDefault();
    const change = f.change();
    try {
      if (change) await save([{ id: clip.id, change }], "Details saved");
      dialog.close();
    } catch (err) { problem.textContent = `${sentence(err.message)}.`; problem.hidden = false; }
  } }, h("h2", { id: "label-title" }, "About this clip"), h("p", { class: "quiet" }, clip.name), f.node, problem,
  h("div", { class: "ends" }, h("button", { type: "submit", class: "button main" }, "Save"), button("Cancel", { text: "Cancel", onclick: () => dialog.close() }))));
  dialog.showModal();
}

// One name for a tag on every clip that has it. A name that is in use already takes the clips in.
export function renameTag(tag, clips, then) {
  dialog ??= document.body.appendChild(h("dialog", { class: "sheet-dialog", "aria-labelledby": "label-title" }));
  const same = (a, b) => a.toLowerCase() === b.toLowerCase();
  const n = clips.filter((c) => c.tags.some((t) => same(t, tag))).length;
  const inUse = (name) => clips.flatMap((c) => c.tags).find((t) => same(t, name) && !same(t, tag));
  const name = h("input", { class: "input", list: "known-tags", maxlength: "40", required: true, value: tag, "aria-label": "New name" });
  const merge = h("small", { hidden: true });
  const problem = h("p", { class: "problem", role: "alert", hidden: true });
  name.addEventListener("input", () => {
    const [typed] = parseTags(name.value), other = typed && inUse(typed);
    merge.textContent = other ? `“${other}” is in use already. These clips will have it instead, and none will have it twice.` : "";
    merge.hidden = !other;
  });
  dialog.replaceChildren(h("form", { method: "dialog", onsubmit: async (e) => {
    e.preventDefault();
    const typed = parseTags(name.value);
    try {
      if (typed.length !== 1) throw new Error("a tag is one name, without commas");
      const to = inUse(typed[0]) ?? typed[0];
      if (to !== tag) {
        const words = inUse(to) ? `Tag “${tag}” merged into “${to}”` : `Tag “${tag}” renamed “${to}”`;
        const { clips: now, changed } = await api.renameTag(tag, to, words);
        tell(now);
        notice(`${words} on ${plural(changed, "clip")}`, changed ? undo : null);
      }
      dialog.close();
      then?.(to);
    } catch (err) { problem.textContent = `${sentence(err.message)}.`; problem.hidden = false; }
  } }, h("h2", { id: "label-title" }, "Rename a tag"), h("p", { class: "quiet" }, `“${tag}”, on ${plural(n, "clip")}`),
  h("div", { class: "about-form" }, h("label", { class: "row" }, h("span", null, "New name"), h("span", null, name)), merge), problem,
  h("div", { class: "ends" }, h("button", { type: "submit", class: "button main" }, "Rename"), button("Cancel", { text: "Cancel", onclick: () => dialog.close() }))));
  dialog.showModal();
  name.select();
}
export const count = (n) => plural(n, "clip");
export { loadInputs, loadValue, parseTags };
