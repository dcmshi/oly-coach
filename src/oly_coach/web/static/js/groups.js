// Sorting clips into groups. Structure is optional: a clip belongs to the session it was given, else to the day its
// folder names, else to the date it was recorded. So a folder of training days, a pile of phone videos, and both
// at once all come out as something one can read.

import { LIFTS, sentence, tidy } from "./labels.js";

export const liftName = (key) => LIFTS[key] ?? tidy(key);
export const inside = (folder, scope) => !scope || folder === scope || folder.startsWith(`${scope}/`);
const parts = (folder) => (!folder || folder === "." ? [] : folder.split("/").map(sentence));
export const dayName = (folder) => parts(folder).at(-1) ?? "";
const fold = (t) => t.trim().toLowerCase();

const dates = { short: { day: "numeric", month: "short" }, plain: { day: "numeric", month: "short", year: "numeric" }, long: { weekday: "long", day: "numeric", month: "long", year: "numeric" } };
// A day is a day wherever it is read: noon keeps it from slipping to the one before.
export const dateText = (iso, how = "plain") => (iso ? new Date(`${iso}T12:00`).toLocaleDateString(undefined, dates[how]) : "");

// What each clip's session is called. A session typed by hand that names a folder's day is that day.
export function sessions(clips) {
  const byDay = new Map();
  for (const { folder } of clips) {
    const day = dayName(folder);
    if (day) byDay.set(fold(day), (byDay.get(fold(day)) ?? new Set()).add(folder));
  }
  const whole = (folder) => parts(folder).join(", ");
  const label = (folder) => (byDay.get(fold(dayName(folder))).size > 1 ? whole(folder) : dayName(folder));
  const folders = new Map([...byDay.values()].flatMap((s) => [...s]).flatMap((f) => [[fold(label(f)), f], [fold(whole(f)), f]]));
  return {
    names: [...new Set([...clips.map((c) => c.session).filter(Boolean), ...[...byDay.values()].flatMap((s) => [...s]).map(label)])],
    of(clip) {
      if (clip.session) {
        const folder = folders.get(fold(clip.session));
        return folder ? { key: `/${folder}`, title: dayName(folder), under: parts(folder).slice(0, -1).join(", ") } : { key: `s:${fold(clip.session)}`, title: clip.session, under: "" };
      }
      return dayName(clip.folder) && !clip.no_session ? { key: `/${clip.folder}`, title: dayName(clip.folder), under: parts(clip.folder).slice(0, -1).join(", ") } : null;
    },
  };
}

function byDate(clip) {
  return clip.date ? { key: `d:${clip.date}`, title: dateText(clip.date, "long"), under: "", dated: true } : { key: "none", title: "No date", under: "" };
}

// In the order they were lifted: by the time of recording if every video has one, else as far as the names tell.
export function inOrder(sets) {
  if (sets.every((c) => c.when && c.date_from === "recorded")) return [...sets].sort((a, b) => a.when - b.when);
  const numbers = sets.map((c) => c.set);
  const restart = new Set(numbers).size < numbers.length || numbers.includes(null);
  return sets.map((c, i) => [c, i]).sort(([a, i], [b, j]) =>
    (restart ? (a.load_kg ?? 0) - (b.load_kg ?? 0) : 0) || (a.set ?? 0) - (b.set ?? 0) || i - j).map(([c]) => c);
}

function rows(clips) {
  const found = new Map();
  for (const c of clips) {
    const name = c.exercise || liftName(c.lift);
    if (!found.has(fold(name))) found.set(fold(name), { name: sentence(name), sets: [] });
    found.get(fold(name)).sets.push(c);
  }
  const first = (sets) => Math.min(...sets.map((c) => c.when ?? Infinity));
  return [...found.values()].map((r) => ({ ...r, sets: inOrder(r.sets) })).sort((a, b) => (first(a.sets) - first(b.sets)) || 0);
}

export const GROUPINGS = [["session", "Session"], ["date", "Date"], ["lift", "Lift"], ["tag", "Tag"]];

// Groups of clips and, with them, of clips that have no results yet. `by` is one of GROUPINGS.
export function group(clips, by = "session", { missing = [], newest = true, known = sessions([...clips, ...missing]) } = {}) {
  const found = new Map();
  const put = (item, list) => {
    const places = by === "tag" ? (item.tags?.length ? item.tags.map((t) => ({ key: `t:${fold(t)}`, title: t, under: "" })) : [{ key: "none", title: "No tag", under: "" }])
      : by === "lift" ? [list === "missing" ? { key: "none", title: "No results yet", under: "" } : { key: item.lift, title: liftName(item.lift), under: "" }]
        : [(by === "session" && known.of(item)) || byDate(item)];
    for (const p of places) {
      if (!found.has(p.key)) found.set(p.key, { ...p, clips: [], missing: [] });
      found.get(p.key)[list].push(item);
    }
  };
  clips.forEach((c) => put(c, "clips"));
  missing.forEach((m) => put(m, "missing"));
  const out = [...found.values()].map((g) => {
    const all = [...g.clips, ...g.missing], days = [...new Set(all.map((c) => c.date).filter(Boolean))].sort();
    return { ...g, rows: rows(g.clips), time: Math.max(...all.map((c) => c.when ?? 0)), days, guessed: all.some((c) => c.date_from === "file") };
  });
  const order = Object.keys(LIFTS);
  const compare = by === "lift" ? (a, b) => order.indexOf(a.key) - order.indexOf(b.key) : by === "tag" ? (a, b) => a.title.localeCompare(b.title) : (a, b) => (newest ? b.time - a.time : a.time - b.time) || 0;
  return out.sort((a, b) => (a.key === "none") - (b.key === "none") || compare(a, b));
}

// "23 Sep 2025", or "23 Sep to 6 Oct 2025"
export function span(days) {
  if (!days.length) return "";
  return days.length === 1 ? dateText(days[0]) : `${dateText(days[0], days[0].slice(0, 4) === days.at(-1).slice(0, 4) ? "short" : "plain")} to ${dateText(days.at(-1))}`;
}
