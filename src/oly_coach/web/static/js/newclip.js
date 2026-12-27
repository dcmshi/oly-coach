// Starting analyses: the dialog, dropping files on the page, and the queue as the server has it.

import { form as detailsForm } from "./about.js";
import * as api from "./api.js";
import { button, h, icon } from "./dom.js";
import { LIFTS, plural, sentence } from "./labels.js";

const STAGES = { pose: "Following the lifter", bar: "Following the bar", gapfill: "Filling plate gaps", body3d: "Fitting the 3D body model", report: "Writing the report" };
const link = (id) => `#/clip?${new URLSearchParams({ id })}`;

// ------------------------------------------------------------------------- the queue

let state = null; // the server's last answer
let timer = null;
const mine = new Set(); // started from this page, so worth opening when they are done
const seen = new Map(); // job id -> state, to notice when one ends
const listeners = new Set();

export const active = () => state?.jobs.filter((j) => j.state === "waiting" || j.state === "running") ?? [];

function take(answer) {
  const first = !state;
  state = answer;
  const ended = [];
  let begun = false;
  for (const j of state.jobs) {
    const before = seen.get(j.id);
    if (!before && !first) begun = true;
    if (before && before !== j.state && !["waiting", "running"].includes(j.state)) ended.push(j);
    seen.set(j.id, j.state);
  }
  for (const fn of listeners) fn(ended, begun);
  clearTimeout(timer);
  if (active().length) timer = setTimeout(refresh, 700);
}
export async function refresh() {
  try { take(await api.jobs()); } catch { clearTimeout(timer); timer = setTimeout(refresh, 5000); }
}
export function onJobs(fn) { listeners.add(fn); return () => listeners.delete(fn); }
export const isMine = (job) => mine.has(job.id);
export const dismissRun = (run) => { // it has been opened: no need to list it any longer
  const job = state?.jobs.find((j) => j.run === run && j.state === "done");
  if (job) api.endJob("dismiss", job.id).then(take, () => {});
};

const share = (job) => (job.total ? job.done / job.total : 0);
function left(job) {
  if (!job.rate || !job.total) return "";
  const s = (job.total - job.done) / job.rate;
  return s < 50 ? ", less than a minute left in this step" : `, about ${plural(Math.round(s / 60) || 1, "minute")} left in this step`;
}
function words(job) {
  if (job.state === "waiting") return "Waiting for the one before it";
  if (job.state === "running") return `${STAGES[job.stages[job.stage]]}${job.total ? `, ${Math.floor(100 * share(job))}%${left(job)}` : ""}`;
  if (job.state === "cancelled") return "Cancelled";
  if (job.state === "failed") return `Failed: ${job.why}`;
  return job.skipped.length ? `Done, but ${job.skipped.map((t) => t.replace(/^3D/, "the 3D").replace(/^plate/, "the plate").replace(" skipped: ", " was left out: ")).join("; ")}` : "Done";
}

const act = (what, job) => api.endJob(what, job.id).then(take, (e) => trouble(e.message));
const again = (job) => api.startJob(job.clip, job.options).then((j) => { mine.add(j.id); return refresh(); }, (e) => trouble(e.message));

function row(job) {
  const running = job.state === "running";
  const text = words(job);
  return h("li", { class: `job ${job.state}`, "data-job": job.id },
    h("h3", null, job.name),
    h("div", { class: "job-how" },
      running && h("div", { class: "steps", role: "progressbar", "aria-label": text, "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.floor(100 * share(job))) },
        job.stages.map((name, i) => h("span", { class: i === job.stage && !job.total ? "busy" : null, title: STAGES[name] },
          h("i", { style: { width: `${i < job.stage ? 100 : i === job.stage ? 100 * share(job) : 0}%` } })))),
      h("p", null, job.state === "failed" && h("span", { class: "light failed" }), text),
      job.log.length ? h("details", null, h("summary", null, "Last lines of its output"), h("pre", null, job.log.join("\n"))) : null),
    h("div", { class: "job-do" },
      job.state === "done" && h("a", { class: "button main", href: link(job.run) }, "Open"),
      (job.state === "failed" || job.state === "cancelled") && button("Try again", { text: "Try again", onclick: () => again(job) }),
      running || job.state === "waiting" ? button("Cancel", { text: "Cancel", onclick: () => act("cancel", job) }) : button("Remove from this list", { text: "Dismiss", title: null, onclick: () => act("dismiss", job) })));
}

// The list on the sessions page. Kept up to date in place, so an open "last lines" stays open.
export function queue() {
  const list = h("ul");
  const node = h("section", { class: "queue", "aria-label": "Analyses" }, h("h2", null, "Being analysed"), list);
  let before = "";
  const show = () => {
    const order = ["running", "waiting"];
    const jobs = [...state?.jobs ?? []].sort((a, b) => (order.indexOf(b.state) >= 0) - (order.indexOf(a.state) >= 0) || a.id - b.id);
    node.hidden = !jobs.length;
    node.firstChild.textContent = active().length ? "Being analysed" : "Analysed just now";
    const now = JSON.stringify(jobs);
    if (now === before) return;
    before = now;
    const open = new Set([...list.querySelectorAll("details[open]")].map((d) => d.closest("li").dataset.job));
    list.replaceChildren(...jobs.map(row));
    for (const li of list.children) if (open.has(li.dataset.job)) li.querySelector("details")?.setAttribute("open", "");
  };
  show();
  return { node, leave: onJobs(show) };
}

// On the other pages, a word in the page bar.
export function pill() {
  const node = h("a", { class: "button pill", href: "#/" });
  const show = () => {
    const running = active().find((j) => j.state === "running"), ended = state?.jobs.filter((j) => mine.has(j.id) && ["done", "failed"].includes(j.state)).at(-1);
    node.hidden = !running && !ended;
    node.classList.toggle("bad", !running && ended?.state === "failed");
    node.href = !running && ended?.state === "done" ? link(ended.run) : "#/";
    node.textContent = running ? `Analysing${running.total ? `, step ${running.stage + 1} of ${running.stages.length}: ${Math.floor(100 * share(running))}%` : ""}`
      : ended?.state === "done" ? `Ready: ${ended.name}` : ended ? "An analysis failed" : "";
  };
  show();
  return { node, leave: onJobs(show) };
}

// ------------------------------------------------------------------------ the dialog

const kept = {
  get: (k) => { try { return localStorage.getItem(k) ?? ""; } catch { return ""; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private window */ } },
};
let picked = []; // {file} from this computer, or {clip, name, kind} from the videos folder
let missing = []; // clips in the videos folder that have no results
let busy = false;
let redo = null; // the clip to analyse once more, when that is what the dialog is for

const problem = h("p", { class: "problem", role: "alert", hidden: true });
function trouble(message) { problem.textContent = message; problem.hidden = !message; if (message && !dialog.open) { fill(); dialog.showModal(); } }

const input = h("input", { type: "file", multiple: true, class: "sr", tabindex: "-1", "aria-hidden": "true", onchange: () => { addFiles(input.files); input.value = ""; } });
const chosen = h("ul", { class: "chosen" });
const waiting = h("div", { class: "waiting" });
const pick = h("div", { class: "pick" }, h("p", null, "Drop videos here, or"), button("Choose videos", { text: "Choose videos", class: "button main", onclick: () => input.click() }));
const lift = h("select", { class: "select", id: "an-lift" });
const height = h("input", { class: "select", id: "an-height", type: "number", inputmode: "decimal", step: "0.1", value: kept.get("height_cm") });
const passes = Object.fromEntries([["body3d", "3D body model", "Joint angles that hold at any camera angle, and a 3D figure. Adds a few minutes per clip.", "tools/body3d/install.py"],
  ["fill_gaps", "Fill plate gaps", "Follows the plates through frames where they were missed. Adds a few minutes per clip.", "tools/gapfill/install.py"]]
  .map(([key, name, about, install]) => {
    const box = h("input", { type: "checkbox", id: `an-${key}` }), note = h("small");
    return [key, { box, note, about, install, node: h("div", { class: "pass" }, box, h("label", { for: `an-${key}` }, h("b", null, name), note)) }];
  }));
const start = h("button", { type: "submit", class: "button main" });
const title = h("h2", { id: "an-title" });
const about = h("div", { class: "what" }); // what the clips show, if one cares to say
let details = null;
const pace = h("p", { class: "quiet" });
const form = h("form", { method: "dialog" },
  title, pick, chosen, waiting, about,
  h("h3", null, "How to analyse it"),
  h("div", { class: "options" },
    h("label", { for: "an-lift" }, "Lift"), lift,
    h("label", { for: "an-height" }, "Height, cm"), h("div", null, height, h("small", null, "Yours, without shoes. Makes distances and speeds more accurate. Remembered in this browser.")),
    h("span", null, "Extra passes"), h("div", null, passes.body3d.node, passes.fill_gaps.node)),
  problem,
  pace,
  h("div", { class: "ends" }, start, button("Close", { text: "Close", onclick: () => dialog.close() })));
const dialog = h("dialog", { class: "sheet-dialog analyse", "aria-labelledby": "an-title" }, form, input);

function fill() {
  const { types, lifts, heights_cm: range, can, closed } = state ?? { types: [], lifts: [], heights_cm: [100, 230], can: {}, closed: "" };
  input.accept = types.join(",");
  height.min = range[0]; height.max = range[1];
  if (!lift.options.length) lift.append(h("option", { value: "" }, "From its name, or worked out"), ...lifts.map((l) => h("option", { value: l }, LIFTS[l] ?? l)));
  for (const [key, p] of Object.entries(passes)) {
    p.box.disabled = !can[key];
    if (!can[key]) p.box.checked = false;
    p.note.replaceChildren(...(can[key] ? [p.about] : ["Not installed. To add it, run ", h("code", null, `python ${p.install}`)]));
  }
  chosen.replaceChildren(...picked.map((p) => h("li", null, h("span", null, p.name),
    p.kind === "skipped" ? h("small", null, "There is no analysis for this exercise. Choose the lift it is closest to.") : null,
    redo ? null : p.sent === undefined ? button(`Leave out ${p.name}`, { text: "Leave out", title: null, onclick: () => { picked = picked.filter((q) => q !== p); fill(); } }) : h("span", { class: "num" }, `${Math.floor(100 * p.sent)}%`))));
  chosen.hidden = !picked.length;
  describe();
  title.textContent = redo ? "Analyse again" : picked.length > 1 ? `Analyse ${picked.length} videos` : "Analyse a video";
  pace.textContent = redo ? "The lifter and the bar were followed last time, so this takes seconds. An extra pass that was not run then adds a few minutes. What you have typed about the clip stays."
    : "Following the lifter and the bar takes about three minutes for a one-minute clip on a fast graphics card, and much longer without one. Clips are analysed one after another, on this computer only.";
  const rest = redo ? [] : missing.filter((m) => m.video && m.kind !== "skipped" && !picked.some((p) => p.run === m.run));
  waiting.hidden = !rest.length || busy;
  waiting.replaceChildren(...(rest.length ? [h("h3", null, "In your videos folder, not analysed"),
    h("ul", null, rest.map((m) => h("li", null, h("button", { type: "button", onclick: () => { picked.push(fromFolder(m)); fill(); } }, icon("add"), h("span", null, m.name, m.folder === "." ? null : h("small", null, m.folder))))))] : []));
  pick.hidden = busy || Boolean(redo);
  start.textContent = busy ? "Copying…" : redo ? "Analyse again" : picked.length > 1 ? `Start ${picked.length} analyses` : "Start analysis";
  start.disabled = busy || !picked.length || Boolean(closed && !redo);
  if (closed && !redo) { problem.textContent = `${closed}.`; problem.hidden = false; }
}

const fromFolder = (m) => ({ name: m.name, clip: m.video, run: m.run, kind: m.kind, was: m });

// The form for what a clip shows: all of it for one clip, for several only what they can share.
function describe() {
  const which = redo || !picked.length ? "" : picked.length > 1 ? "several" : picked[0].name;
  about.hidden = !which;
  if (about.dataset.for === which) return;
  about.dataset.for = which;
  const typed = details?.about() ?? {}; // a session and tags typed already are for the others as well
  if (!which) { if (!busy) details = null; return; }
  const was = which === "several" ? {} : picked[0].was ?? {};
  details = detailsForm(was, { several: which === "several", typed });
  about.replaceChildren(h("h3", null, which === "several" ? "What they have in common" : "What it shows"),
    h("p", { class: "quiet" }, "All optional, and you can change it later. What you leave out is read from the video's name, or worked out."), details.node);
}

async function addFiles(files) {
  const { types, most_bytes: most } = state ?? { types: [], most_bytes: Infinity };
  const wrong = [], fresh = [];
  for (const file of files) {
    if (!types.some((t) => file.name.toLowerCase().endsWith(t))) wrong.push(`${file.name} is not a video this can read (${types.join(", ")}).`);
    else if (file.size > most) wrong.push(`${file.name} is larger than ${Math.round(most / 2 ** 30)} GB. Trim it to the set first.`);
    else if (!picked.some((p) => p.file?.name === file.name && p.file.size === file.size)) fresh.push({ name: file.name, file });
  }
  // What the names say already is filled in, so that one sees it and need not type it.
  await Promise.all(fresh.map(async (p) => { p.was = await api.named(p.name).catch(() => ({})); }));
  picked.push(...fresh);
  trouble("");
  fill();
  if (wrong.length) trouble(wrong.join(" "));
}

export async function openAnalyse({ clips = [], files = [], again: clip = null } = {}) {
  if (busy) { dialog.showModal(); return; }
  if (redo || clip) { // the options of one analysis are not those of the next
    lift.value = "";
    for (const p of Object.values(passes)) p.box.checked = false;
  }
  redo = clip;
  details = null;
  delete about.dataset.for;
  await refresh();
  const all = await api.overview().catch(() => ({ missing: [] }));
  missing = all.missing;
  picked = clip ? [{ name: clip.name, clip: { where: "run", path: clip.id } }] : clips.map(fromFolder);
  trouble("");
  fill();
  if (clip) {
    lift.value = clip.lift;
    if (clip.options.height_cm) height.value = clip.options.height_cm;
    for (const [key, p] of Object.entries(passes)) p.box.checked = clip.options[key] && !p.box.disabled;
  }
  if (!dialog.open) dialog.showModal();
  if (files.length) addFiles(files);
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (busy || !picked.length || !form.reportValidity()) return;
  const cm = height.value.trim();
  kept.set("height_cm", cm);
  const said = redo ? {} : details?.about() ?? {};
  const options = { lift: lift.value || null, height_cm: cm ? Number(cm) : null, body3d: passes.body3d.box.checked, fill_gaps: passes.fill_gaps.box.checked };
  busy = true;
  trouble("");
  try {
    while (picked.length) {
      const p = picked[0];
      if (p.file && !p.clip) { p.sent = 0; fill(); p.clip = await api.upload(p.file, (part) => { p.sent = part; fill(); }); }
      const job = await api.startJob(p.clip, options, said);
      mine.add(job.id);
      picked.shift();
      fill();
    }
    busy = false;
    dialog.close();
    if (!redo && !/^#\/(\?|$)/.test(location.hash) && location.hash) location.hash = "#/"; // where the progress is
  } catch (err) {
    busy = false;
    if (picked[0]) delete picked[0].sent;
    fill();
    trouble(`${sentence(err.message)}.`);
  }
  refresh();
});

// --------------------------------------------------------------------- dropping files

const cover = h("div", { class: "drop-cover", hidden: true }, h("p", null, "Drop the video to analyse it"));
let inside = 0; // dragging over a child fires leave for its parent, so entries are counted
const hasFiles = (e) => e.dataTransfer?.types.includes("Files");
export function install() {
  document.body.append(dialog, cover);
  const cancel = (e) => { if (hasFiles(e)) e.preventDefault(); };
  addEventListener("dragenter", (e) => { if (hasFiles(e)) { cancel(e); inside++; cover.hidden = dialog.open; } });
  addEventListener("dragover", cancel);
  addEventListener("dragleave", (e) => { if (hasFiles(e) && --inside <= 0) { inside = 0; cover.hidden = true; } });
  addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    inside = 0;
    cover.hidden = true;
    if (busy) return;
    if (dialog.open && !redo) addFiles(e.dataTransfer.files); else openAnalyse({ files: [...e.dataTransfer.files] });
  });
  refresh();
}
