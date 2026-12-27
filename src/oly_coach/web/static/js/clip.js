// The clip page: film, 3D, timeline and coaching, all following one player.

import * as api from "./api.js";
import { button, h, icon } from "./dom.js";
import { fields, onAbout, suggest } from "./about.js";
import { clipLink } from "./board.js";
import { group } from "./groups.js";
import { boardLink, pageBar, showHelp } from "./main.js";
import { dismissRun, openAnalyse } from "./newclip.js";
import { Overlay } from "./overlay.js";
import { Player, RATES } from "./player.js";
import { Coach } from "./coach.js";
import { Stage } from "./stage.js";
import { Timeline } from "./timeline.js";

const LAYERS = [["skeleton", "Skeleton"], ["bar", "Bar"], ["barbell", "Barbell line"], ["path", "Bar path"]];

// Which rep a frame belongs to, for the coaching and the charts: from just before one starts until just before the next.
function repsOf(clip, player) {
  const lead = Math.round(0.4 * clip.fps);
  const reps = {
    of(frame) {
      let now = clip.reps[0] ?? null;
      clip.reps.forEach((r, i) => { if (frame >= Math.max(r.start - lead, i ? clip.reps[i - 1].end + 1 : 0)) now = r; });
      return now;
    },
    span: (r) => r && [Math.max(0, r.start - lead), Math.min(player.n - 1, r.end + lead)],
    go(r) {
      if (player.loop) player.setLoop(reps.span(r));
      player.seek(r.start);
    },
    by(d) {
      const i = clip.reps.indexOf(reps.of(player.frame));
      const to = d < 0 && player.frame > clip.reps[i]?.start + clip.fps * 0.5 ? i : i + d; // like a music player: first back to the start
      if (clip.reps[to]) reps.go(clip.reps[to]);
    },
  };
  return reps;
}

// ------------------------------------------------------------------------------ film

// A browser that could not play one phone video will not play the next. Remembered until it is closed.
const copies = {
  needed: () => { try { return sessionStorage.getItem("copies") === "1"; } catch { return false; } },
  need: () => { try { sessionStorage.setItem("copies", "1"); } catch { /* it finds out again each time */ } },
};

class Film {
  constructor(clip, tracks, player, reps) {
    Object.assign(this, { clip, tracks, player, reps, size: null });
    this.screen = h("div", { class: "screen" });
    this.node = h("section", { class: "film", "aria-label": "Video" }, this.screen);
    if (clip.video) this.open(); else this.without("The video of this clip was not found", clip.videos_folder
      ? "It is not in the videos folder the server was given, at least not under the same name."
      : "The run does not say where its video is. Start the server with the folder the videos are in:",
    clip.videos_folder ? null : "oly-coach serve <runs> --videos <folder of videos>");
  }

  // The film starts at once. What the server knows about it, above all the time of every frame, comes a moment
  // later, since it has to look through the file; until then frames are taken to be evenly spaced.
  open() {
    this.say("Opening the video…");
    this.info = { matches: true, frames: null, times: null, size: null };
    this.asked = api.videoInfo(this.clip.id).then((info) => { this.info = info; if (!this.gone) this.lineUp(); }, () => {});
    if (copies.needed()) this.convert(); else this.play(api.videoUrl(this.clip.id), () => { copies.need(); this.convert(); });
  }
  lineUp() {
    if (!this.video || !this.size) return;
    this.size = this.info.size ?? this.size;
    if (this.info.times && this.player.times !== this.info.times) {
      this.player.times = this.info.times;
      if (!this.player.playing) this.player.seek(this.player.frame);
    }
    this.node.querySelector(".mismatch")?.remove();
    if (!this.info.matches) this.screen.after(h("p", { class: "mismatch" }, `This video has ${this.info.frames} frames and the analysis ${this.tracks?.n}, so it may be another file. The drawing may not line up.`));
    this.redraw();
  }

  // The browser cannot decode the original: have the server make a copy it can, and say how far that is.
  async convert() {
    await this.asked;
    let job = await api.startPreview(this.clip.id).catch((e) => ({ state: "failed", why: e.message }));
    while (job.state === "working" && !this.gone) {
      const share = this.info.frames ? Math.min(99, Math.round(100 * job.frames / this.info.frames)) : 0;
      this.say("This browser cannot play the phone's video format.", `Making a copy it can play: ${share}%`);
      await new Promise((r) => { setTimeout(r, 400); });
      job = await api.previewStatus(this.clip.id).catch((e) => ({ state: "failed", why: e.message }));
    }
    if (this.gone) return;
    if (job.state === "ready") this.play(api.previewUrl(this.clip.id), () => this.without("The video could not be played", "Neither the original nor a converted copy plays in this browser."));
    else this.without("The video could not be converted", job.why);
  }

  play(url, failed) {
    const video = h("video", { src: url, muted: true, playsinline: true, preload: "auto", tabindex: "-1" });
    video.muted = true;
    const canvas = h("canvas", { "aria-hidden": "true" });
    const fail = () => { if (this.video === video) { this.player.detach(); this.video = null; video.removeAttribute("src"); failed(); } };
    video.addEventListener("error", fail, { once: true });
    video.addEventListener("loadedmetadata", () => {
      if (!video.videoWidth) { fail(); return; } // only the sound can be played, which browsers do not call an error
      this.size = [video.videoWidth, video.videoHeight];
      this.setShape(video.videoWidth / video.videoHeight);
      this.player.attach(video);
      this.player.seek(this.player.frame);
      this.lineUp();
    }, { once: true });
    video.addEventListener("click", () => this.player.toggle());
    this.video = video;
    this.overlay = this.tracks && new Overlay(canvas, this.tracks);
    this.screen.replaceChildren(video, canvas);
    if (this.tracks) {
      this.watch = new ResizeObserver(() => this.redraw());
      this.watch.observe(canvas);
      this.player.on("drawn", () => this.redraw());
    }
    const layers = this.overlay && h("div", { class: "layers", role: "group", "aria-label": "Drawn on the video" }, LAYERS.map(([key, name]) => {
      const b = button(name, { text: name, title: null, "aria-pressed": "true", onclick: () => {
        this.overlay.layers[key] = !this.overlay.layers[key];
        b.setAttribute("aria-pressed", String(this.overlay.layers[key]));
        this.redraw();
      } });
      return b;
    }));
    this.node.replaceChildren(this.screen, ...[layers].filter(Boolean));
  }

  // An upright film gets a column of its own; anything near square or wider goes above the timeline.
  setShape(ratio) {
    this.shape = ratio;
    this.node.style.setProperty("--shape", String(ratio));
    this.node.parentElement?.classList.toggle("wide", ratio > 0.8);
  }

  redraw() { this.overlay?.draw(this.player.drawn, this.reps.of(this.player.drawn), this.size); }

  say(...lines) { this.screen.replaceChildren(h("div", { class: "note-card" }, lines.map((l) => h("p", null, l)))); }

  // No film to show: the key frames are the next best thing.
  without(title, why, command) {
    const sheet = this.clip.files.includes("keyframes.jpg");
    this.setShape(sheet ? 1.6 : 1);
    this.node.classList.add("none");
    this.node.replaceChildren(h("div", { class: "note-card" }, h("h2", null, title), h("p", null, why), command && h("p", null, h("code", null, command)),
      sheet && h("p", null, "The charts and the figure still play. These are the frames the analysis hangs on; click to enlarge.")),
    sheet ? h("a", { class: "sheet", href: api.fileUrl(this.clip.id, "keyframes.jpg"), target: "_blank", rel: "noopener" },
      h("img", { src: api.fileUrl(this.clip.id, "keyframes.jpg"), alt: "Key frames of every rep, with the bar height below them" })) : "");
  }

  leave() { this.gone = true; this.watch?.disconnect(); this.player.detach(); this.video?.removeAttribute("src"); this.video?.load(); }
}

// ------------------------------------------------------------------------------ page

// Two lines at the top: what the clip is, and where it belongs. Every part of both can be pressed and changed.
function heading(clip, day, title) {
  const at = day ? day.findIndex((c) => c.id === clip.id) : -1;
  const other = (d, label, key) => {
    const to = at < 0 ? null : day[at + d];
    return h("a", { class: "button icon", href: to ? clipLink(to.id) : null, "aria-label": label, "aria-disabled": to ? null : "true", title: to ? `${label}: ${to.name} (${key})` : null }, icon(d < 0 ? "back" : "forward"));
  };
  return [h("a", { class: "crumb", href: boardLink() }, icon("back"), "All clips"),
    h("h1", null, title.exercise.node, title.load.node, title.set.node), h("span", { class: "gap" }),
    at < 0 || day.length < 2 ? null : h("nav", { class: "neighbours", "aria-label": "Clips of this session" }, other(-1, "Previous clip", "["), h("span", { class: "quiet" }, `${at + 1} of ${day.length}`), other(1, "Next clip", "]"))];
}
const under = (clip, f) => h("div", { class: "strap" }, f.date.node, f.session.node, f.tags.node, f.notes.node, h("span", { class: "gap" }), h("span", { class: "file-name", title: `The file is called ${clip.name}` }, clip.name),
  button("Analyse again", { icon: "again", text: "Analyse again", title: clip.video ? "With another lift, your height, or an extra pass" : "Its video was not found", disabled: !clip.video, onclick: () => openAnalyse({ again: clip }) }));

export async function clipView(query) {
  const id = query.get("id") ?? "";
  const [clip, all] = await Promise.all([api.clip(id), api.overview().catch(() => null)]);
  if (all) suggest(all.clips);
  const day = all && group(all.clips).find((g) => g.clips.some((c) => c.id === clip.id))?.rows.flatMap((r) => r.sets);
  clip.loadCloud = () => api.cloud(id);
  let tracks = null, trouble = "";
  if (clip.tracks) tracks = await api.tracks(id).catch((e) => { trouble = e.message; });
  else trouble = "This run has no tracks.npz. Analyse the clip again to get the charts and the drawing on the video.";

  const last = Math.max(1, ...clip.reps.map((r) => r.end + 1));
  const player = new Player(tracks?.n ?? last, clip.fps);
  const reps = repsOf(clip, player);
  const film = new Film(clip, tracks, player, reps);
  const stage = tracks && new Stage(tracks, clip, player, reps);
  const timeline = tracks && new Timeline(tracks, clip, player, reps);
  const coach = new Coach(clip, reps);
  const said = fields(() => clip);
  const stop = onAbout((changed) => {
    const now = changed.find((c) => c.id === clip.id);
    if (!now) return;
    const { reps: _, review: __, ...about } = now; // the results on the page stay as they are
    Object.assign(clip, about);
    said.refresh();
    coach.lift();
  });
  const main = h("main", { class: "clip" }, film.node,
    stage ? stage.node : h("section", { class: "stage" }, h("div", { class: "empty" }, h("p", null, trouble))),
    timeline?.node, coach.node);

  let waiting = false;
  player.on("frame", (f) => {
    coach.show(f);
    if (waiting) return;
    waiting = true;
    requestAnimationFrame(() => { waiting = false; stage?.show(player.frame); });
  });

  const keys = {
    " ": () => player.toggle(), ArrowLeft: (e) => player.step(e.shiftKey ? -10 : -1), ArrowRight: (e) => player.step(e.shiftKey ? 10 : 1),
    p: () => reps.by(-1), n: () => reps.by(1), l: () => clip.reps.length && timeline?.toggleLoop(), z: () => timeline?.toggleZoom(), b: () => stage?.enlarge(),
    "-": () => player.setRate(RATES[Math.max(0, RATES.indexOf(player.rate) - 1)]), "+": () => player.setRate(RATES[Math.min(RATES.length - 1, RATES.indexOf(player.rate) + 1)]),
    "[": () => main.dispatchEvent(new CustomEvent("neighbour", { detail: -1 })), "]": () => main.dispatchEvent(new CustomEvent("neighbour", { detail: 1 })),
    "?": showHelp, Escape: () => { location.hash = boardLink(); },
  };
  keys["="] = keys["+"];
  main.addEventListener("neighbour", ({ detail }) => {
    const to = day?.[day.findIndex((c) => c.id === id) + detail];
    if (to) location.hash = clipLink(to.id).slice(1);
  });
  const onKey = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || document.querySelector("dialog[open]") || e.target.closest?.("select, input, textarea")) return;
    if (e.key === " " && e.target.closest?.("button, summary, a")) return; // Space presses the button that has the focus
    const rep = /^[1-9]$/.test(e.key) && clip.reps[e.key - 1];
    const act = rep ? () => reps.go(rep) : keys[e.key.length === 1 ? e.key.toLowerCase() : e.key];
    if (act) { e.preventDefault(); act(e); }
  };
  addEventListener("keydown", onKey);

  const start = clip.reps.find((r) => String(r.index) === query.get("rep")) ?? clip.reps[0];
  const frame = query.has("frame") ? Number(query.get("frame")) || 0 : start?.start ?? 0;
  return {
    title: `${clip.name} | oly-coach`, nodes: [pageBar(heading(clip, day, said)), under(clip, said), main],
    shown() {
      dismissRun(id);
      document.body.classList.add("on-clip");
      if (film.shape) film.setShape(film.shape);
      player.seek(frame);
      coach.show(frame);
      stage?.enlarge(null);
      stage?.show(frame);
    },
    leave() {
      document.body.classList.remove("on-clip");
      removeEventListener("keydown", onKey);
      stop();
      film.leave(); stage?.leave(); timeline?.leave();
    },
  };
}
