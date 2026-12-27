// The clip's one clock. The video drives it when there is one; otherwise a timer does, so that the charts
// and the 3D view still play. Listeners: "frame" is where the cursor is, "drawn" is the frame the video
// is really showing (it lags while seeking), "state" is anything about playing, speed or looping, and "hover"
// is the frame the pointer is on in the charts or the bar path, or null.

export const RATES = [0.1, 0.25, 0.5, 1];

export class Player {
  constructor(n, fps) {
    this.n = n;
    this.fps = fps;
    this.frame = 0;
    this.rate = 1;
    this.loop = null; // [first, last] frame to repeat between
    this.playing = false;
    this.video = null;
    this.times = null; // when each frame of the video starts, in seconds
    this.pending = false; // a seek is under way
    this.wanted = null; // where to go when it is done
    this.drawn = -1;
    this.listeners = { frame: [], drawn: [], state: [], hover: [] };
  }

  on(what, fn) { this.listeners[what].push(fn); return this; }
  tell(what, value) { for (const fn of this.listeners[what]) fn(value); }

  timeOf(i) {
    const t = this.times;
    return t && i < t.length ? t[i] : i / this.fps;
  }
  // The frame showing at `t`: phones do not space frames evenly, so it is looked up, not calculated.
  frameAt(t) {
    if (!this.times) return this.clamp(Math.floor(t * this.fps + 1e-3));
    let low = 0, high = this.times.length - 1;
    while (low < high) {
      const mid = (low + high + 1) >> 1;
      if (this.times[mid] <= t + 1e-3) low = mid; else high = mid - 1;
    }
    return this.clamp(low);
  }
  clamp(i) { return Math.max(0, Math.min(this.n - 1, Math.round(i))); }

  attach(video) {
    this.video = video;
    this.pending = false;
    this.wanted = null;
    video.playbackRate = this.rate;
    if (this.playing) video.play().catch(() => {}); // it was started before the video was ready
    video.addEventListener("play", () => { this.playing = true; this.tell("state"); });
    video.addEventListener("pause", () => { this.playing = false; this.tell("state"); });
    video.addEventListener("seeked", () => { this.pending = false; if (this.wanted !== null) this.go(); });
    if (video.requestVideoFrameCallback) {
      const seen = (_, about) => {
        if (this.video !== video) return;
        this.showing(this.frameAt(about.mediaTime));
        video.requestVideoFrameCallback(seen);
      };
      video.requestVideoFrameCallback(seen);
    } else {
      const poll = () => {
        if (this.video !== video) return;
        if (!video.seeking) this.showing(this.frameAt(video.currentTime));
        requestAnimationFrame(poll);
      };
      requestAnimationFrame(poll);
    }
  }
  detach() {
    this.video?.pause();
    this.video = null;
    this.playing = false;
  }

  showing(i) {
    if (!this.times && !this.playing && !this.pending) i = this.frame; // until the frames' own times are known, the place asked for is a better guess
    if (i !== this.drawn) { this.drawn = i; this.tell("drawn", i); }
    if (this.pending) return; // on its way elsewhere: this is not a frame anyone asked for
    if (this.playing && this.loop && (i >= this.loop[1] || i < this.loop[0] - 2)) { this.seek(this.loop[0]); return; }
    this.move(i); // also when paused: the video may come to rest a frame or more after the last one it reported
  }
  move(i) {
    if (i === this.frame) return;
    this.frame = i;
    this.tell("frame", i);
  }

  seek(i) {
    const to = this.clamp(i);
    this.at = to;
    this.move(to);
    if (!this.video) { this.drawn = to; this.tell("drawn", to); return; }
    this.wanted = to;
    if (!this.pending) this.go();
  }
  // One seek at a time: while scrubbing, the video goes to the newest place asked for, not to all of them.
  go() {
    const to = this.wanted;
    this.wanted = null;
    this.pending = true;
    const next = to + 1 < this.n ? this.timeOf(to + 1) : this.timeOf(to) + 1 / this.fps;
    this.video.currentTime = (this.timeOf(to) + next) / 2; // the middle of the frame, safe from rounding at either edge
  }

  step(by) { this.pause(); this.seek(this.frame + by); }

  play() {
    if (this.loop && (this.frame < this.loop[0] || this.frame >= this.loop[1])) this.seek(this.loop[0]);
    else if (this.frame >= this.n - 2) this.seek(0);
    if (this.video) { this.video.play().catch(() => {}); return; }
    this.playing = true;
    this.at = this.frame;
    this.tell("state");
    let before = null;
    const tick = (now) => {
      if (!this.playing || this.video) return;
      if (before !== null) this.at += (now - before) / 1000 * this.fps * this.rate;
      before = now;
      if (this.loop && this.at >= this.loop[1]) this.at = this.loop[0];
      if (this.at >= this.n - 1) { this.seek(this.n - 1); this.pause(); return; }
      const i = this.clamp(Math.floor(this.at));
      this.move(i);
      if (i !== this.drawn) { this.drawn = i; this.tell("drawn", i); }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  pause() {
    if (this.video) this.video.pause();
    this.playing = false;
    this.tell("state");
  }
  toggle() { if (this.playing) this.pause(); else this.play(); }
  setRate(rate) {
    this.rate = rate;
    if (this.video) this.video.playbackRate = rate;
    this.tell("state");
  }
  setLoop(span) {
    this.loop = span;
    this.tell("state");
  }
}
