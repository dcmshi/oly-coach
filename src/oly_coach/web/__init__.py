"""Local web UI for finished runs: `oly-coach serve <folder of runs>`.

  library.py   finds the runs and their videos, and turns them into JSON for the page
  tracks.py    the per-frame data of one run, packed into one binary message
  media.py     what the browser needs to know about a video, and a playable copy when it cannot play the original
  cloud.py     a decimated point cloud, exported from a run's viewer recording
  server.py    the HTTP server (standard library only, bound to this machine)
  static/      the page itself: plain HTML, CSS and JavaScript modules, no build step
"""
