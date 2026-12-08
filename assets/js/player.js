/* The lecture demo: one minute of a corpus lecture, played from YouTube, with reference
   descriptions spoken at their moments in the rating tool's voice.

   Nothing is loaded from YouTube until the visitor presses Play. Three choices shape delivery:
     descriptions  on | off
     delivery      extended (the lecture waits)  |  gap (the lecture keeps running, quieter)
     voice         audio (the page plays the description) |  reader (the text goes to the live
                   region, so the visitor's screen reader speaks it; the lecture waits for
                   "Continue the lecture") */
(function () {
  "use strict";
  var A = window.AD4EDU || {};
  var demo = A.demo;
  var controls = document.getElementById("controls");
  if (!controls || !demo || !demo.video) return;

  function $(id) { return document.getElementById(id); }
  var stage = $("stage"), bar = $("ad-bar"), soundOnly = $("sound-only"), status = $("player-status"),
      play = $("play"), restart = $("restart"), cont = $("continue"), clock = $("clock"),
      audio = $("ad-audio"), hide = $("hide-picture"), fill = $("bar-fill");
  var START = demo.start, END = demo.end, LENGTH = END - START;
  var cues = demo.cues.map(function (c) { return { id: c.id, at: c.at, text: c.text, audio: c.audio, done: false }; });

  var player = null, ready = false, playing = false, holding = null, timer = null, wantPlay = false, lastT = null, resuming = false;

  function option(name) {
    var input = controls.querySelector('input[name="' + name + '"]:checked');
    return input ? input.value : null;
  }
  function say(text, aloud) { status.textContent = text; if (aloud) A.announce(text); }
  function mmss(s) { s = Math.max(0, Math.round(s)); return Math.floor(s / 60) + ":" + ("0" + (s % 60)).slice(-2); }
  function now() { return ready ? player.getCurrentTime() : START; }
  function tick() {
    var t = Math.min(Math.max(now() - START, 0), LENGTH);
    clock.textContent = mmss(t) + " of " + mmss(LENGTH);
    fill.style.width = (t / LENGTH * 100) + "%";
  }
  function label() {
    play.textContent = playing || holding ? "Pause" : (now() > START + 1 && now() < END - 0.5 ? "Resume the lecture" : "Play the lecture");
  }
  function showBar(text) { bar.textContent = text; bar.hidden = false; }
  function clearBar() { bar.hidden = true; bar.textContent = ""; }

  /* ---- YouTube, loaded on demand ---- */
  function loadApi(done) {
    if (window.YT && window.YT.Player) { done(); return; }
    var previous = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = function () { if (previous) previous(); done(); };
    var script = document.createElement("script");
    script.src = "https://www.youtube.com/iframe_api";
    script.onerror = function () { say("The video could not be loaded from YouTube. The text of the clip is below.", true); };
    document.head.appendChild(script);
  }
  function create() {
    say("Loading the lecture from YouTube.", false);
    loadApi(function () {
      var host = $("yt");
      var target = document.createElement("div");
      host.textContent = "";
      host.appendChild(target);
      player = new window.YT.Player(target, {
        host: "https://www.youtube-nocookie.com",
        videoId: demo.video,
        playerVars: { start: START, end: END, rel: 0, playsinline: 1, modestbranding: 1, cc_load_policy: 1 },
        events: {
          onReady: function () {
            ready = true;
            var frame = player.getIframe && player.getIframe();
            if (frame) frame.title = "Lecture video: " + demo.title + ", from YouTube";
            player.seekTo(START, true);
            if (wantPlay) start();
          },
          onStateChange: function (event) {
            var S = window.YT.PlayerState || {};
            if (event.data === S.PLAYING) {
              playing = true;
              if (holding && !resuming) { stopDescription(); say("Description stopped: the lecture was resumed.", false); }
              resuming = false;
              watch();
            }
            else if (event.data === S.PAUSED || event.data === S.ENDED) { playing = false; }
            if (event.data === S.ENDED) finished();
            label();
          }
        }
      });
    });
  }
  function start() {
    if (!ready) { wantPlay = true; if (!player) create(); return; }
    wantPlay = false;
    if (now() >= END - 0.5) { player.seekTo(START, true); cues.forEach(function (c) { c.done = false; }); lastT = null; }
    player.playVideo();
    say(option("ad") === "on" ? "Playing, descriptions on." : "Playing, descriptions off.", false);
  }

  /* ---- watching the time ---- */
  function watch() {
    window.clearInterval(timer);
    timer = window.setInterval(function () {
      if (!ready) return;
      var t = now();
      tick();
      // Outside the clip (an advert YouTube plays first, or loading) nothing is delivered.
      if (t < START - 1 || t > END + 5) { lastT = null; return; }
      if (lastT !== null && (t < lastT - 0.5 || t > lastT + 1.5)) seeked(t);
      lastT = t;
      if (t >= END) { player.pauseVideo(); finished(); return; }
      if (option("ad") !== "on" || holding) return;
      for (var i = 0; i < cues.length; i++) {
        if (!cues[i].done && t >= cues[i].at && t < cues[i].at + 3) { deliver(cues[i]); break; }
      }
    }, 200);
  }
  function seeked(t) {
    if (holding || !bar.hidden) { stopDescription(); say("Description stopped: you moved in the lecture.", false); }
    cues.forEach(function (c) { c.done = c.at <= t; });
  }
  function finished() {
    window.clearInterval(timer);
    playing = false;
    tick();
    label();
    say("End of the clip. " + (option("ad") === "on" ? "Play it again with descriptions off to hear what is missing." : "Play it again with descriptions on."), true);
  }

  /* ---- delivering a description ---- */
  function release() {
    holding = null;
    cont.hidden = true;
    clearBar();
    if (ready) { player.setVolume(100); if (now() < END) { resuming = true; player.playVideo(); } }
    label();
  }
  function deliver(cue) {
    cue.done = true;
    showBar(cue.text);
    if (option("voice") === "reader") {
      holding = cue;
      player.pauseVideo();
      cont.hidden = false;
      say("Description: " + cue.text, true);
      label();
      return;
    }
    say("Description playing.", false);
    if (option("delivery") === "extended") { holding = cue; player.pauseVideo(); }
    else player.setVolume(25);
    audio.src = cue.audio;
    var started = audio.play();
    if (started && started.catch) started.catch(function () { release(); });
    label();
  }
  audio.addEventListener("ended", function () {
    if (holding) release();
    else { clearBar(); if (ready) player.setVolume(100); }
    say(option("ad") === "on" ? "The lecture continues." : "", false);
  });
  function stopDescription() {
    audio.pause();
    audio.removeAttribute("src");
    holding = null;
    cont.hidden = true;
    clearBar();
    if (ready) player.setVolume(100);
  }

  /* ---- the buttons ---- */
  play.addEventListener("click", function () {
    if (holding) { stopDescription(); say("Paused.", false); label(); return; }
    if (playing) { player.pauseVideo(); audio.pause(); say("Paused.", false); }
    else start();
    label();
  });
  restart.addEventListener("click", function () {
    stopDescription();
    cues.forEach(function (c) { c.done = false; });
    if (ready) { player.pauseVideo(); player.seekTo(START, true); }
    lastT = null;
    playing = false;
    say("Back at the start.", true);
    tick();
    label();
  });
  cont.addEventListener("click", function () { release(); say("The lecture continues.", false); play.focus(); });

  controls.addEventListener("change", function (event) {
    var input = event.target;
    if (input === hide) {
      stage.classList.toggle("listen", hide.checked);
      soundOnly.hidden = !hide.checked;
      say(hide.checked ? "Picture hidden." : "Picture shown.", true);
      return;
    }
    if (input.name === "ad" && input.value === "off") stopDescription();
    var names = { ad: "Descriptions", delivery: "Delivery", voice: "Voice" };
    say(names[input.name] + ": " + input.closest("label").textContent.trim() + ".", true);
    label();
  });

  controls.hidden = false;
  tick();
  label();
})();
