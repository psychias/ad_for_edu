/* The demo lecture player.

   Descriptions are delivered at the pause they belong to. Three choices shape how:
     descriptions  on | off
     delivery      extended (the lecture waits)  |  gap (the lecture keeps running)
     voice         audio (a file this page plays) |  reader (text to the live region, so the
                   visitor's own screen reader speaks it; the lecture waits for "Continue")
   Nothing here starts on its own, and the page never speaks while a screen reader is asked to. */
(function () {
  "use strict";
  var A = window.AD4EDU || {};
  var demo = A.demo;
  var video = document.getElementById("lecture"), controls = document.getElementById("controls");
  if (!video || !controls || !demo || !demo.timeline) return;

  function $(id) { return document.getElementById(id); }
  var stage = $("stage"), bar = $("ad-bar"), soundOnly = $("sound-only"), status = $("player-status"),
      play = $("play"), restart = $("restart"), cont = $("continue"), clock = $("clock"),
      audio = $("ad-audio"), hide = $("hide-picture");
  var timeline = demo.timeline;
  var cues = demo.cues.map(function (cue) {
    var t = timeline.cues[cue.id];
    return { id: cue.id, text: cue.text, why: cue.why, rule: cue.rule_number, at: t.at, audio: t.audio, done: false };
  }).sort(function (a, b) { return a.at - b.at; });

  var holding = null;      // the cue the lecture is waiting for
  var strip = null, head = null;

  function option(name) {
    var input = controls.querySelector('input[name="' + name + '"]:checked');
    return input ? input.value : null;
  }
  function say(text, aloud) {
    status.textContent = text;
    if (aloud) A.announce(text);
  }
  function mmss(seconds) {
    seconds = Math.max(0, Math.floor(seconds));
    return Math.floor(seconds / 60) + ":" + ("0" + (seconds % 60)).slice(-2);
  }
  function drawStrip() {
    strip = A.strip($("player-strip"), false);
    head = document.createElement("div");
    head.className = "playhead";
    $("player-strip").appendChild(head);
    tick();
  }
  function tick() {
    clock.textContent = mmss(video.currentTime) + " of " + mmss(Math.round(timeline.duration));
    if (head && strip) head.style.left = (video.currentTime / strip.total * 100) + "%";
  }
  function label() {
    play.textContent = video.paused && !holding ? (video.currentTime > 0.2 && !video.ended ? "Resume the lecture" : "Play the lecture") : "Pause";
  }

  function showBar(text) { bar.textContent = text; bar.hidden = false; }
  function clearBar() { bar.hidden = true; bar.textContent = ""; }

  function release() {
    var cue = holding;
    holding = null;
    cont.hidden = true;
    clearBar();
    if (cue && !video.ended) video.play();
    label();
  }

  function deliver(cue) {
    cue.done = true;
    if (!cue.text) {
      // Silence is a decision of the standard, so it is shown, not spoken over the lecture.
      say("No description here. " + cue.why, false);
      return;
    }
    showBar(cue.text);
    var voice = option("voice"), extended = option("delivery") === "extended";
    if (voice === "reader") {
      holding = cue;
      video.pause();
      cont.hidden = false;
      say("Description: " + cue.text, true);
      label();
      return;
    }
    say("Description playing. Rule " + cue.rule + ": " + cue.why, false);
    audio.src = cue.audio;
    if (extended) { holding = cue; video.pause(); label(); }
    var started = audio.play();
    if (started && started.catch) started.catch(function () { if (holding === cue) release(); });
  }

  audio.addEventListener("ended", function () {
    if (holding) release(); else clearBar();
    say(option("ad") === "on" ? "The lecture continues." : "", false);
  });

  video.addEventListener("timeupdate", function () {
    tick();
    if (option("ad") !== "on" || holding) return;
    for (var i = 0; i < cues.length; i++) {
      if (!cues[i].done && video.currentTime >= cues[i].at) { deliver(cues[i]); break; }
    }
  });
  video.addEventListener("seeked", function () {
    cues.forEach(function (cue) { cue.done = cue.at < video.currentTime - 0.3; });
    tick();
  });
  video.addEventListener("play", label);
  video.addEventListener("pause", label);
  video.addEventListener("ended", function () {
    label();
    say("End of the clip. " + (option("ad") === "on"
      ? "Play it again with descriptions off to hear what is missing."
      : "Play it again with descriptions on."), true);
  });

  function stopDescription() {
    audio.pause();
    audio.removeAttribute("src");
    holding = null;
    cont.hidden = true;
    clearBar();
  }

  play.addEventListener("click", function () {
    if (holding) {              // pausing while the lecture waits for a description
      stopDescription();
      say("Paused.", false);
      label();
      return;
    }
    if (video.paused) {
      if (video.ended) { video.currentTime = 0; cues.forEach(function (c) { c.done = false; }); }
      video.play();
      say(option("ad") === "on" ? "Playing, descriptions on." : "Playing, descriptions off.", false);
    } else {
      video.pause();
      audio.pause();
      say("Paused.", false);
    }
  });
  restart.addEventListener("click", function () {
    stopDescription();
    video.pause();
    video.currentTime = 0;
    cues.forEach(function (c) { c.done = false; });
    say("Back at the start.", true);
    label();
    tick();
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
    var text = input.closest("label").textContent.trim();
    say(names[input.name] + ": " + text + ".", true);
    label();
  });

  // Take over from the browser's own controls, which cannot pause for a description.
  video.removeAttribute("controls");
  video.setAttribute("tabindex", "-1");
  Array.prototype.forEach.call(video.textTracks || [], function (track) { track.mode = "hidden"; });
  controls.hidden = false;
  drawStrip();
  label();
})();
