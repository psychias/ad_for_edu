/* Shared behaviour: display settings, the one live region, the speech strip, copy button. */
(function () {
  "use strict";
  var root = document.documentElement;
  var KEY = "ad4edu-display";
  var AD4EDU = (window.AD4EDU = window.AD4EDU || {});

  function $(id) { return document.getElementById(id); }

  /* ---- the live region: one place, full sentences, never while the user is typing ---- */
  var live = $("live"), pending = null;
  AD4EDU.announce = function (text) {
    if (!live) return;
    window.clearTimeout(pending);
    live.textContent = "";
    pending = window.setTimeout(function () { live.textContent = text; }, 60);
  };

  /* ---- display settings ---- */
  function read() {
    try { return JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { return {}; }
  }
  function write(settings) {
    try { localStorage.setItem(KEY, JSON.stringify(settings)); } catch (e) { /* private mode */ }
  }
  var settings = read();
  AD4EDU.shortcuts = function () { return settings.shortcuts !== false; };

  function apply() {
    if (settings.theme && settings.theme !== "system") root.setAttribute("data-theme", settings.theme);
    else root.removeAttribute("data-theme");
    root.style.setProperty("--scale", settings.scale || "1");
    if (settings.spacing === "wide") root.setAttribute("data-spacing", "wide");
    else root.removeAttribute("data-spacing");
    document.dispatchEvent(new CustomEvent("ad4edu:display"));
  }

  var panel = $("display"), form = $("display-form");
  if (panel && form) {
    panel.hidden = false;
    ["theme", "scale", "spacing"].forEach(function (name) {
      var value = settings[name];
      if (!value) return;
      var input = form.querySelector('input[name="' + name + '"][value="' + value + '"]');
      if (input) input.checked = true;
    });
    form.elements.shortcuts.checked = AD4EDU.shortcuts();
    form.addEventListener("change", function (event) {
      var input = event.target;
      settings[input.name] = input.type === "checkbox" ? input.checked : input.value;
      write(settings);
      apply();
      var label = input.closest("label");
      AD4EDU.announce("Display setting changed: " + (label ? label.textContent.trim() : input.name) + ".");
    });
    form.addEventListener("submit", function (event) { event.preventDefault(); });
  }

  /* ---- the speech strip: lecturer speech as blocks, pauses as gaps, descriptions as chips ---- */
  AD4EDU.demo = (function () {
    var node = $("demo-data");
    try { return node ? JSON.parse(node.textContent) : null; } catch (e) { return null; }
  })();

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text) node.textContent = text;
    return node;
  }

  /* `extended` lays the clip out as it sounds when the lecture waits for each description. */
  AD4EDU.strip = function (host, extended) {
    var demo = AD4EDU.demo;
    if (!host || !demo || !demo.timeline) return null;
    var t = demo.timeline, shift = 0, total = t.duration, order = [];
    var cues = demo.cues.map(function (cue) {
      return { cue: cue, at: t.cues[cue.id].at, seconds: t.cues[cue.id].seconds };
    }).sort(function (a, b) { return a.at - b.at; });
    if (extended) cues.forEach(function (c) { total += c.seconds; });

    host.textContent = "";
    var adLane = el("div", "strip-lane strip-lane-ad"), speechLane = el("div", "strip-lane strip-lane-speech");
    function pct(seconds) { return (seconds / total * 100) + "%"; }

    var speech = Object.keys(t.speech).map(function (id) { return t.speech[id]; });
    cues.forEach(function (c) { order.push({ at: c.at, hold: extended ? c.seconds : 0 }); });
    function shifted(time) {
      var add = 0;
      order.forEach(function (o) { if (time > o.at) add += o.hold; });
      return time + add;
    }
    speech.forEach(function (s) {
      var block = el("div", "speech-block");
      block.style.left = pct(shifted(s.start));
      block.style.width = pct(s.end - s.start);
      speechLane.appendChild(block);
    });
    cues.forEach(function (c) {
      var silent = !c.cue.text;
      var chip = el("div", "ad-chip" + (silent ? " silent" : ""), silent ? "silence" : (extended ? "description" : "AD"));
      chip.style.left = pct(c.at + shift);
      // On lecture time a description is a mark at its pause; its length only shows when the
      // lecture waits for it.
      chip.style.width = silent ? "5.2em" : (extended ? pct(Math.max(c.seconds, 1.2)) : "2.6em");
      if (extended) shift += c.seconds;
      adLane.appendChild(chip);
    });
    var label = el("div", "strip-label");
    label.appendChild(el("span", "", "Top: descriptions. Bottom: the lecturer speaking."));
    label.appendChild(el("span", "", extended ? "The lecture waits for each description" : "Lecture time"));
    host.appendChild(adLane);
    host.appendChild(speechLane);
    host.appendChild(label);
    return { total: total, shifted: shifted };
  };
  AD4EDU.strip($("hero-strip"), true);

  /* ---- copy the BibTeX entry ---- */
  var copy = $("copy-bibtex"), bibtex = $("bibtex");
  if (copy && bibtex && navigator.clipboard) {
    copy.hidden = false;
    copy.addEventListener("click", function () {
      navigator.clipboard.writeText(bibtex.textContent).then(function () {
        AD4EDU.announce("The BibTeX entry is copied.");
        copy.textContent = "Copied";
        window.setTimeout(function () { copy.textContent = "Copy the BibTeX entry"; }, 2500);
      }, function () { AD4EDU.announce("Copying failed. Select the entry and copy it by hand."); });
    });
  }

  /* A hash link lands on a section: move focus there, so a screen reader continues from it. */
  document.addEventListener("click", function (event) {
    var link = event.target.closest && event.target.closest('a[href^="#"]');
    if (!link) return;
    var target = document.getElementById(link.getAttribute("href").slice(1));
    if (!target) return;
    var heading = target.matches("section") ? target.querySelector("h1, h2") : target;
    if (heading && !heading.hasAttribute("tabindex")) heading.setAttribute("tabindex", "-1");
    window.setTimeout(function () { if (heading) heading.focus({ preventScroll: true }); }, 0);
  });
})();
