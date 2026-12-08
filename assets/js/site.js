/* Shared behaviour: display settings, the one live region, figure viewers, copy button. */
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

  AD4EDU.demo = (function () {
    var node = $("demo-data");
    try { return node ? JSON.parse(node.textContent) : null; } catch (e) { return null; }
  })();

  /* ---- figure viewers: one figure at a time with Previous and Next. Without scripts every
     figure is shown in turn, so nothing depends on this. ---- */
  Array.prototype.forEach.call(document.querySelectorAll(".viewer"), function (viewer) {
    var items = Array.prototype.slice.call(viewer.querySelectorAll(".viewer-list > li"));
    if (items.length < 2) return;
    var index = 0;
    var nav = document.createElement("div"), prev = document.createElement("button"),
        next = document.createElement("button"), count = document.createElement("span");
    nav.className = "viewer-nav";
    prev.type = next.type = "button";
    prev.className = next.className = "btn btn-light btn-small";
    prev.textContent = "Previous";
    next.textContent = "Next";
    count.className = "viewer-count";
    nav.appendChild(prev); nav.appendChild(count); nav.appendChild(next);
    viewer.appendChild(nav);
    function show(i, announce) {
      index = (i + items.length) % items.length;
      items.forEach(function (item, k) { item.hidden = k !== index; });
      count.textContent = (index + 1) + " of " + items.length;
      if (announce) {
        var title = items[index].querySelector("figcaption strong");
        AD4EDU.announce("Figure " + (index + 1) + " of " + items.length + (title ? ": " + title.textContent : ""));
      }
    }
    prev.addEventListener("click", function () { show(index - 1, true); });
    next.addEventListener("click", function () { show(index + 1, true); });
    show(0, false);
  });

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
