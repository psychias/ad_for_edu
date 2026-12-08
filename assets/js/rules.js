/* Filters for the rule list. The list itself is plain HTML; this only hides entries. */
(function () {
  "use strict";
  var A = window.AD4EDU || {};
  var form = document.getElementById("rule-filters"), list = document.getElementById("rules"), count = document.getElementById("rule-count");
  if (!form || !list || !count) return;
  var rules = Array.prototype.slice.call(list.querySelectorAll(".rule"));
  var search = document.getElementById("rule-search"), family = document.getElementById("rule-family"),
      route = document.getElementById("rule-route"), tag = document.getElementById("rule-tag"),
      reviewed = document.getElementById("rule-reviewed");
  var texts = rules.map(function (rule) { return rule.textContent.toLowerCase(); });
  var timer = null;

  function apply(announce) {
    var words = search.value.toLowerCase().split(/\s+/).filter(Boolean), shown = 0;
    rules.forEach(function (rule, i) {
      var keep = (!family.value || rule.dataset.family === family.value) &&
        (!route.value || rule.dataset.route === route.value) &&
        (!tag.value || rule.dataset.tag === tag.value) &&
        (!reviewed.checked || rule.dataset.reviewed === "yes") &&
        words.every(function (word) { return texts[i].indexOf(word) !== -1; });
      rule.hidden = !keep;
      if (keep) shown += 1;
    });
    var text = shown === rules.length ? "All " + rules.length + " rules are shown."
      : shown === 0 ? "No rule matches these filters." : shown + " of " + rules.length + " rules are shown.";
    count.textContent = text;
    if (announce) A.announce(text);
  }

  form.addEventListener("input", function () {
    window.clearTimeout(timer);
    timer = window.setTimeout(function () { apply(true); }, 350);
  });
  form.addEventListener("reset", function () { window.setTimeout(function () { apply(true); }, 0); });
  form.addEventListener("submit", function (event) { event.preventDefault(); });
  form.hidden = false;
})();
