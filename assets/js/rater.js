/* "Rate descriptions yourself": the visitor answers the question the four raters answered,
   then hears what the standard, the raters and the machine annotators said. */
(function () {
  "use strict";
  var A = window.AD4EDU || {};
  var host = document.getElementById("rater"), data = document.getElementById("pairs-data");
  if (!host || !data) return;
  var pairs = JSON.parse(data.textContent);
  var anchorNode = document.getElementById("scorer-rules");
  var anchor = anchorNode ? JSON.parse(anchorNode.textContent) : {};
  function $(id) { return document.getElementById(id); }

  var form = $("rater-form"), result = $("rater-result"), next = $("rater-next"), submit = $("rater-submit"),
      progress = $("rater-progress"), context = $("rater-context"), tally = $("rater-tally"),
      descA = $("desc-a"), descB = $("desc-b"), speakA = $("speak-a"), speakB = $("speak-b");

  var CATEGORY = { style: "style", terminology: "terminology", length: "length", deixis: "deixis, that is, pointing words",
    faithfulness: "faithfulness", non_redundancy: "non-redundancy" };
  var TYPE = { pointing: "The lecturer points at something", slide: "A new slide appears", figure: "A figure is shown",
    reveal: "Part of a slide is revealed", chart: "A chart is shown", animation: "An animation plays", ink: "The lecturer draws on the slide",
    table: "A table is shown", transition: "The slide changes", math: "An equation is shown" };
  var NAME = { a: "A", b: "B", tie: "equal" };

  var index = 0, answered = false;
  var score = { standard: 0, controlled: 0, majority: 0, decided: 0, done: 0 };

  function count(values, wanted) { return values.filter(function (v) { return v === wanted; }).length; }
  function plural(n, one, many) { return n + " " + (n === 1 ? one : many); }

  function show() {
    if (typeof stopPlayback === "function") stopPlayback();
    var pair = pairs[index];
    answered = false;
    progress.textContent = "Pair " + (index + 1) + " of " + pairs.length;
    context.textContent = (TYPE[pair.type] || "A visual moment") + ". On screen: " + pair.screen;
    descA.textContent = pair.a;
    descB.textContent = pair.b;
    form.reset();
    Array.prototype.forEach.call(form.elements.choice, function (input) { input.disabled = false; });
    submit.hidden = false;
    next.hidden = true;
    result.hidden = true;
    result.textContent = "";
  }

  function line(text) {
    var p = document.createElement("p");
    p.textContent = text;
    result.appendChild(p);
    return text;
  }

  function reveal(choice) {
    var pair = pairs[index], spoken = [];
    answered = true;
    score.done += 1;
    result.textContent = "";
    var h = document.createElement("h3");
    h.textContent = "Result for pair " + (index + 1);
    result.appendChild(h);

    if (pair.compliant) {
      var good = NAME[pair.compliant], bad = pair.compliant === "a" ? "B" : "A";
      score.controlled += 1;
      if (choice === pair.compliant) score.standard += 1;
      spoken.push(line("The standard prefers description " + good + ". This pair differs only in " + CATEGORY[pair.category] + ", and description " + bad + " breaks the rule."));
      if (anchor[pair.category]) line("The rule, number " + anchor[pair.category].number + " of the standard: " + anchor[pair.category].text);
    } else {
      spoken.push(line("This is a natural pair: two models described the same moment, and the standard has no fixed answer."));
    }

    var a = count(pair.raters, "a"), b = count(pair.raters, "b"), tie = count(pair.raters, "tie");
    spoken.push(line("The four blind and low-vision raters: " + plural(a, "chose", "chose") + " A, " + plural(b, "chose", "chose") + " B, " + plural(tie, "found", "found") + " them equal."));
    if (a !== b) {
      score.decided += 1;
      if (choice === (a > b ? "a" : "b")) score.majority += 1;
    }
    line("Two machine annotators: Claude chose " + NAME[pair.machines.Claude] + ", GPT chose " + NAME[pair.machines.GPT] + ". Mechanical-mode compliance: A " + pair.mech[0].toFixed(2) + ", B " + pair.mech[1].toFixed(2) + ".");
    spoken.unshift("You chose " + (choice === "tie" ? "equal" : "description " + NAME[choice]) + ".");

    var parts = [];
    if (score.controlled) parts.push("with the standard on " + score.standard + " of " + score.controlled + " controlled pairs");
    if (score.decided) parts.push("with the majority of the raters on " + score.majority + " of " + score.decided + " pairs where they had one");
    tally.textContent = parts.length ? "So far you agree " + parts.join(", and ") + "." : "";

    Array.prototype.forEach.call(form.elements.choice, function (input) { input.disabled = true; });
    submit.hidden = true;
    result.hidden = false;
    if (index < pairs.length - 1) { next.hidden = false; next.textContent = "Next pair"; }
    else { next.hidden = false; next.textContent = "Start again from the first pair"; }
    A.announce(spoken.join(" "));
    result.focus({ preventScroll: false });
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    if (answered) return;
    var choice = form.elements.choice.value;
    if (!choice) {
      A.announce("Choose description A, description B, or equal first.");
      tally.textContent = "Choose description A, description B, or equal first.";
      form.elements.choice[0].focus();
      return;
    }
    reveal(choice);
  });
  next.addEventListener("click", function () {
    if (index === pairs.length - 1) { index = 0; score = { standard: 0, controlled: 0, majority: 0, decided: 0, done: 0 }; tally.textContent = ""; }
    else index += 1;
    show();
    A.announce("Pair " + (index + 1) + " of " + pairs.length + ". " + context.textContent);
    $("rater-context-h").setAttribute("tabindex", "-1");
    $("rater-context-h").focus();
  });

  /* The browser's own voice, only on request. A screen-reader user can leave it alone. */
  var player = new Audio();
  var ext = player.canPlayType && player.canPlayType('audio/ogg; codecs="opus"') ? ".opus" : ".mp3";
  function playSide(side) {
    player.pause();
    player.src = pairs[index].audio[side] + ext;
    player.currentTime = 0;
    var started = player.play();
    if (started && started.catch) started.catch(function () { A.announce("The recording could not be played."); });
  }
  function stopPlayback() { player.pause(); }
  speakA.hidden = false; speakB.hidden = false;
  speakA.addEventListener("click", function () { playSide(0); });
  speakB.addEventListener("click", function () { playSide(1); });
  window.addEventListener("pagehide", stopPlayback);

  /* Single-key shortcuts, as in the tool the raters used: only inside this demo, never in a
     text field, never with a modifier, and off when the display setting says so. */
  host.addEventListener("keydown", function (event) {
    if (!A.shortcuts || !A.shortcuts()) return;
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    var target = event.target, tag = target.tagName;
    if (tag === "TEXTAREA" || tag === "SELECT" || (tag === "INPUT" && target.type !== "radio")) return;
    var key = event.key.toLowerCase(), choice = { a: "a", b: "b", e: "tie" }[key];
    if (key === "0") { stopPlayback(); event.preventDefault(); }
    else if (key === "1") { speakA.click(); event.preventDefault(); }
    else if (key === "2") { speakB.click(); event.preventDefault(); }
    else if (choice && !answered) {
      var input = form.querySelector('input[name="choice"][value="' + choice + '"]');
      input.checked = true;
      input.focus();
      event.preventDefault();
    } else if (key === "n" && answered) { next.click(); event.preventDefault(); }
  });

  host.hidden = false;
  show();
})();
