/* The mechanical mode of AD4Edu-Eval in JavaScript.

   A port of four components of the code repository, kept line for line comparable:
     src/ad_for_edu/compliance/components/{style,terminology,length,deixis}.py
     src/ad_for_edu/core/text.py
   `tests/scorer_parity.py` scores the released pairs with the Python components and requires
   this file to return the same numbers. Change one only together with the other. */
(function (global) {
  "use strict";

  /* ---- core/text.py ---- */
  var SENTINELS = ["(no slide text detected)", "(no speech in this window)", "(none yet)", "(no speech)"];
  var SENTINEL = new RegExp(SENTINELS.slice().sort(function (a, b) { return b.length - a.length; })
    .map(function (s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }).join("|"), "gi");
  var DELIVERY_PREFIX = /^\s*\[(before|after)\]\s*/i;
  var TERM = /[A-Za-z][A-Za-z0-9\-]{2,}/g;
  var STOP = { the: 1, and: 1, for: 1, with: 1, this: 1, that: 1, are: 1, was: 1, not: 1, you: 1, our: 1, from: 1, have: 1, all: 1 };

  function cleanDescription(text) { return text ? text.replace(DELIVERY_PREFIX, "").trim() : ""; }
  function wordCount(text) { var c = cleanDescription(text); return c ? c.split(/\s+/).length : 0; }
  function stripSentinels(text) { return String(text || "").replace(SENTINEL, " ").trim(); }
  function slidePremise(moment) {
    var parts = [moment.slide_ocr, moment.what_on_screen].filter(Boolean);
    return stripSentinels(parts.join(" "));
  }
  function contentTerms(text, cap) {
    var cleaned = stripSentinels(text), terms = [], seen = {};
    if (!cleaned) return terms;
    var tokens = cleaned.match(TERM) || [];
    for (var i = 0; i < tokens.length; i++) {
      var lowered = tokens[i].toLowerCase();
      if (Object.prototype.hasOwnProperty.call(STOP, lowered) || Object.prototype.hasOwnProperty.call(seen, lowered)) continue;
      seen[lowered] = 1;
      terms.push(tokens[i]);
      if (terms.length >= cap) break;
    }
    return terms;
  }
  function followingTerms(text, limit) { return (text.match(TERM) || []).slice(0, limit).join(" "); }

  /* ---- components/style.py ---- */
  var DYNAMIC = "drawn|given|presented|depicted|illustrated|indicated|introduced|added|removed|revealed|erased|replaced|animated|overlaid|superimposed|zoomed|scrolled|advanced";
  var STATIVE = "labeled|labelled|titled|named|colored|coloured|numbered|dated|shaped|aligned|centered|centred|marked|divided|connected|linked|arranged|placed|positioned|surrounded|enclosed|listed|written|underlined|circled|highlighted|described|identified|defined|shown";
  var NOUN = "(slide|image|figure|screen|visual|diagram|picture|photo|graphic|animation|chart|video|frame)";
  var VERB = "(shows?|showing|depicts?|depicting|displays?|displaying)";
  var STYLE = {
    second_person: [/\byours?\b|\byou\b|\byourself\b/gi],
    past_tense: [
      /\b(was|were|had|did)\b/gi,
      /(?<!\bis )(?<!are )(?<!was )(?<!ere )(?<!een )(?<!ing )\b(appeared|showed|became|went|came|drew|wrote|stood|grew|rose|fell|began|got|took|gave|changed|moved|opened|closed|turned|vanished|disappeared|faded|zoomed|scrolled)\b/gi
    ],
    passive_voice: [new RegExp(
      "\\b(is|are)\\s+(\\w+ly\\s+)?(" + DYNAMIC + ")\\b" +
      "|\\b(was|were|being)\\s+(\\w+ly\\s+)?(" + DYNAMIC + "|" + STATIVE + "|shown|displayed|\\w{3,}ed)\\b" +
      "|\\bbeen\\s+(\\w+ly\\s+)?(" + DYNAMIC + ")\\b", "gi")],
    evaluative: [/\b(beautiful(ly)?|elegant(ly)?|impressive(ly)?|interesting(ly)?|nice(ly)?|lovely|remarkab(le|ly)|striking(ly)?|wonderful(ly)?|excellent(ly)?|great|amazing(ly)?|clever(ly)?|neat(ly)?|helpful(ly)?|useful(ly)?|important(ly)?|clear(ly)?\s+(beautiful|elegant|impressive)|well[- ](designed|organized|organised|structured|made)|easy\s+to\s+(read|see|follow)|hard\s+to\s+(read|see|follow))\b/gi],
    meta_reference: [
      new RegExp("\\b(the|this|that)\\s+" + NOUN + "\\s+(now\\s+|currently\\s+)?" + VERB + "\\b", "gi"),
      /\bwhat\s+(appears|is\s+(shown|visible|displayed))\s+here\b|\bas\s+(we|you)\s+can\s+see\b|\bhere\s+(we|you)\s+(can\s+)?see\b|\b(we|one)\s+can\s+(see|observe|notice)\b|\bis\s+visible\s+on\s+the\s+(slide|screen)\b|\ban?\s+(image|picture|visual)\s+of\b|\bthe\s+presenter\b|\bthis\s+slide\b/gi
    ]
  };
  var QUOTED = /"[^"]{0,200}"/g;
  var PROPERTIES = ["second_person", "past_tense", "passive_voice", "evaluative", "meta_reference"];

  function styleViolations(text) {
    var unquoted = (text || "").replace(QUOTED, " "), out = {};
    PROPERTIES.forEach(function (name) {
      var found = [];
      STYLE[name].forEach(function (pattern) {
        pattern.lastIndex = 0;
        var match;
        while ((match = pattern.exec(unquoted)) !== null) {
          found.push(match[0]);
          if (match[0] === "") pattern.lastIndex++;
        }
      });
      out[name] = found;
    });
    return out;
  }
  function style(text) {
    if (!text || !text.trim()) return { score: 0, found: {} };
    var found = styleViolations(text), violated = 0;
    PROPERTIES.forEach(function (name) { if (found[name].length) violated++; });
    return { score: Math.max(0, 1 - violated * 0.5), found: found };
  }

  /* ---- components/terminology.py ---- */
  function terminology(text, moment) {
    var description = cleanDescription(text);
    if (!description) return { score: 1, missing: [], terms: 0 };
    var terms = contentTerms(description, 40);
    if (!terms.length) return { score: 1, missing: [], terms: 0 };
    var premise = slidePremise(moment).toLowerCase(), missing = [];
    terms.forEach(function (term) { if (premise.indexOf(term.toLowerCase()) === -1) missing.push(term); });
    return { score: (terms.length - missing.length) / terms.length, missing: missing, terms: terms.length };
  }

  /* ---- components/length.py ---- */
  var WORDS_PER_MINUTE = 140, LAG_CAP_SECONDS = 20;
  function length(text, moment) {
    var words = wordCount(text);
    var budget = Number(moment.pause_after || 0) + LAG_CAP_SECONDS;
    if (!words) return { score: 1, words: 0, seconds: 0, budget: budget };
    var duration = words / WORDS_PER_MINUTE * 60;
    return { score: duration > 0 ? Math.min(1, budget / duration) : 1, words: words, seconds: duration, budget: budget };
  }

  /* ---- components/deixis.py ---- */
  var POINTING_ACT = ["points to", "pointing to", "pointing at", "points at", "is pointing", "the cursor", "the pointer",
    "the mouse", "gestures", "gesturing", "hovers over", "hovering over", "clicks on"];
  var POINTING_WORD = /\b(?:this|these|those|that|here|there)\b/gi;
  var WINDOW = 6, PREMISE_TERM_CAP = 60;

  function deixis(text, moment) {
    if (moment.renders_cursor === false) return null;
    var description = cleanDescription(text);
    if (!description) return { score: 1 };
    var lowered = description.toLowerCase();
    for (var i = 0; i < POINTING_ACT.length; i++) {
      if (lowered.indexOf(POINTING_ACT[i]) !== -1) return { score: 0, act: POINTING_ACT[i] };
    }
    var pointing = [], match;
    POINTING_WORD.lastIndex = 0;
    while ((match = POINTING_WORD.exec(description)) !== null) pointing.push(match);
    if (!pointing.length) return { score: 1, pointing: 0 };
    var premise = slidePremise(moment).toLowerCase();
    if (!contentTerms(premise, PREMISE_TERM_CAP).length) return { score: 1, pointing: pointing.length };
    var resolved = 0, unresolved = [];
    pointing.forEach(function (m) {
      var following = followingTerms(description.slice(m.index + m[0].length), WINDOW);
      var hit = contentTerms(following, WINDOW).some(function (term) { return premise.indexOf(term.toLowerCase()) !== -1; });
      if (hit) resolved++; else unresolved.push(m[0]);
    });
    return { score: resolved / pointing.length, pointing: pointing.length, unresolved: unresolved };
  }

  /* ---- compliance/scorer.py: the mean of the components that apply ---- */
  function score(text, moment) {
    var parts = { style: style(text), terminology: terminology(text, moment), length: length(text, moment), deixis: deixis(text, moment) };
    var applied = Object.keys(parts).filter(function (k) { return parts[k] !== null; });
    var sum = 0;
    applied.forEach(function (k) { sum += parts[k].score; });
    return { overall: sum / applied.length, parts: parts };
  }

  var api = { score: score, styleViolations: styleViolations, contentTerms: contentTerms, wordCount: wordCount };
  if (typeof module !== "undefined" && module.exports) { module.exports = api; return; }
  global.AD4EDU = global.AD4EDU || {};
  global.AD4EDU.scorer = api;

  /* ------------------------------------------------------------------ the form on the page */
  var doc = global.document;
  if (!doc) return;
  var form = doc.getElementById("scorer"), out = doc.getElementById("score-result");
  if (!form || !out) return;
  var rules = JSON.parse(doc.getElementById("scorer-rules").textContent);

  var SLIDE = {
    chart: "The market for coffee. Price (CHF per kg). Quantity (tonnes). Demand. Supply. Equilibrium (P = 20, Q = 80). A chart of price against quantity; the demand line falls, the supply line rises, and the two lines cross at one point.",
    math: "The two curves as equations. Demand: Q = 120 - 2P. Supply: Q = 4P. P* = 20, Q* = 80. The last line is highlighted."
  };
  var presets = [
    { label: "Pointing: names what is pointed at", text: "The point where the two lines cross, labeled equilibrium: price 20, quantity 80.", slide: SLIDE.chart, pause: 0.7 },
    { label: "Pointing: describes the gesture instead", text: "The cursor is pointing at this spot here, as you can see.", slide: SLIDE.chart, pause: 0.7 },
    { label: "Chart: type, measure and trend", text: "A chart of price against quantity. The demand line falls from left to right, the supply line rises, and they cross once.", slide: SLIDE.chart, pause: 0.6 },
    { label: "Chart: talks about the slide and judges it", text: "This slide shows a beautiful chart that was drawn to explain how you find the price.", slide: SLIDE.chart, pause: 0.6 },
    { label: "Chart: far too long for the moment", text: "A chart of price against quantity. The demand line falls from the upper left to the lower right, which means that as the price of coffee rises people buy less of it, and the supply line rises from the lower left to the upper right, which means that as the price rises producers bring more coffee to the market, and the two lines cross at exactly one point in the middle of the chart, where the price is twenty francs per kilogram and the quantity is eighty tonnes, and that crossing point carries a label that reads equilibrium, with the price and the quantity written next to it in brackets.", slide: SLIDE.chart, pause: 0.6 },
    { label: "Equation: read aloud", text: "Demand: Q equals 120 minus 2 P. Supply: Q equals 4 P. The highlighted last line: P star equals 20, Q star equals 80.", slide: SLIDE.math, pause: 0.6 }
  ];
  var select = doc.getElementById("score-preset"), text = doc.getElementById("score-text"),
      slide = doc.getElementById("score-slide"), pause = doc.getElementById("score-pause"),
      cursor = doc.getElementById("score-cursor");
  presets.forEach(function (p, i) {
    var option = doc.createElement("option");
    option.value = String(i);
    option.textContent = p.label;
    select.appendChild(option);
  });
  function load(i) { text.value = presets[i].text; slide.value = presets[i].slide; pause.value = String(presets[i].pause); }
  select.addEventListener("change", function () { load(Number(select.value)); out.hidden = true; });
  load(0);
  form.hidden = false;

  var STYLE_NAME = { second_person: "addresses the listener as you", past_tense: "past tense", passive_voice: "passive voice",
    evaluative: "judges what it describes", meta_reference: "talks about the slide instead of its content" };
  function two(x) { return x.toFixed(2); }
  function quote(list) { return list.slice(0, 4).map(function (s) { return "“" + s + "”"; }).join(", "); }

  function explain(result) {
    var p = result.parts, rows = [];
    var styleNotes = PROPERTIES.filter(function (n) { return p.style.found[n] && p.style.found[n].length; })
      .map(function (n) { return STYLE_NAME[n] + " (" + quote(p.style.found[n]) + ")"; });
    rows.push(["Style", p.style.score, styleNotes.length ? "Found: " + styleNotes.join("; ") + "." : "Present tense, active voice, third person, no judgement, no talk about the slide.", "style"]);
    rows.push(["Terminology", p.terminology.score, p.terminology.terms
      ? (p.terminology.missing.length ? (p.terminology.terms - p.terminology.missing.length) + " of " + p.terminology.terms + " content words are on the slide. Not on the slide: " + quote(p.terminology.missing) + (p.terminology.missing.length > 4 ? " and others" : "") + ". This is a share, not a violation."
        : "All " + p.terminology.terms + " content words are on the slide.")
      : "No content words to check.", "terminology"]);
    rows.push(["Length", p.length.score, p.length.words + " words take about " + p.length.seconds.toFixed(1) + " seconds at 140 words per minute. The moment allows " + p.length.budget.toFixed(1) + " seconds: the pause plus a delay of at most 20 seconds.", "length"]);
    if (p.deixis === null) rows.push(["Deixis", null, "Not scored: the recording shows no pointer, so nothing could be pointed at.", "deixis"]);
    else if (p.deixis.act) rows.push(["Deixis", 0, "Describes the act of pointing (“" + p.deixis.act + "”) instead of naming what is pointed at.", "deixis"]);
    else if (!p.deixis.pointing) rows.push(["Deixis", 1, "No pointing words such as this, that or here.", "deixis"]);
    else rows.push(["Deixis", p.deixis.score, p.deixis.unresolved && p.deixis.unresolved.length
      ? "Pointing words not followed by a term from the slide: " + quote(p.deixis.unresolved) + "."
      : "Every pointing word is followed by a term from the slide.", "deixis"]);
    return rows;
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    if (!text.value.trim()) {
      out.hidden = false;
      out.textContent = "";
      var p = doc.createElement("p");
      p.textContent = "Write a description first.";
      out.appendChild(p);
      global.AD4EDU.announce("Write a description first.");
      text.focus();
      return;
    }
    var moment = { slide_ocr: slide.value, what_on_screen: null, pause_after: parseFloat(pause.value) || 0, renders_cursor: cursor.checked ? null : false };
    var result = score(text.value, moment), rows = explain(result);
    out.textContent = "";
    var heading = doc.createElement("h3");
    heading.textContent = "Mechanical-mode compliance: " + two(result.overall) + " out of 1";
    out.appendChild(heading);
    var table = doc.createElement("table"), caption = doc.createElement("caption");
    caption.textContent = "Score per rule category, from 0 to 1, with what was found.";
    table.appendChild(caption);
    var head = doc.createElement("thead");
    head.innerHTML = '<tr><th scope="col">Category</th><th scope="col">Score</th><th scope="col">What was found</th></tr>';
    table.appendChild(head);
    var body = doc.createElement("tbody");
    rows.forEach(function (row) {
      var tr = doc.createElement("tr"), th = doc.createElement("th"), score = doc.createElement("td"), note = doc.createElement("td");
      th.scope = "row";
      th.textContent = row[0];
      score.textContent = row[1] === null ? "not scored" : two(row[1]);
      note.textContent = row[2] + (row[1] !== null && row[1] < 1 && rules[row[3]] ? " Rule " + rules[row[3]].number + "." : "");
      tr.appendChild(th); tr.appendChild(score); tr.appendChild(note);
      body.appendChild(tr);
    });
    table.appendChild(body);
    var wrap = doc.createElement("div");
    wrap.className = "table-wrap";
    wrap.appendChild(table);
    out.appendChild(wrap);
    var note = doc.createElement("p");
    note.textContent = "Faithfulness and non-redundancy are not checked here.";
    out.appendChild(note);
    out.hidden = false;
    var low = rows.filter(function (r) { return r[1] !== null && r[1] < 1; }).map(function (r) { return r[0] + " " + two(r[1]); });
    global.AD4EDU.announce("Compliance " + two(result.overall) + " out of 1. " + (low.length ? "Below full score: " + low.join(", ") + "." : "All four categories at full score.") + " Details follow in the table.");
    out.focus({ preventScroll: false });
  });
})(typeof window !== "undefined" ? window : globalThis);
