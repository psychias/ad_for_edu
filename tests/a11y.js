// Accessibility and behaviour of the built page, in jsdom with axe-core.
//
//   NODE_PATH=<folder with jsdom, axe-core, dom-accessibility-api> node tests/a11y.js
//
// The rating tool's harness has the three packages: NODE_PATH=../annotation_tool_for_blv/harness/node_modules
//
// What this covers: the WCAG 2.0 to 2.2 A and AA rules of axe-core on the page as loaded and
// again after each demo has been used, the accessible name of every control, and each demo
// driven by keyboard and form events. What it cannot cover: colour contrast (jsdom has no
// layout; tests/test_site.py computes it from the stylesheet) and a real screen reader.
const fs = require("fs");
const path = require("path");
const { JSDOM, VirtualConsole } = require("jsdom");
const { computeAccessibleName } = require("dom-accessibility-api");

const site = path.join(__dirname, "..");
const axeSource = fs.readFileSync(require.resolve("axe-core"), "utf8");
const errors = [];
const vc = new VirtualConsole();
vc.on("jsdomError", (e) => { if (!/Not implemented/.test(e.message)) errors.push(e.message.slice(0, 200)); });

let html = fs.readFileSync(path.join(site, "index.html"), "utf8");
// Scripts are inlined so that they run synchronously in order; the files are the published ones.
html = html.replace(/<script src="(assets\/js\/[^"?]+)[^"]*" defer><\/script>/g,
  (_, file) => `<script>${fs.readFileSync(path.join(site, file), "utf8")}</script>`);

const dom = new JSDOM(html, { runScripts: "dangerously", virtualConsole: vc, url: "https://localhost/ad_for_edu/", pretendToBeVisual: true });
const { window } = dom, doc = window.document, $ = (id) => doc.getElementById(id);
const media = window.HTMLMediaElement.prototype;
media.play = function () { this.__playing = true; this.dispatchEvent(new window.Event("play")); return Promise.resolve(); };
media.pause = function () { this.__playing = false; this.dispatchEvent(new window.Event("pause")); };
Object.defineProperty(media, "paused", { get() { return !this.__playing; } });

const out = [];
const ok = (name, pass, extra) => out.push((pass ? "PASS " : "FAIL ") + name + (extra ? "  -- " + extra : ""));
const live = () => new Promise((r) => setTimeout(() => r($("live").textContent), 120));

async function axe(label) {
  window.eval(axeSource);
  const result = await window.axe.run(doc, {
    runOnly: { type: "tag", values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"] },
    rules: { "color-contrast": { enabled: false } },
  });
  const found = result.violations.map((v) => `${v.id} (${v.nodes.length}): ${v.nodes[0].html.slice(0, 110)}`);
  ok(`axe-core, ${label}: no violations (${result.passes.length} rules passed)`, found.length === 0, found.join(" | "));
}

(async () => {
  ok("scripts ran without errors", errors.length === 0, errors.join(" | "));
  await axe("page as loaded");

  // Every control has an accessible name.
  const controls = Array.from(doc.querySelectorAll("a[href], button, input, select, textarea, summary"));
  const unnamed = controls.filter((el) => !el.closest("[hidden]") && !computeAccessibleName(el).trim());
  ok(`${controls.length} links and controls all have an accessible name`, unnamed.length === 0, unnamed.map((e) => e.outerHTML.slice(0, 80)).join(" | "));
  ok("charts are hidden from assistive technology", Array.from(doc.querySelectorAll(".chart")).every((c) => c.getAttribute("aria-hidden") === "true" && c.querySelector("svg")));
  ok("the video starts without autoplay and with tracks", !$("lecture").autoplay && doc.querySelectorAll("#lecture track").length === 2);

  // Display settings: theme, text size, persistence.
  ok("display settings are shown once scripts run", !$("display").hidden);
  const yb = doc.querySelector('input[name="theme"][value="yb"]');
  yb.checked = true; yb.dispatchEvent(new window.Event("change", { bubbles: true }));
  ok("choosing yellow on black sets the theme", doc.documentElement.getAttribute("data-theme") === "yb");
  const big = doc.querySelector('input[name="scale"][value="2"]');
  big.checked = true; big.dispatchEvent(new window.Event("change", { bubbles: true }));
  ok("choosing the largest text sets the scale", doc.documentElement.style.getPropertyValue("--scale") === "2");
  ok("settings are saved", /"theme":"yb"/.test(window.localStorage.getItem("ad4edu-display")));
  ok("a display change is announced", /Display setting changed/.test(await live()));

  // Player: custom controls replace the native ones; a description holds the lecture.
  const video = $("lecture");
  ok("the player's own controls are shown", !$("controls").hidden && !video.hasAttribute("controls"));
  $("play").click();
  ok("Play starts the lecture", video.__playing === true && $("play").textContent === "Pause");
  const at = (t) => { Object.defineProperty(video, "currentTime", { value: t, writable: true, configurable: true }); video.dispatchEvent(new window.Event("timeupdate")); };
  at(3.2);
  ok("at the first pause the description is shown and the lecture waits", !$("ad-bar").hidden && /chart of price/.test($("ad-bar").textContent) && video.__playing === false);
  ok("the description audio was started by the page", /d1\.mp3$/.test($("ad-audio").src) && $("ad-audio").__playing === true);
  $("ad-audio").dispatchEvent(new window.Event("ended"));
  ok("when the description ends the lecture resumes", video.__playing === true && $("ad-bar").hidden);

  const reader = doc.querySelector('input[name="voice"][value="reader"]');
  reader.checked = true; reader.dispatchEvent(new window.Event("change", { bubbles: true }));
  at(8.6);
  const spoken = await live();
  ok("in screen-reader mode the description goes to the live region, not to audio", /^Description: The point where the two lines cross/.test(spoken) && !/d2\.mp3$/.test($("ad-audio").src));
  ok("the lecture waits for Continue", video.__playing === false && !$("continue").hidden);
  $("continue").click();
  ok("Continue resumes the lecture", video.__playing === true && $("continue").hidden);
  at(15.6);
  ok("where the standard asks for silence, nothing is spoken and the reason is shown", /No description here/.test($("player-status").textContent) && $("ad-bar").hidden && video.__playing === true);
  const off = doc.querySelector('input[name="ad"][value="off"]');
  off.checked = true; off.dispatchEvent(new window.Event("change", { bubbles: true }));
  at(21.9);
  ok("with descriptions off nothing is delivered", $("ad-bar").hidden && video.__playing === true);
  $("hide-picture").checked = true; $("hide-picture").dispatchEvent(new window.Event("change", { bubbles: true }));
  ok("hiding the picture keeps the sound", $("stage").classList.contains("listen") && !$("sound-only").hidden);
  await axe("after using the player");

  // Rating demo: keyboard choice, result as text and through the live region.
  const rater = $("rater");
  ok("the rating demo is shown and starts at pair 1", !rater.hidden && /^Pair 1 of 30$/.test($("rater-progress").textContent));
  const key = (k, target) => target.dispatchEvent(new window.KeyboardEvent("keydown", { key: k, bubbles: true, cancelable: true }));
  key("b", $("rater-form"));
  ok("the B key chooses description B", $("rater-form").elements.choice.value === "b");
  $("rater-form").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
  const verdict = await live();
  ok("the result is announced as full sentences", /^You chose description B\./.test(verdict) && /four blind and low-vision raters/.test(verdict), verdict.slice(0, 90));
  ok("the result is on the page and focused", !$("rater-result").hidden && doc.activeElement === $("rater-result"));
  key("n", $("rater-result"));
  ok("the N key moves to the next pair", /^Pair 2 of 30$/.test($("rater-progress").textContent) && $("rater-result").hidden);
  const shortcuts = doc.querySelector('input[name="shortcuts"]');
  shortcuts.checked = false; shortcuts.dispatchEvent(new window.Event("change", { bubbles: true }));
  key("a", $("rater-form"));
  ok("with shortcuts switched off a bare key does nothing", $("rater-form").elements.choice.value === "");
  $("rater-form").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
  ok("submitting without a choice asks for one", /Choose description A/.test(await live()));
  await axe("after using the rating demo");

  // Scorer.
  ok("the scorer form is shown with examples", !$("scorer").hidden && $("score-preset").options.length === 6);
  $("score-preset").value = "1"; $("score-preset").dispatchEvent(new window.Event("change", { bubbles: true }));
  $("scorer").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
  const scored = await live();
  ok("a description of the pointing gesture scores zero on deixis", /act of pointing/.test($("score-result").textContent) && /Deixis 0\.00/.test(scored), scored.slice(0, 120));
  ok("the score result is a table with headers", $("score-result").querySelectorAll("th[scope]").length >= 7);
  await axe("after scoring");

  // Rule filters.
  ok("45 rules are listed", doc.querySelectorAll("#rules .rule").length === 45);
  $("rule-route").value = "mechanical"; $("rule-filters").dispatchEvent(new window.Event("input", { bubbles: true }));
  await new Promise((r) => setTimeout(r, 500));
  const shown = doc.querySelectorAll("#rules .rule:not([hidden])").length;
  ok("filtering by mechanical check leaves 14 rules and says so", shown === 14 && /^14 of 45 rules/.test($("rule-count").textContent), String(shown));
  $("rule-reviewed").checked = true; $("rule-route").value = ""; $("rule-filters").dispatchEvent(new window.Event("input", { bubbles: true }));
  await new Promise((r) => setTimeout(r, 500));
  ok("13 rules carry a review verdict", doc.querySelectorAll("#rules .rule:not([hidden])").length === 13);
  await axe("after filtering the rules");

  console.log(out.join("\n"));
  const failed = out.filter((l) => l.startsWith("FAIL")).length;
  console.log(`\n${out.length - failed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
})();
