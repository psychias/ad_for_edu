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
media.play = function () { this.__playing = true; this.__played = this.src; this.dispatchEvent(new window.Event("play")); return Promise.resolve(); };
media.pause = function () { this.__playing = false; this.dispatchEvent(new window.Event("pause")); };
media.canPlayType = function () { return "probably"; };
Object.defineProperty(media, "paused", { get() { return !this.__playing; } });
window.Audio = function () { return doc.createElement("audio"); };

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
  ok("the lecture is not embedded until Play, and a link to it is given", !doc.querySelector("iframe") && /youtube\.com\/watch/.test(doc.querySelector("#yt-placeholder a").href));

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

  // Player: a stand-in for the YouTube player, so the delivery logic runs without the network.
  const demo = JSON.parse($("demo-data").textContent);
  const fake = { t: demo.start, playing: false, volume: 100, created: 0, opts: null };
  window.YT = {
    PlayerState: { PLAYING: 1, PAUSED: 2, ENDED: 0 },
    Player: function (el, opts) {
      fake.created += 1; fake.opts = opts;
      const frame = doc.createElement("iframe"); frame.setAttribute("src", "about:blank"); el.appendChild(frame);
      this.getIframe = () => frame;
      this.getCurrentTime = () => fake.t;
      this.seekTo = (t) => { fake.t = t; };
      this.playVideo = () => { fake.playing = true; opts.events.onStateChange({ data: 1 }); };
      this.pauseVideo = () => { fake.playing = false; opts.events.onStateChange({ data: 2 }); };
      this.setVolume = (v) => { fake.volume = v; };
      setTimeout(() => opts.events.onReady(), 0);
    },
  };
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  // Real playback reaches a moment gradually; a jump straight onto it would be a seek.
  const goTo = async (t) => { fake.t = t - 0.4; await wait(260); fake.t = t; await wait(450); };
  ok("nothing is loaded from YouTube before Play", !doc.querySelector("#yt iframe") && fake.created === 0);
  ok("the player's controls are shown", !$("controls").hidden);
  $("play").click();
  await wait(50);
  ok("Play loads the lecture at its start time from the privacy-enhanced host", fake.created === 1 && fake.opts.videoId === demo.video && fake.opts.playerVars.start === demo.start && /nocookie/.test(fake.opts.host));
  ok("the video frame has a title", /^Lecture video: /.test(doc.querySelector("#yt iframe").title));
  ok("the lecture plays", fake.playing === true && $("play").textContent === "Pause");
  const first = demo.cues[0], second = demo.cues[1];
  await goTo(first.at + 0.1);
  ok("at the first moment the description is shown and the lecture waits", !$("ad-bar").hidden && $("ad-bar").textContent === first.text && fake.playing === false);
  ok("the description is played in the study voice", $("ad-audio").src.endsWith(first.audio) && $("ad-audio").__playing === true);
  $("ad-audio").dispatchEvent(new window.Event("ended"));
  ok("when the description ends the lecture resumes", fake.playing === true && $("ad-bar").hidden);

  // The reported bug: rewinding with YouTube's own controls during or after a description.
  $("restart").click(); $("play").click();
  await goTo(first.at + 0.1);
  ok("(rewind) the description holds the lecture", fake.playing === false && $("ad-audio").__playing === true);
  fake.t = demo.start + 1; fake.playing = true; fake.opts.events.onStateChange({ data: 1 }); await wait(260);
  ok("(rewind) rewinding and resuming with YouTube's controls stops the description, so it never talks over the lecturer",
     $("ad-audio").__playing === false && $("ad-bar").hidden && fake.playing === true);
  await goTo(first.at + 0.1);
  ok("(rewind) reaching the moment again holds the lecture before the description plays", fake.playing === false && $("ad-audio").__playing === true);
  $("ad-audio").dispatchEvent(new window.Event("ended"));
  fake.t = first.at + 1; await wait(450);
  ok("(seek) a seek that lands inside a moment does not start its description mid-sentence", $("ad-bar").hidden && fake.playing === true);

  const reader = doc.querySelector('input[name="voice"][value="reader"]');
  reader.checked = true; reader.dispatchEvent(new window.Event("change", { bubbles: true }));
  await goTo(second.at + 0.1);
  const spoken = await live();
  ok("in screen-reader mode the description goes to the live region, not to audio", spoken === "Description: " + second.text && !$("ad-audio").src.endsWith(second.audio), spoken.slice(0, 80));
  ok("the lecture waits for Continue", fake.playing === false && !$("continue").hidden);
  $("continue").click();
  ok("Continue resumes the lecture", fake.playing === true && $("continue").hidden);
  const gap = doc.querySelector('input[name="delivery"][value="gap"]'), audioVoice = doc.querySelector('input[name="voice"][value="audio"]');
  gap.checked = true; gap.dispatchEvent(new window.Event("change", { bubbles: true }));
  audioVoice.checked = true; audioVoice.dispatchEvent(new window.Event("change", { bubbles: true }));
  await goTo(demo.cues[2].at + 0.1);
  ok("with the lecture kept running, the description plays over it at lower volume", fake.playing === true && fake.volume < 100 && !$("ad-bar").hidden);
  $("ad-audio").dispatchEvent(new window.Event("ended"));
  ok("the volume comes back after the description", fake.volume === 100);
  const off = doc.querySelector('input[name="ad"][value="off"]');
  off.checked = true; off.dispatchEvent(new window.Event("change", { bubbles: true }));
  $("restart").click(); $("play").click();
  await goTo(first.at + 0.1);
  ok("with descriptions off nothing is delivered", $("ad-bar").hidden && fake.playing === true);
  $("hide-picture").checked = true; $("hide-picture").dispatchEvent(new window.Event("change", { bubbles: true }));
  ok("hiding the picture keeps the sound", $("stage").classList.contains("listen") && !$("sound-only").hidden);
  fake.t = demo.end + 0.1; await wait(450);
  ok("at the end of the clip the lecture stops and says so", fake.playing === false && /End of the clip/.test(await live()));
  await axe("after using the player");

  // Rating demo: keyboard choice, result as text and through the live region.
  const rater = $("rater");
  ok("the rating demo is shown and starts at pair 1", !rater.hidden && /^Pair 1 of 30$/.test($("rater-progress").textContent));
  const key = (k, target) => target.dispatchEvent(new window.KeyboardEvent("keydown", { key: k, bubbles: true, cancelable: true }));
  const pairs = JSON.parse($("pairs-data").textContent);
  const played = [];
  const origPlay = media.play;
  media.play = function () { played.push(this.src); return origPlay.call(this); };
  $("speak-a").click();
  key("2", $("rater-form"));
  media.play = origPlay;
  ok("Play A and the 2 key play the raters' study recordings of the two descriptions",
     played.length === 2 && /\.(opus|mp3)$/.test(played[0]) && played[0].replace(/\.(opus|mp3)$/, "").endsWith(pairs[0].audio[0]) && played[1].replace(/\.(opus|mp3)$/, "").endsWith(pairs[0].audio[1]), played.join(" "));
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
