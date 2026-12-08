"""Checks on the built page that need no browser.

    python tests/test_site.py

Structure (one h1, no skipped heading level, every control named), links and files that must
exist, nothing loaded from another site, nothing private in what is published, and the colour
contrast of every theme computed from the stylesheet.
"""

from __future__ import annotations

import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.headings: list[int] = []
        self.links: list[str] = []
        self.loads: list[tuple[str, str]] = []
        self.controls: list[dict] = []
        self.label_for: set[str] = set()
        self.stack: list[str] = []
        self.buttons: list[str] = []
        self.images: list[dict] = []
        self.html_lang = None
        self._button = None
        self._link = None
        self.link_texts: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag not in {"meta", "link", "input", "br", "source", "track", "img", "hr"}:
            self.stack.append(tag)
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "html":
            self.html_lang = a.get("lang")
        if re.fullmatch(r"h[1-6]", tag):
            self.headings.append(int(tag[1]))
        if tag == "a" and "href" in a:
            self.links.append(a["href"])
            self._link = ""
        if tag in {"script", "img", "video", "audio", "source", "track"} and a.get("src"):
            self.loads.append((tag, a["src"]))
        if tag == "video" and a.get("poster"):
            self.loads.append(("poster", a["poster"]))
        if tag == "link" and a.get("rel") in {"stylesheet", "icon", "preload"}:
            self.loads.append(("link", a["href"]))
        if tag == "label" and a.get("for"):
            self.label_for.add(a["for"])
        if tag in {"input", "select", "textarea"}:
            self.controls.append({"tag": tag, "id": a.get("id"), "in_label": "label" in self.stack, "aria": a.get("aria-label")})
        if tag == "button":
            self._button = ""
        if tag == "img":
            self.images.append(a)

    def handle_endtag(self, tag):
        if tag == "button" and self._button is not None:
            self.buttons.append(self._button.strip())
            self._button = None
        if tag == "a" and self._link is not None:
            self.link_texts.append(self._link.strip())
            self._link = None
        if tag in self.stack:
            while self.stack and self.stack.pop() != tag:
                pass

    def handle_data(self, data):
        if self._button is not None:
            self._button += data
        if self._link is not None:
            self._link += data


def structure(html: str) -> None:
    page = Page()
    page.feed(html)
    check(page.html_lang == "en", "the page does not declare its language")
    check(page.headings.count(1) == 1, f"expected one h1, found {page.headings.count(1)}")
    for before, after in zip(page.headings, page.headings[1:]):
        check(after <= before + 1, f"heading level jumps from h{before} to h{after}")
    duplicates = {i for i in page.ids if page.ids.count(i) > 1}
    check(not duplicates, f"duplicate ids: {sorted(duplicates)}")

    for href in page.links:
        if href.startswith("#"):
            check(href[1:] in page.ids, f"link to a missing place on the page: {href}")
        elif not href.startswith(("https://", "mailto:")):
            check((SITE / href.split("?")[0].split("#")[0]).exists(), f"link to a missing file: {href}")
    for tag, src in page.loads:
        check(not re.match(r"(https?:)?//", src), f"<{tag}> loads from another site: {src}")
        check((SITE / src.split("?")[0]).exists(), f"<{tag}> points at a missing file: {src}")

    for control in page.controls:
        named = control["in_label"] or control["aria"] or (control["id"] in page.label_for)
        check(bool(named), f"a form control has no label: {control}")
    check(all(page.buttons), "a button has no text")
    vague = {"here", "click here", "link", "more", "read more"}
    check(not [t for t in page.link_texts if t.lower() in vague or not t], "a link has no text or a vague one")
    check(all(image.get("alt") is not None for image in page.images), "an image has no alt attribute")
    check('aria-live="polite"' in html, "the live region is missing")
    check("autoplay" not in html, "something is set to play by itself")


def privacy() -> None:
    # The one lecture the demo plays from YouTube is named on the page on purpose; no other
    # lecture or video id may appear, and none at all in the rated pairs.
    lecture = json.loads((SITE / "assets" / "media" / "lecture.json").read_text(encoding="utf-8"))
    video = lecture["video"]
    published = [SITE / "index.html", *sorted((SITE / "data").glob("*.json")), *sorted((SITE / "assets" / "js").glob("*.js"))]
    for path in published:
        text = path.read_text(encoding="utf-8")
        ids = {m.group(1) for m in re.finditer(r"__([A-Za-z0-9_-]{11})", text)}
        check(not ids, f"{path.name}: lecture ids {sorted(ids)}")
        links = {m.group(1) for m in re.finditer(r"(?:v=|/embed/|youtu\.be/)([A-Za-z0-9_-]{11})", text)}
        check(links <= {video}, f"{path.name}: links to other videos {sorted(links - {video})}")
        check("Lecturer said" not in text and "On-screen text (OCR)" not in text, f"{path.name}: transcript or OCR from the dataset")
    pairs_text = (SITE / "data" / "pairs.json").read_text(encoding="utf-8")
    check(video not in pairs_text, "the rated pairs carry a video id")
    pairs = json.loads(pairs_text)
    for pair in pairs:
        check(set(pair["raters"]) <= {"a", "b", "tie"} and len(pair["raters"]) == 4, "rater field is not four pseudonymous choices")
        for clip in pair["audio"]:
            check(re.fullmatch(r"assets/media/voice/[0-9a-f]{16}", clip) is not None, f"unexpected audio path {clip}")
            for ext in (".opus", ".mp3"):
                check((SITE / (clip + ext)).exists(), f"missing study recording {clip}{ext}")

    # Media: the paper's own figures (each with alt text, and a credit where a lecture slide shows),
    # the raters' study recordings, the lecture demo's descriptions, the preview image. No video.
    figures = json.loads((SITE / "assets" / "img" / "paper" / "figures.json").read_text(encoding="utf-8"))
    allowed = {"og.png"} | {Path(f["src"]).name for f in figures.values()}
    allowed |= {Path(c["audio"]).name for c in lecture["cues"]}
    allowed |= {Path(clip).name + ext for pair in pairs for clip in pair["audio"] for ext in (".opus", ".mp3")}
    media = [p for p in (SITE / "assets").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".mp4", ".mp3", ".webm", ".opus", ".ogg", ".wav"}]
    check({p.name for p in media} <= allowed, f"unexpected media file: {sorted({p.name for p in media} - allowed)}")
    check(not [p for p in media if p.suffix.lower() in {".mp4", ".webm"}], "a video file is in the site")
    html = (SITE / "index.html").read_text(encoding="utf-8")
    for key, fig in figures.items():
        check(len(fig["alt"]) > 40, f"figure {key} has no alt text")
        if fig["src"] in html:
            check('alt="' in html.split(fig["src"], 1)[1][:400], f"figure {key} is shown without alt text")
    check("copyright remains with their publishers" in html, "the page does not credit the slides it shows")
    check(lecture["author"] in html and lecture["title"].replace("&", "&amp;") in html, "the lecture is not credited")
    check("<iframe" not in html, "the video must load only when the visitor presses Play")


def luminance(colour: str) -> float:
    r, g, b = (int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
    lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4  # noqa: E731
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def ratio(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def contrast() -> None:
    css = (SITE / "assets" / "css" / "site.css").read_text(encoding="utf-8")
    blocks = {
        "light": re.search(r":root \{(.*?)\}", css, re.S).group(1),
        "dark": re.search(r':root\[data-theme="dark"\] \{(.*?)\}', css, re.S).group(1),
        "yellow on black": re.search(r':root\[data-theme="yb"\] \{(.*?)\}', css, re.S).group(1),
        "black on white": re.search(r':root\[data-theme="hc"\] \{(.*?)\}', css, re.S).group(1),
    }
    system_dark = re.search(r":root:not\(\[data-theme\]\) \{(.*?)\}", css, re.S).group(1)
    tokens = lambda block: dict(re.findall(r"--([a-z-]+):\s*(#[0-9a-fA-F]{6})", block))  # noqa: E731
    check(tokens(system_dark) == tokens(blocks["dark"]), "the system dark theme and the chosen dark theme differ")
    text_pairs = [("ink", "bg"), ("ink", "band"), ("muted", "bg"), ("muted", "band"), ("link", "bg"), ("link", "band"),
                  ("btn-ink", "btn-bg"), ("ad-ink", "ad-bg"), ("mark-ink", "mark")]
    edge_pairs = [("focus", "bg"), ("focus", "band"), ("line", "bg"), ("line", "band"), ("btn-bg", "bg"), ("btn-bg", "band")]
    for name, block in blocks.items():
        t = tokens(block)
        for fg, bg in text_pairs:
            value = ratio(t[fg], t[bg])
            check(value >= 7.0, f"{name}: {fg} on {bg} is {value:.2f}:1, below 7:1")
        for fg, bg in edge_pairs:
            value = ratio(t[fg], t[bg])
            check(value >= 3.0, f"{name}: {fg} against {bg} is {value:.2f}:1, below 3:1")
    print("contrast: every text pair is at least 7:1 and every border or focus pair at least 3:1, in four themes"
          if not any("below" in f for f in failures) else "contrast: see failures")


def main() -> int:
    html = (SITE / "index.html").read_text(encoding="utf-8")
    structure(html)
    privacy()
    contrast()
    for failure in failures:
        print("FAIL", failure)
    print(f"{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
