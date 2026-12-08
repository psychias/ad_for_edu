"""Prepare the paper's figures for the web.

    python source/make_figures.py

Reads the figure wrappers of the paper (`figures/*.tex`), renders each figure they include to a
web-sized image in `assets/img/paper/`, and writes `assets/img/paper/figures.json` with the alt
text and caption the paper itself gives. Nothing about a figure is typed in here.

Needs PyMuPDF (PDF figures) and Pillow.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import fitz
from PIL import Image

SITE = Path(__file__).resolve().parent.parent
PAPER = Path(os.environ.get("AD4EDU_PAPER", SITE.parent / "AD4Edu_Bench_rebuttal"))
OUT = SITE / "assets" / "img" / "paper"
Image.MAX_IMAGE_PIXELS = None

#: wrapper file -> (key on the page, target width in pixels, photographic content)
FIGURES = {
    "corpus-construct-pipeline.tex": ("pipeline", 1920, True),
    "moment-anatomy-1.tex": ("moment-anatomy-1", 1600, True),
    "moment-anatomy-2.tex": ("moment-anatomy-2", 1600, True),
    "moment-biology.tex": ("moment-biology", 1600, True),
    "moment-math-1.tex": ("moment-math-1", 1600, True),
    "moment-math-2.tex": ("moment-math-2", 1600, True),
    "moment-ml.tex": ("moment-ml", 1600, True),
    "ad-player-dna-replication.tex": ("player-dna", 1500, True),
    "ad-player-anaphase.tex": ("player-anaphase", 1500, True),
    "ad-player-transcription.tex": ("player-transcription", 1500, True),
    "ad-player-rough-er.tex": ("player-rough-er", 1500, True),
    "tool-help.tex": ("tool-help", 1300, False),
    "tool-shortcuts.tex": ("tool-shortcuts", 1300, False),
    "tool-item.tex": ("tool-item", 1300, True),
    "tool-answer.tex": ("tool-answer", 1300, False),
}


def braced(text: str, start: int) -> tuple[str, int]:
    """The contents of the brace group opening at `start`, and the index after it."""
    assert text[start] == "{", text[start : start + 20]
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{" and text[i - 1] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
    raise SystemExit("unbalanced braces in a figure wrapper")


def prose(tex: str) -> str:
    """LaTeX prose to plain text. Sentences that only point at another figure are dropped."""
    tex = re.sub(r"[^.]*\\ref\{[^}]*\}[^.]*\.", "", tex)
    for _ in range(4):
        tex = re.sub(r"\\(?:textbf|textsc|emph|textit|texttt|mbox)\{([^{}]*)\}", r"\1", tex)
    tex = tex.replace("``", "\u201c").replace("''", "\u201d").replace("~", " ").replace("\\%", "%")
    tex = tex.replace("\\&", "&").replace("\\#", "#").replace("\\,", " ").replace("--", "\u2013")
    tex = re.sub(r"\\[a-zA-Z]+\s*", "", tex).replace("{", "").replace("}", "")
    return " ".join(tex.split())


def render(source: Path, width: int) -> Image.Image:
    if source.suffix.lower() == ".pdf":
        page = fitz.open(source)[0]
        zoom = width / page.rect.width
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    image = Image.open(source)
    if image.mode in {"RGBA", "LA", "P"}:
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(white, image)
    image = image.convert("RGB")
    if image.width > width:
        image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
    return image


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for wrapper, (key, width, photo) in FIGURES.items():
        tex = (PAPER / "figures" / wrapper).read_text(encoding="utf-8")
        tex = "\n".join(line for line in tex.splitlines() if not line.lstrip().startswith("%"))
        include = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex)
        if not include:
            raise SystemExit(f"{wrapper}: no \\includegraphics")
        tip = tex.find("\\pdftooltip")
        if tip == -1:
            raise SystemExit(f"{wrapper}: no alt text (\\pdftooltip)")
        _, after_graphic = braced(tex, tex.index("{", tip))
        alt, _ = braced(tex, tex.index("{", after_graphic))
        caption, _ = braced(tex, tex.index("{", tex.index("\\caption")))
        title = re.match(r"\s*\\textbf\{([^{}]*)\}", caption)
        if not title:
            raise SystemExit(f"{wrapper}: the caption does not open with a bold title")
        body = caption[title.end() :]

        source = PAPER / include.group(1)
        image = render(source, width)
        if photo:
            name = f"{key}.jpg"
            image.save(OUT / name, "JPEG", quality=84, optimize=True, progressive=True)
        else:
            name = f"{key}.png"
            image.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(OUT / name, "PNG", optimize=True)
        manifest[key] = {
            "src": f"assets/img/paper/{name}",
            "width": image.width,
            "height": image.height,
            "alt": prose(alt),
            "title": prose(title.group(1)).rstrip("."),
            "caption": prose(body),
            "credit": "copyright remains with" in caption,
        }
        print(f"{name:32s} {image.width}x{image.height}  {(OUT / name).stat().st_size / 1024:7.0f} KB")
    # The social preview image: the pipeline figure on a white 1200 x 630 card.
    pipeline = Image.open(OUT / manifest["pipeline"]["src"].rsplit("/", 1)[1]).convert("RGB")
    pipeline.thumbnail((1120, 560), Image.LANCZOS)
    card = Image.new("RGB", (1200, 630), "white")
    card.paste(pipeline, ((1200 - pipeline.width) // 2, (630 - pipeline.height) // 2))
    card.save(SITE / "assets" / "img" / "og.png", optimize=True)

    (OUT / "figures.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    total = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"{len(manifest)} figures, {total / 1e6:.1f} MB in all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
