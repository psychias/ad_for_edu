"""Render the demo lecture clip from `source/demo_lecture.json`.

    python source/make_demo_video.py

Everything in the clip is made here: the slides are drawn with Pillow, the lecturer and the
descriptions are synthesised, and ffmpeg assembles the video. No lecture recording is used.

Writes to `assets/media/`:
    demo.mp4            the lecture, lecturer's voice only
    poster.png          its first frame
    ad/<cue>.mp3        one file per description
    captions.vtt        what the lecturer says
    descriptions.vtt    the descriptions, at the pause they belong to
    demo.json           the timeline the player reads

To use recorded voices, put `<id>.wav` files in `source/voice/` (ids are those of the speech
lines and cues in the JSON). A file found there is used instead of the synthesiser.

Needs ffmpeg and ffprobe on PATH, Pillow, and for synthesis Windows with System.Speech.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SITE = Path(__file__).resolve().parent.parent
OUT = SITE / "assets" / "media"
VOICE = SITE / "source" / "voice"
W, H, FPS = 1280, 720, 10

PAPER, INK, MUTED = (251, 248, 241), (21, 20, 15), (92, 88, 78)
DEMAND, SUPPLY, MARK = (11, 93, 107), (163, 67, 24), (255, 214, 10)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise SystemExit("no usable font found (Segoe UI or Arial)")


def run(*args: str) -> str:
    done = subprocess.run(args, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{args[0]} failed:\n{done.stderr[-1500:]}")
    return done.stdout


def seconds(path: Path) -> float:
    return float(run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)))


def synthesise(text: str, path: Path) -> None:
    """Windows speech synthesis to a WAV file. The text is passed through a file, not the shell."""
    source = path.with_suffix(".txt")
    source.write_text(text, encoding="utf-8")
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.SelectVoiceByHints('Female', 'Adult', 0, [Globalization.CultureInfo]'en-US'); "
        f"$s.SetOutputToWaveFile('{path}'); "
        f"$s.Speak([IO.File]::ReadAllText('{source}', [Text.Encoding]::UTF8)); $s.Dispose()"
    )
    run("powershell", "-NoProfile", "-Command", script)


def voice(ident: str, text: str, work: Path, describer: bool) -> Path:
    """A WAV for one utterance: a recording if one was supplied, otherwise synthesised."""
    recorded = VOICE / f"{ident}.wav"
    if recorded.exists():
        return recorded
    raw = work / f"{ident}.raw.wav"
    synthesise(text, raw)
    out = work / f"{ident}.wav"
    # One installed English voice serves both roles, so the describer is lowered in pitch to
    # be told apart from the lecturer. A second recorded voice makes this unnecessary.
    chain = "asetrate=22050*0.82,aresample=22050,atempo=1.42" if describer else "aresample=22050"
    run("ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af", chain, "-ac", "1", str(out))
    return out


# ----------------------------------------------------------------------------- slides

CHART = dict(x0=210, y0=560, x1=1010, y1=170)
EQUILIBRIUM = (610, 365)


def base(title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((90, 56), title, fill=INK, font=font(46, bold=True))
    draw.line((90, 128, W - 90, 128), fill=INK, width=3)
    return image, draw


def slide_chart() -> Image.Image:
    image, draw = base("The market for coffee")
    c = CHART
    draw.line((c["x0"], c["y0"], c["x0"], c["y1"]), fill=INK, width=4)
    draw.line((c["x0"], c["y0"], c["x1"], c["y0"]), fill=INK, width=4)
    draw.text((c["x0"] - 120, c["y1"] - 46), "Price (CHF per kg)", fill=MUTED, font=font(26))
    draw.text((c["x1"] - 250, c["y0"] + 22), "Quantity (tonnes)", fill=MUTED, font=font(26))
    ex, ey = EQUILIBRIUM
    draw.line((ex - 340, ey - 170, ex + 340, ey + 170), fill=DEMAND, width=7)
    draw.line((ex - 340, ey + 170, ex + 340, ey - 170), fill=SUPPLY, width=7)
    draw.text((ex + 356, ey + 118), "Demand", fill=DEMAND, font=font(30, bold=True))
    draw.text((ex + 356, ey - 196), "Supply", fill=SUPPLY, font=font(30, bold=True))
    draw.ellipse((ex - 13, ey - 13, ex + 13, ey + 13), fill=INK)
    draw.text((ex + 28, ey - 20), "Equilibrium (P = 20, Q = 80)", fill=INK, font=font(28))
    return image


def slide_bullets(shown: int) -> Image.Image:
    image, draw = base("What shifts demand")
    for i, text in enumerate(("Income", "Prices of substitutes", "Tastes")[:shown]):
        y = 220 + i * 120
        draw.rectangle((110, y + 14, 134, y + 38), fill=INK)
        draw.text((170, y - 8), text, fill=INK, font=font(52))
    return image


def slide_equations(result: bool) -> Image.Image:
    image, draw = base("The two curves as equations")
    draw.text((130, 210), "Demand:   Q = 120 − 2P", fill=DEMAND, font=font(54))
    draw.text((130, 320), "Supply:   Q = 4P", fill=SUPPLY, font=font(54))
    if result:
        draw.rectangle((110, 450, 900, 560), fill=MARK)
        draw.text((130, 462), "P* = 20,   Q* = 80", fill=INK, font=font(58, bold=True))
    return image


def cursor(image: Image.Image, at: tuple[float, float]) -> Image.Image:
    out = image.copy()
    x, y = at
    shape = [(0, 0), (0, 38), (10, 29), (18, 46), (25, 43), (17, 26), (30, 26)]
    ImageDraw.Draw(out).polygon([(x + dx, y + dy) for dx, dy in shape], fill=(255, 255, 255), outline=INK, width=3)
    return out


def frame(slide: str, progress: float, line: str) -> Image.Image:
    """The picture `progress` (0 to 1) of the way through speech line `line`."""
    if slide == "chart":
        image = slide_chart()
        if line == "s2":
            start, end = (330.0, 610.0), (EQUILIBRIUM[0] + 4.0, EQUILIBRIUM[1] + 6.0)
            t = min(1.0, progress / 0.35)
            t = t * t * (3 - 2 * t)
            return cursor(image, (start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t))
        return cursor(image, (330.0, 610.0))
    if slide == "bullets":
        return slide_bullets(1 + sum(progress >= mark for mark in (0.42, 0.78)) if progress >= 0.22 else 0)
    if slide == "equations":
        return slide_equations(line == "s5" or progress >= 0.72)
    raise SystemExit(f"unknown slide {slide!r}")


# ----------------------------------------------------------------------------- assembly


def stamp(t: float) -> str:
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"


def main() -> int:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} is required")
    demo = json.loads((SITE / "source" / "demo_lecture.json").read_text(encoding="utf-8"))
    (OUT / "ad").mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        timeline = {"speech": {}, "cues": {}}
        t, segments, lecturer = 0.3, [], []
        for line in demo["speech"]:
            wav = voice(line["id"], line["text"], work, describer=False)
            length = seconds(wav)
            timeline["speech"][line["id"]] = {"start": round(t, 2), "end": round(t + length, 2)}
            segments.append((line, t, t + length))
            lecturer.append((wav, t))
            t += length + line["gap_after"]
        duration = round(t + 0.4, 2)

        for cue in demo["cues"]:
            after = timeline["speech"][cue["after"]]
            entry = {"at": round(after["end"] + 0.1, 2), "audio": None, "seconds": 0.0}
            if cue["text"]:
                wav = voice(cue["id"], cue["text"], work, describer=True)
                target = OUT / "ad" / f"{cue['id']}.mp3"
                run("ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "64k", "-ac", "1", str(target))
                entry.update(audio=f"assets/media/ad/{cue['id']}.mp3", seconds=round(seconds(target), 2))
            timeline["cues"][cue["id"]] = entry

        # The lecturer's track: each utterance placed at its start time.
        inputs, filters = [], []
        for i, (wav, start) in enumerate(lecturer):
            inputs += ["-i", str(wav)]
            filters.append(f"[{i}:a]adelay={int(start * 1000)}:all=1[a{i}]")
        mix = "".join(f"[a{i}]" for i in range(len(lecturer)))
        track = work / "lecturer.wav"
        run(
            "ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex",
            ";".join(filters) + f";{mix}amix=inputs={len(lecturer)}:normalize=0,apad[out]",
            "-map", "[out]", "-t", str(duration), "-ar", "44100", "-ac", "1", str(track),
        )

        # The picture: one frame per tenth of a second, piped to the encoder.
        silent = work / "picture.mp4"
        encoder = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
             "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-tune", "stillimage",
             "-pix_fmt", "yuv420p", "-g", str(FPS * 2), str(silent)],
            stdin=subprocess.PIPE,
        )
        cache: dict[tuple, bytes] = {}
        first = None
        for n in range(int(duration * FPS)):
            now = n / FPS
            line, start, end = next((s for s in reversed(segments) if now >= s[1]), segments[0])
            progress = max(0.0, min(1.0, (now - start) / (end - start)))
            key = (line["slide"], line["id"], round(progress, 2) if line["id"] == "s2" and progress < 0.36 else
                   (sum(progress >= m for m in (0.22, 0.42, 0.72, 0.78))))
            if key not in cache:
                image = frame(line["slide"], progress, line["id"])
                cache[key] = image.tobytes()
                first = first or image
            encoder.stdin.write(cache[key])
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise SystemExit("video encoding failed")
        first.save(OUT / "poster.png", optimize=True)

        run("ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(track), "-c:v", "copy", "-c:a", "aac",
            "-b:a", "72k", "-movflags", "+faststart", "-shortest", str(OUT / "demo.mp4"))

    timeline["duration"] = round(seconds(OUT / "demo.mp4"), 2)
    captions = ["WEBVTT", ""]
    for line in demo["speech"]:
        span = timeline["speech"][line["id"]]
        captions += [f"{stamp(span['start'])} --> {stamp(span['end'])}", line["text"], ""]
    (OUT / "captions.vtt").write_text("\n".join(captions), encoding="utf-8", newline="\n")
    described = ["WEBVTT", ""]
    for cue in demo["cues"]:
        if cue["text"]:
            at = timeline["cues"][cue["id"]]["at"]
            described += [f"{stamp(at)} --> {stamp(at + 0.4)}", cue["text"], ""]
    (OUT / "descriptions.vtt").write_text("\n".join(described), encoding="utf-8", newline="\n")
    (OUT / "demo.json").write_text(json.dumps(timeline, indent=1) + "\n", encoding="utf-8", newline="\n")

    size = (OUT / "demo.mp4").stat().st_size
    print(f"demo.mp4: {timeline['duration']} s, {size / 1e6:.2f} MB; {len(timeline['cues'])} cues")
    return 0


if __name__ == "__main__":
    sys.exit(main())
