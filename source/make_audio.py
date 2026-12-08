"""Prepare the audio of the two demos.

    python source/make_audio.py

1. The lecture demo. Reads `source/lecture_demo.json`, takes the chosen reference descriptions
   from the released AD4Edu-SFT data, and speaks them with the rating tool's own synthesiser and
   voice (Kokoro, af_heart, speed 1.0), so the page sounds like the study did. Writes
   `assets/media/lecture/<clip>.mp3` and `assets/media/lecture.json`.

2. The rating demo. Takes the audio the four raters heard from the study build of the rating
   tool (build 12b81f9e, the build shown in the paper). Nothing is synthesised again. Writes
   `assets/media/voice/<clip>.opus` and `.mp3`, and `source/pair_audio.json`, which maps each pair
   (by a hash of its id, so no lecture id is published) to the clips of its two descriptions.

Needs ffmpeg, and for step 1 the rating tool's Kokoro set-up (`kokoro-onnx` and the weights).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
SIBLINGS = SITE.parent
TOOL = Path(os.environ.get("AD4EDU_TOOL", SIBLINGS / "annotation_tool_for_blv"))
SFT = Path(os.environ.get("AD4EDU_SFT", SIBLINGS / "data_anon" / "AD4Edu-SFT"))
PREFS = Path(os.environ.get("AD4EDU_PREFS", SIBLINGS / "data_anon" / "AD4Edu-Preferences"))
os.environ.setdefault("AD4EDU_KOKORO_DIR", str(SIBLINGS / "accesibility_datasets" / "models" / "kokoro"))

STUDY_BUILD = "12b81f9e"
VOICE, SPEED, BITRATE = "af_heart", 1.0, "16k"
MEDIA = SITE / "assets" / "media"
FAMILY = {"gemini-3.1-pro-or": "Gemini 3.1 Pro", "gemini-3.1-pro": "Gemini 3.1 Pro", "gpt-5.5": "GPT-5.5", "claude-sonnet-4.6": "Claude Sonnet 4.6"}


def need(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"make_audio: {message}")


def ffmpeg(*args: str) -> None:
    done = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, text=True)
    need(done.returncode == 0, done.stderr[-800:])


def seconds(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True)
    return round(float(out.stdout), 2)


def to_mp3(source: Path, target: Path) -> None:
    if not target.exists():
        ffmpeg("-i", str(source), "-c:a", "libmp3lame", "-b:a", "40k", "-ac", "1", str(target))


# ------------------------------------------------------------------ the lecture demo

def lecture_demo() -> None:
    sys.path.insert(0, str(TOOL))
    from blv_instrument import tts  # the rating tool's own synthesiser

    need(tts.DEFAULT_VOICE == VOICE, f"the rating tool's voice is {tts.DEFAULT_VOICE}, not {VOICE}")
    config = json.loads((SITE / "source" / "lecture_demo.json").read_text(encoding="utf-8"))
    wanted = set(config["cues"])
    rows = {}
    with (SFT / "gold_eval.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["output_id"] in wanted:
                rows[row["output_id"]] = row
    need(set(rows) == wanted, f"not found in the release: {sorted(wanted - set(rows))}")

    meta = json.loads(urllib.request.urlopen(
        f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={config['video']}&format=json", timeout=30).read())

    out_dir = MEDIA / "lecture"
    out_dir.mkdir(parents=True, exist_ok=True)
    cues = []
    for output_id in config["cues"]:
        row = rows[output_id]
        need(row["emit"] is True and row["ad_text"], f"{output_id} is not a description")
        need(output_id.startswith(config["lecture"] + "#"), f"{output_id} is from another lecture")
        at = float(row["time"])
        need(config["start"] < at < config["end"], f"{output_id} at {at} s is outside the clip")
        opus, _ = tts.synth(row["ad_text"], voice=VOICE, speed=SPEED, bitrate=BITRATE)
        opus = Path(opus)
        clip = opus.stem
        target = out_dir / f"{clip}.mp3"
        to_mp3(opus, target)
        cues.append({
            "id": clip,
            "at": at,
            "type": row["type"],
            "text": row["ad_text"],
            "writer": FAMILY.get(row["family"], row["family"]),
            "said": " ".join(str(row["transcript_window"]).split()),
            "audio": f"assets/media/lecture/{clip}.mp3",
            "seconds": seconds(target),
        })
    cues.sort(key=lambda c: c["at"])
    manifest = {
        "video": config["video"],
        "start": config["start"],
        "end": config["end"],
        "title": meta["title"],
        "author": meta["author_name"],
        "about": config["about"],
        "voice": VOICE,
        "cues": cues,
    }
    (MEDIA / "lecture.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"lecture demo: {len(cues)} descriptions in the voice {VOICE}, from {meta['title']!r}")


# ------------------------------------------------------------------ the rating demo

def pair_key(pair_id: str) -> str:
    return hashlib.sha256(pair_id.encode()).hexdigest()[:16]


def rating_demo() -> None:
    build = TOOL / "build"
    html = (build / f"ad4edu_blv_blv_part1_{STUDY_BUILD}.html").read_text(encoding="utf-8")

    def block(name: str):
        match = re.search(rf'<script type="application/json" id="{name}">(.*?)</script>', html, re.S)
        need(bool(match), f"the study build has no {name} block")
        return json.loads(match.group(1))

    meta = block("ad4edu-meta")
    need(meta["build_id"] == STUDY_BUILD and meta["voice"] == VOICE, f"unexpected study build: {meta}")
    need(block("ad4edu-responses") == [], "the study build carries responses; refusing to read it")
    items = {item["id"]: item for item in block("ad4edu-items")}
    audio = block("ad4edu-audio")
    key = json.loads((build / f"key_blv_part1_{STUDY_BUILD}.json").read_text(encoding="utf-8"))
    need(len(items) == 400 and set(items) == set(key), "the study build and its key list different items")

    voice_dir = MEDIA / "voice"
    voice_dir.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for item_id, entry in key.items():
        item = items[item_id]
        shown = {"A": (item["t1"], item["a1"]), "B": (item["t2"], item["a2"])}
        sides = {}
        for label in ("A", "B"):
            original = entry[f"{label}_is"]
            need(original in {"a", "b"}, f"{item_id}: unexpected side {original!r}")
            sides[original] = shown[label]
        mapping[pair_key(entry["pair_id"])] = {"a": sides["a"], "b": sides["b"]}

    # Only the clips of the pairs the page shows are written.
    import pyarrow.parquet as pq
    rows = pq.read_table(next((PREFS / "data").glob("test_human-*.parquet"))).to_pylist()
    sys.path.insert(0, str(SITE / "source"))
    import build  # the page's own build script decides which pairs are shown
    shown_ids = {pair_key(r["pair_id"]) for r in build.rated_sample(rows)}
    out = {}
    for row in rows:
        k = pair_key(row["pair_id"])
        need(k in mapping, f"pair {row['pair_id']} is not in the study build")
        if k not in shown_ids:
            continue
        clips = {}
        for side in ("a", "b"):
            text, clip = mapping[k][side]
            released = " ".join(row[f"option_{side}"][-1]["content"].split())
            need(" ".join(text.split()) == released, f"{row['pair_id']} side {side}: the study text and the release differ")
            need(clip in audio, f"{row['pair_id']}: clip {clip} missing from the build")
            opus = voice_dir / f"{clip}.opus"
            if not opus.exists():
                opus.write_bytes(base64.b64decode(audio[clip]))
            to_mp3(opus, voice_dir / f"{clip}.mp3")
            clips[side] = clip
        out[k] = clips
    (SITE / "source" / "pair_audio.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"rating demo: the study audio of {len(out)} pairs, {2 * len(out)} clips")


def main() -> int:
    lecture_demo()
    rating_demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
