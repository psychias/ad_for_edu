"""The JavaScript scorer on the page must return what the Python components return.

    python tests/scorer_parity.py

Scores both descriptions of all 400 released pairs, plus hand-written edge cases, with the four
mechanical components of the code repository, then runs `tests/scorer_parity.js` over the same
inputs. Any difference above 1e-9 in any category fails. The fixtures hold lecture text, so
they are written to a temporary file and never committed.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
CODE = Path(os.environ.get("AD4EDU_CODE", SITE.parent / "ad_for_edu"))
PREFS = Path(os.environ.get("AD4EDU_PREFS", SITE.parent / "data_anon" / "AD4Edu-Preferences"))
sys.path.insert(0, str(CODE / "src"))

from ad_for_edu.compliance.components.deixis import DeixisResolution  # noqa: E402
from ad_for_edu.compliance.components.length import LengthBudgetRatio  # noqa: E402
from ad_for_edu.compliance.components.style import StyleProperties  # noqa: E402
from ad_for_edu.compliance.components.terminology import TerminologyGrounding  # noqa: E402
from ad_for_edu.data.schema import MomentContext  # noqa: E402

EDGE = [
    ("", "Any slide", 0.5, None),
    ("   ", "Any slide", 0.5, None),
    ("[after] The cursor points to this valve here.", "Venous return: the valve", 0.0, None),
    ("[before] This valve here closes.", "Venous return: the valve", 0.0, False),
    ('The title reads "this slide shows you what was drawn".', "this slide shows", 1.0, None),
    ("As you can see, the slide shows a beautifully drawn circle that was added.", "(no slide text detected)", 0.5, None),
    ("This, that, these and those are here and there.", "(no slide text detected)", 0.5, None),
    ("It is labeled 2024 and is drawn quickly; it was clearly shown.", "2024", 2.0, None),
    ("Naïve Bayes classifier with a café-style diagram – well-designed.", "Naive Bayes", 0.3, None),
    ("word " * 200, "word", 0.0, None),
    ("The is are was.", "x", 0.0, None),
    ("THIS Mitochondrion, HERE.", "mitochondrion", 0.0, None),
]


def fixtures() -> list[dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(next((PREFS / "data").glob("test_human-*.parquet"))).to_pylist()
    out = []
    for row in rows:
        prompt = row["prompt"]

        def field(label: str) -> str | None:
            match = re.search(rf"^{re.escape(label)}:\s*(.*)$", prompt, re.M)
            return match.group(1) if match else None

        pause = field("Pause available after the moment")
        for side in ("option_a", "option_b"):
            out.append(
                {
                    "text": row[side][-1]["content"],
                    "slide_ocr": field("On-screen text (OCR)"),
                    "what_on_screen": field("What is on screen"),
                    "pause_after": float(pause.rstrip("s")) if pause else 0.0,
                    "renders_cursor": None,
                }
            )
    for text, slide, pause, cursor in EDGE:
        out.append({"text": text, "slide_ocr": slide, "what_on_screen": None, "pause_after": pause, "renders_cursor": cursor})
    return out


def main() -> int:
    components = {
        "style": StyleProperties(),
        "terminology": TerminologyGrounding(),
        "length": LengthBudgetRatio(),
        "deixis": DeixisResolution(),
    }
    cases = fixtures()
    assert len(cases) == 800 + len(EDGE), len(cases)
    for case in cases:
        moment = MomentContext(
            slide_ocr=case["slide_ocr"],
            what_on_screen=case["what_on_screen"],
            pause_after=case["pause_after"],
            renders_cursor=case["renders_cursor"],
        )
        expected = {}
        for name, component in components.items():
            expected[name] = component.score(case["text"], moment) if component.applies(moment) else None
        case["expected"] = expected
    # The fixtures must exercise every outcome, or agreement on them proves little.
    for name in components:
        values = {round(c["expected"][name], 3) for c in cases if c["expected"][name] is not None}
        assert len(values) >= 3, f"{name}: the fixtures produce only {sorted(values)}"
    assert any(c["expected"]["deixis"] is None for c in cases), "no fixture leaves deixis out"

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fixtures.json"
        path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
        done = subprocess.run(["node", str(SITE / "tests" / "scorer_parity.js"), str(path)], text=True)
    return done.returncode


if __name__ == "__main__":
    raise SystemExit(main())
