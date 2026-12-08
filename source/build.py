"""Build the AD4Edu project page.

    python source/build.py            write index.html, 404.html and data/*.json
    python source/build.py --check    build in memory and fail if the committed files differ

Every number and every description on the page is read from a source file: the rule book of
the code repository, the released preference split, and the tables of the paper. Nothing is
typed in by hand except the prose in `source/content.json`, and each figure quoted in that
prose is checked against the paper source before the page is written.

Sources are found next to this checkout by default; set the environment variables below to
point elsewhere.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
SIBLINGS = SITE.parent

CODE = Path(os.environ.get("AD4EDU_CODE", SIBLINGS / "ad_for_edu"))
PAPER = Path(os.environ.get("AD4EDU_PAPER", SIBLINGS / "AD4Edu_Bench_rebuttal"))
PREFS = Path(os.environ.get("AD4EDU_PREFS", SIBLINGS / "data_anon" / "AD4Edu-Preferences"))

RULES_YAML = CODE / "src" / "ad_for_edu" / "standard" / "resources" / "rules_for_slides.yaml"
PAPER_TEX = ("preprint.tex", "appendix_D.tex", "appendix_F.tex")

CATEGORIES = ("style", "terminology", "length", "deixis", "faithfulness", "non_redundancy")
CATEGORY_LABEL = {
    "style": "Style",
    "terminology": "Terminology",
    "length": "Length",
    "deixis": "Deixis",
    "faithfulness": "Faithfulness",
    "non_redundancy": "Non-redundancy",
}
#: The rule each category's controlled pairs are built on (paper, Table "Offline checks").
ANCHOR_RULE = {
    "style": "cross_cutting_002",
    "terminology": "cross_cutting_004",
    "length": "length_004",
    "deixis": "deixis_001",
    "faithfulness": "cross_cutting_005",
    "non_redundancy": "cross_cutting_001",
}
ROUTE_LABEL = {
    "mechanical": "Checked mechanically",
    "judge": "Checked by a judge model",
    "unscored": "Not scored",
    "penalty": "Enforced across the lecture",
}
FAMILY_LABEL = {
    "cross_cutting": "All content",
    "length": "Length and delivery",
    "slide_text": "Slide text",
    "slide_transition": "Slide transitions",
    "slide_animation": "Slide animations",
    "figure": "Figures",
    "table": "Tables",
    "chart": "Charts",
    "math_typeset": "Typeset mathematics",
    "code": "Code",
    "deixis": "Pointing and deixis",
    "edge_cases": "Edge cases",
    "visual_content": "Visual-content condition",
    "pair_perceptibility": "Preference pairs",
}


class BuildError(SystemExit):
    def __init__(self, message: str) -> None:
        super().__init__(f"build failed: {message}")


def need(condition: bool, message: str) -> None:
    if not condition:
        raise BuildError(message)


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


# --------------------------------------------------------------------------------------
# The rule book
# --------------------------------------------------------------------------------------


def load_rules() -> list[dict]:
    import yaml

    book = yaml.safe_load(RULES_YAML.read_text(encoding="utf-8"))
    # A rule's number is its place in the published rule index, which is the numbering the
    # paper prints. The order of the entries in the YAML file is a different thing.
    with (RULES_YAML.parent / "rule_applicability.csv").open(encoding="utf-8", newline="") as handle:
        index = {row["rule_id"]: int(row["rule_number"]) for row in csv.DictReader(handle)}
    need(set(index) == {raw["id"] for raw in book["rules"]}, "the rule index and the rule book list different rules")
    need(sorted(index.values()) == list(range(1, len(index) + 1)), "the rule index is not a run from 1")
    rules = []
    for raw in sorted(book["rules"], key=lambda raw: index[raw["id"]]):
        number = index[raw["id"]]
        family = re.sub(r"_\d+$", "", raw["id"])
        need(family in FAMILY_LABEL, f"rule family {family!r} has no label")
        route = (raw.get("scoring") or {}).get("route")
        need(route in ROUTE_LABEL, f"{raw['id']}: unknown scoring route {route!r}")
        review = raw.get("blv_review") or {}
        verdicts = [v.get("verdict") for v in review.get("verdicts", [])]
        need(len(verdicts) <= 1, f"{raw['id']}: more than one review verdict")
        cites = [raw.get("citation")] + list(raw.get("citation_extra") or [])
        rules.append(
            {
                "number": number,
                "id": raw["id"],
                "family": family,
                "tag": raw["tag"],
                "route": route,
                "text": " ".join(str(raw["rule"]).split()),
                "citations": [split_citation(c) for c in cites if c],
                "basis": " ".join(str(raw.get("basis") or "").split()) or None,
                "unscored_reason": (raw.get("scoring") or {}).get("unscored_reason"),
                "verdict": verdicts[0] if verdicts else None,
            }
        )
    # Content guards: the set is the published one, not merely a list of the right length.
    need(len(rules) == 45, f"expected 45 rules, found {len(rules)}")
    need(len({r["id"] for r in rules}) == 45, "duplicate rule id")
    need(Counter(r["tag"] for r in rules) == {"DOC": 24, "PROV": 21}, "DOC/PROV split changed")
    routes = Counter(r["route"] for r in rules)
    need(
        routes == {"mechanical": 14, "judge": 17, "unscored": 12, "penalty": 2},
        f"scoring routes changed: {dict(routes)}",
    )
    need(sum(1 for r in rules if r["verdict"]) == 13, "expected 13 reviewed rules")
    by_id = {r["id"]: r for r in rules}
    for category, rule_id in ANCHOR_RULE.items():
        need(rule_id in by_id, f"anchor rule {rule_id} of {category} is not in the book")
    expected = {"style": 2, "terminology": 4, "length": 12, "deixis": 35, "faithfulness": 5, "non_redundancy": 1}
    for category, number in expected.items():
        got = by_id[ANCHOR_RULE[category]]["number"]
        need(got == number, f"{category}: anchor is rule {got}, the paper says {number}")
    return rules


def split_citation(raw: str) -> dict:
    """`Title · https://…` -> {title, url}. A citation without a link keeps its text."""
    match = re.search(r"https?://\S+", raw)
    if not match:
        return {"title": raw.strip(), "url": None}
    title = raw[: match.start()].rstrip(" ·\u00b7-").strip() or match.group(0)
    return {"title": title, "url": match.group(0).rstrip(").,")}


def rules_html(rules: list[dict]) -> str:
    """The rule list: number, text, one plain line of facts, and the sources on request."""
    items = []
    for r in rules:
        facts = [
            FAMILY_LABEL[r["family"]],
            "documented in a cited source" if r["tag"] == "DOC" else "provisional",
            ROUTE_LABEL[r["route"]].lower(),
        ]
        if r["verdict"]:
            facts.append(f"reviewer's verdict: {r['verdict']}")
        cites = "".join(
            f'<li><a href="{esc(c["url"])}">{esc(c["title"])}</a></li>' if c["url"] else f"<li>{esc(c['title'])}</li>"
            for c in r["citations"]
        )
        more = ""
        if cites or r["basis"]:
            basis = f"<p>Basis: {esc(r['basis'])}</p>" if r["basis"] else ""
            sources = f"<ul>{cites}</ul>" if cites else ""
            more = f'<details class="rule-more"><summary>Sources for rule {r["number"]}</summary>{basis}{sources}</details>'
        items.append(
            f'<li class="rule" id="rule-{r["number"]}" data-family="{r["family"]}" data-tag="{r["tag"]}" '
            f'data-route="{r["route"]}" data-reviewed="{"yes" if r["verdict"] else "no"}">'
            f'<h3 class="rule-h">Rule {r["number"]} <code>{esc(r["id"])}</code></h3>'
            f'<p class="rule-text">{esc(r["text"])}</p>'
            f'<p class="rule-facts">{esc("; ".join(facts))}.</p>{more}</li>'
        )
    return "\n".join(items)


def rules_summary_html(rules: list[dict]) -> str:
    rows = []
    for route, label in ROUTE_LABEL.items():
        doc = sum(1 for r in rules if r["route"] == route and r["tag"] == "DOC")
        prov = sum(1 for r in rules if r["route"] == route and r["tag"] == "PROV")
        rows.append([label, doc, prov, doc + prov])
    rows.append(["All rules", sum(r[1] for r in rows), sum(r[2] for r in rows), len(rules)])
    return table(
        "The 45 rules by origin and by how AD4Edu-Eval checks them.",
        ["How the rule is checked", "Documented", "Provisional", "Total"],
        rows,
        "t-rules",
    )


def options_html(pairs: list[tuple[str, str]]) -> str:
    return "".join(f'<option value="{esc(value)}">{esc(label)}</option>' for value, label in pairs)


# --------------------------------------------------------------------------------------
# The rated pairs
# --------------------------------------------------------------------------------------

LECTURE_ID = re.compile(r"__[A-Za-z0-9_-]{11}")
PAIR_KEYS = {"n", "type", "category", "stratum", "screen", "a", "b", "compliant", "raters", "mech", "machines", "audio"}
PER_CATEGORY = 4
NATURAL = 6
MAX_WORDS = 60


def description(option: list[dict]) -> str:
    need(option[-1]["role"] == "assistant", "option does not end with the description")
    return " ".join(option[-1]["content"].split())


def on_screen(prompt: str) -> str | None:
    match = re.search(r"^What is on screen:\s*(.+)$", prompt, re.M)
    return " ".join(match.group(1).split()) if match else None


def order(row: dict) -> str:
    return hashlib.sha256(row["pair_id"].encode()).hexdigest()


def pair_key(pair_id: str) -> str:
    """The name a pair is published under: a hash, so no lecture id leaves the building."""
    return hashlib.sha256(pair_id.encode()).hexdigest()[:16]


def rated_rows() -> list[dict]:
    import pyarrow.parquet as pq

    files = sorted((PREFS / "data").glob("test_human-*.parquet"))
    need(len(files) == 1, f"expected one test_human parquet in {PREFS / 'data'}, found {len(files)}")
    rows = pq.read_table(files[0]).to_pylist()
    need(len(rows) == 400, f"expected 400 rated pairs, found {len(rows)}")
    need(len({r["pair_id"] for r in rows}) == 400, "duplicate pair id in the rated split")
    return rows


def rated_sample(rows: list[dict] | None = None) -> list[dict]:
    """Four pairs per rule category and six natural pairs, chosen by the hash of the pair id."""
    rows = rows if rows is not None else rated_rows()

    def usable(row: dict) -> bool:
        a, b = description(row["option_a"]), description(row["option_b"])
        return bool(on_screen(row["prompt"])) and max(len(a.split()), len(b.split())) <= MAX_WORDS

    chosen: list[dict] = []
    for category in CATEGORIES:
        pool = sorted((r for r in rows if r["axis"] == category and usable(r)), key=order)
        need(len(pool) >= PER_CATEGORY, f"too few usable {category} pairs")
        chosen += pool[:PER_CATEGORY]
    natural = sorted((r for r in rows if r["stratum"] == "natural_decided" and usable(r)), key=order)
    chosen += natural[:NATURAL]
    return sorted(chosen, key=order)


def load_pairs() -> list[dict]:
    rows = rated_rows()
    audio_path = SITE / "source" / "pair_audio.json"
    need(audio_path.exists(), "run source/make_audio.py first")
    audio = json.loads(audio_path.read_text(encoding="utf-8"))

    machines = {}
    for name in ("claude-opus-5", "gpt-5.6-terra-pro"):
        path = PREFS / f"machine_labels_{name}.jsonl"
        labels = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        need(len(labels) == 400, f"{path.name}: expected 400 labels")
        machines[name] = {label["pair_id"]: label for label in labels}

    def compliant_side(pair_id: str) -> str | None:
        """The side built to follow the rule. In the released files it is side `a` of every
        controlled pair; that is checked against the answer key the label files carry, where
        `side` is the side a labeller chose and `compliant` says whether that was the right one."""
        controlled = False
        for labels in machines.values():
            label = labels[pair_id]
            if label["stratum"] != "controlled":
                need(label["compliant"] is None, f"{pair_id}: a natural pair carries a compliance flag")
                continue
            controlled = True
            if label["side"] in {"a", "b"}:
                need(label["compliant"] is (label["side"] == "a"), f"{pair_id}: side a is not the compliant side")
        return "a" if controlled else None

    def machine_choice(name: str, pair_id: str) -> str:
        side = machines[name][pair_id]["side"]
        need(side in {"a", "b", "tie"}, f"{name}: unexpected choice {side!r} for {pair_id}")
        return side

    def clip_pair(pair_id: str) -> list[str]:
        clips = audio.get(pair_key(pair_id))
        need(bool(clips), f"no study audio for a sampled pair; run source/make_audio.py")
        for clip in clips.values():
            for ext in ("opus", "mp3"):
                need((SITE / "assets" / "media" / "voice" / f"{clip}.{ext}").exists(), f"missing audio file {clip}.{ext}")
        return [clips["a"], clips["b"]]

    pairs = []
    for row in rated_sample(rows):
        raters = [row[f"rater_{i}"] for i in range(1, 5)]
        need(all(v in {"a", "b", "tie"} for v in raters), f"unexpected rater value in {raters}")
        compliant = compliant_side(row["pair_id"])
        need((compliant is None) == (row["axis"] is None), "controlled pair without a compliant side")
        pair = {
            "n": len(pairs) + 1,
            "type": row["type"],
            "category": row["axis"],
            "stratum": "controlled" if row["axis"] else "natural",
            "screen": on_screen(row["prompt"]),
            "a": description(row["option_a"]),
            "b": description(row["option_b"]),
            "compliant": compliant,
            "raters": raters,
            "mech": [round(row["option_a-rating"], 3), round(row["option_b-rating"], 3)],
            "audio": [f"assets/media/voice/{clip}" for clip in clip_pair(row["pair_id"])],
            "machines": {
                "Claude": machine_choice("claude-opus-5", row["pair_id"]),
                "GPT": machine_choice("gpt-5.6-terra-pro", row["pair_id"]),
            },
        }
        # The released files put the compliant description first. Shown that way, "A" would
        # always be the answer, so half of the pairs are turned round, chosen by the pair's hash.
        if int(order(row), 16) % 2:
            turn = {"a": "b", "b": "a", "tie": "tie", None: None}
            pair["a"], pair["b"] = pair["b"], pair["a"]
            pair["mech"].reverse()
            pair["audio"].reverse()
            pair["compliant"] = turn[pair["compliant"]]
            pair["raters"] = [turn[v] for v in pair["raters"]]
            pair["machines"] = {k: turn[v] for k, v in pair["machines"].items()}
        pairs.append(pair)

    # Content guards on what leaves the building.
    blob = json.dumps(pairs, ensure_ascii=False)
    need(not LECTURE_ID.search(blob), "a lecture or video id reached pairs.json")
    need("Lecturer said" not in blob and "On-screen text (OCR)" not in blob, "transcript or OCR reached pairs.json")
    for pair in pairs:
        need(set(pair) == PAIR_KEYS, f"unexpected keys in a pair: {sorted(set(pair) ^ PAIR_KEYS)}")
    counts = Counter(p["category"] for p in pairs)
    need(all(counts[c] == PER_CATEGORY for c in CATEGORIES) and counts[None] == NATURAL, f"sample changed: {counts}")
    first = sum(1 for p in pairs if p["compliant"] == "a")
    need(8 <= first <= 16, f"the compliant description is shown first in {first} of 24 controlled pairs")
    return pairs


def pair_examples_html(pairs: list[dict]) -> str:
    """One pair per category as plain text, for a reader without scripts."""
    out = []
    for category in CATEGORIES:
        pair = next(p for p in pairs if p["category"] == category)
        good, bad = (pair["a"], pair["b"]) if pair["compliant"] == "a" else (pair["b"], pair["a"])
        votes = sum(1 for v in pair["raters"] if v == pair["compliant"])
        other = sum(1 for v in pair["raters"] if v not in {pair["compliant"], "tie"})
        out.append(
            f"<li><h4>{esc(CATEGORY_LABEL[category])}</h4>"
            f"<p>On screen: {esc(pair['screen'])}</p>"
            f"<p>Follows the standard: {esc(good)}</p>"
            f"<p>Breaks the rule: {esc(bad)}</p>"
            f"<p>The four raters: {votes} chose the description that follows the standard, "
            f"{other} chose the other one, {4 - votes - other} found them equal.</p></li>"
        )
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# The paper's tables
# --------------------------------------------------------------------------------------


def detex(cell: str) -> str:
    cell = re.sub(r"\\begin\{tabular\}(\[[^\]]*\])?\{(?:[^{}]|\{[^{}]*\})*\}", "", cell)
    cell = cell.replace(r"\end{tabular}", "").replace(r"\\", " ")
    cell = re.sub(r"\\phantom\{[^{}]*\}", "", cell)
    for _ in range(4):
        cell = re.sub(r"\\textcolor\{[^{}]*\}\{([^{}]*)\}", r"\1", cell)
        cell = re.sub(r"\\(?:textbf|textsc|emph|texttt|phantom)\{([^{}]*)\}", r"\1", cell)
    cell = cell.replace(r"\%", "%").replace("~", " ").replace(r"\ ", " ").replace("$", "")
    cell = cell.replace("--", "\u2013").replace("{", "").replace("}", "")
    return " ".join(cell.split())


def tex_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("%") or "&" not in line or r"\caption" in line or r"\multicolumn" in line:
            continue
        line = re.sub(r"\\\\\s*(\\[a-z]+rule.*)?$", "", line)
        rows.append([detex(cell) for cell in line.split("&")])
    return rows


def table_before_label(text: str, label: str) -> str:
    end = text.index(rf"\label{{{label}}}")
    start = text.rindex(r"\begin{tabular}", 0, end)
    return text[start:end]


def number(cell: str) -> float:
    match = re.search(r"-?\d*\.?\d+", cell)
    need(bool(match), f"no number in table cell {cell!r}")
    return float(match.group(0))


def load_results() -> dict:
    tables = PAPER / "tables"
    read = lambda name: (tables / name).read_text(encoding="utf-8")  # noqa: E731

    validity = []
    for row in tex_rows(read("validity.tex")):
        if len(row) == 6 and "%" in row[1]:
            name = row[0].replace("+ ", "+ ").strip()
            validity.append({"scorer": name, "coverage": number(row[1]), "accuracy": number(row[2])})
    names = [v["scorer"] for v in validity]
    need(len(validity) == 7, f"validity table: expected 7 scorers, found {names}")
    rename = {
        "chrF-to-references": "chrF against the references",
        "Mechanical mode": "AD4Edu-Eval, mechanical mode",
        "Local mode": "AD4Edu-Eval, local mode",
        "LLM-AD-Eval (GPT-5.5)": "LLM-AD-Eval",
        "Rubric alone": "AD4Edu-Eval rubric, alone",
        "+ subscore tie-break": "Rubric, plus category scores as tie-break",
        "+ chrF residue (full cascade)": "Rubric, full cascade",
    }
    for v in validity:
        need(v["scorer"] in rename, f"validity table: unknown scorer {v['scorer']!r}")
        v["scorer"] = rename[v["scorer"]]

    human = []
    for row in tex_rows(read("human-agreement.tex")):
        if len(row) == 5 and row[0] != "Metric":
            human.append({"metric": row[0].replace("\u2013", "-"), "raters": [number(c) for c in row[1:]]})
    need(len(human) == 10, f"human-agreement table: expected 10 metrics, found {len(human)}")

    systems = []
    for row in tex_rows(read("automatic-evaluation.tex")):
        if len(row) == 8 and row[0] != "VLM":
            llm = row[5].split("/")
            systems.append(
                {
                    "model": row[0],
                    "setting": row[1].replace("\u2013", "none"),
                    "chrf": number(row[2]),
                    "bertscore": number(row[3]),
                    "clipscore": number(row[4]),
                    "llm_ad_gpt": number(llm[0]),
                    "llm_ad_llama": number(llm[1]),
                    "mech": number(row[6]),
                    "local": number(row[7]),
                }
            )
    need(len(systems) == 20, f"systems table: expected 20 rows, found {len(systems)}")
    sft, dpo, extra = systems[:9], systems[9:18], systems[18:]
    for s, d in zip(sft, dpo):
        need((s["model"], s["setting"]) == (d["model"], d["setting"]), "SFT and DPO rows are not aligned")
    need("zero-shot" in extra[0]["model"] and "readout" in extra[1]["model"].lower(), "baseline rows moved")
    for group, method in ((sft, "SFT"), (dpo, "DPO"), (extra, "baseline")):
        for row in group:
            row["method"] = method

    rubric = [
        {"system": r[0], "score": number(r[1]), "ci": r[2], "n": int(number(r[3]))}
        for r in tex_rows(read("rubric-mode.tex"))
        if len(r) == 5 and r[0] != "System"
    ]
    need([r["system"] for r in rubric] == ["DPO", "SFT", "Readout"], "rubric table changed")

    appendix = (PAPER / "appendix_F.tex").read_text(encoding="utf-8")
    per_rater = []
    for row in tex_rows(table_before_label(appendix, "tab:percat-perrater")):
        if len(row) == 5 and row[0] not in {"Rule category"}:
            cells = [re.match(r"([\d.]+)\s*\((\d+)\)", c) for c in row[1:]]
            need(all(cells), f"per-rater table: unreadable row {row}")
            per_rater.append(
                {"category": row[0], "share": [float(c.group(1)) for c in cells], "n": [int(c.group(2)) for c in cells]}
            )
    need([r["category"] for r in per_rater][:6] == ["style", "terminology", "length", "deixis", "faithfulness", "non-redundancy"], "per-rater table changed")

    pause = json.loads((PAPER / "figures" / "data" / "pause_distribution.json").read_text(encoding="utf-8"))
    return {
        "validity": validity,
        "human": human,
        "systems": systems,
        "rubric": rubric,
        "per_rater": per_rater,
        "pause": {k: pause[k] for k in ("n_moments", "p50", "p90", "p99")},
    }


def table(caption: str, head: list[str], rows: list[list[object]], ident: str, numeric_from: int = 1) -> str:
    th = "".join(f'<th scope="col">{esc(h)}</th>' for h in head)
    body = []
    for row in rows:
        cells = [f'<th scope="row">{esc(row[0])}</th>']
        for i, cell in enumerate(row[1:], start=1):
            cls = ' class="num"' if i >= numeric_from else ""
            cells.append(f"<td{cls}>{esc(cell)}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    return (
        f'<div class="table-wrap" role="region" aria-labelledby="{ident}-cap" tabindex="0">'
        f'<table id="{ident}"><caption id="{ident}-cap">{esc(caption)}</caption>'
        f"<thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def fmt(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}"


def results_html(results: dict) -> dict[str, str]:
    validity = table(
        "Which scorer prefers the description that follows the standard, on the 250 controlled pairs. "
        "Coverage is the share of pairs a scorer decides; accuracy is measured on the pairs it decides.",
        ["Scorer", "Pairs decided (%)", "Correct on decided pairs (%)"],
        [[v["scorer"], fmt(v["coverage"], 0), fmt(v["accuracy"])] for v in results["validity"]],
        "t-validity",
    )
    sft = [s for s in results["systems"] if s["method"] == "SFT"]
    dpo = [s for s in results["systems"] if s["method"] == "DPO"]
    base = [s for s in results["systems"] if s["method"] == "baseline"]
    rows = [
        [f"{s['model']}, {s['setting']}", fmt(s["mech"], 3), fmt(d["mech"], 3), fmt(d["mech"] - s["mech"], 3), fmt(s["chrf"], 3), fmt(d["chrf"], 3)]
        for s, d in zip(sft, dpo)
    ]
    rows += [[b["model"], fmt(b["mech"], 3), "not trained", "", fmt(b["chrf"], 3), ""] for b in base]
    systems = table(
        "Mechanical-mode compliance and chrF on 516 held-out moments, after supervised fine-tuning (SFT) "
        "and after preference post-training (DPO) of the same model. Scores are averaged over three seeds.",
        ["Model and input", "Compliance, SFT", "Compliance, DPO", "Change", "chrF, SFT", "chrF, DPO"],
        rows,
        "t-systems",
    )
    human = table(
        "Agreement of each metric with each blind or low-vision rater on the pairs the rater decided (%). "
        "50 is chance.",
        ["Metric", "Rater 1", "Rater 2", "Rater 3", "Rater 4"],
        [[h["metric"]] + [fmt(v) for v in h["raters"]] for h in results["human"]],
        "t-human",
    )
    per_rater = table(
        "How often each rater chose the description that follows the standard, by rule category, on the "
        "controlled pairs (% of the pairs the rater decided, with the number of decided pairs).",
        ["Rule category", "Rater 1", "Rater 2", "Rater 3", "Rater 4"],
        [[r["category"]] + [f"{fmt(s)} ({n})" for s, n in zip(r["share"], r["n"])] for r in results["per_rater"]],
        "t-per-rater",
    )
    return {"TABLE_VALIDITY": validity, "TABLE_SYSTEMS": systems, "TABLE_HUMAN": human, "TABLE_PER_RATER": per_rater}


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------


def paper_text() -> str:
    return "\n".join((PAPER / name).read_text(encoding="utf-8") for name in PAPER_TEX)


def check_figures(content: dict) -> None:
    """Every figure the prose quotes must occur in the paper source, digit for digit."""
    text = paper_text().replace(r"\%", "%").replace("\\,", "")
    for figure in content["figures_quoted"]:
        need(figure in text, f"the page quotes {figure!r}, which is not in the paper source")


def versioned(path: str) -> str:
    digest = hashlib.sha1((SITE / path).read_bytes()).hexdigest()[:8]
    return f"{path}?v={digest}"


def render(template: str, values: dict[str, str]) -> str:
    def fill(match: re.Match) -> str:
        key = match.group(1)
        need(key in values, f"the template asks for {{{{{key}}}}}, which the build does not provide")
        return values[key]

    out = re.sub(r"\{\{([A-Z_0-9]+)\}\}", fill, template)
    out = re.sub(r'(href|src)="(assets/(?:css|js)/[^"?]+)"', lambda m: f'{m.group(1)}="{versioned(m.group(2))}"', out)
    return out


def prose(tex: str) -> str:
    """LaTeX prose from the paper as plain text."""
    tex = "\n".join(line for line in tex.splitlines() if not line.lstrip().startswith("%"))
    tex = re.sub(r"\\footnote\{[^{}]*\}", "", tex)
    tex = re.sub(r"\s*\\cite[a-z]*\{[^{}]*\}", "", tex)
    for _ in range(4):
        tex = re.sub(r"\\(?:textbf|textsc|emph|textit|texttt|mbox|rulebadge)\{([^{}]*)\}", r"\1", tex)
    tex = tex.replace("``", "\u201c").replace("''", "\u201d").replace("~", " ").replace("\\%", "%")
    tex = tex.replace("\\&", "&").replace("\\#", "").replace("\\,", " ").replace("--", "\u2013")
    tex = re.sub(r"\\[a-zA-Z]+\s*", "", tex).replace("{", "").replace("}", "").replace("$", "")
    return " ".join(tex.split())


def load_abstract() -> str:
    tex = (PAPER / "preprint.tex").read_text(encoding="utf-8")
    body = tex[tex.index("\\begin{abstract}") + len("\\begin{abstract}") : tex.index("\\end{abstract}")]
    if "\\begin{minipage}" in body:
        body = body[: body.index("\\begin{minipage}")]
    text = prose(body)
    need(text.startswith("Audio description (AD) aims") and text.endswith("."), "the abstract did not parse as expected")
    need(len(text.split()) > 120, "the abstract is suspiciously short")
    return text


def corpus_table_html() -> str:
    tex = (PAPER / "appendix_D.tex").read_text(encoding="utf-8")
    rows = [r for r in tex_rows(table_before_label(tex, "tab:corpus")) if len(r) == 6 and r[0] != "Subject"]
    need(len(rows) == 7 and rows[-1][0] == "Total", f"corpus table: unexpected rows {[r[0] for r in rows]}")
    need(rows[-1][4].replace(",", "") == "2951", "corpus table: the total is not 2,951 moments")
    return table(
        "The corpus by subject. Recordings held out for the system evaluation are in parentheses; "
        "described moments have at least one reference description.",
        ["Subject", "Lecturers", "Recordings", "Hours", "Moments", "Described"],
        rows,
        "t-corpus",
    )


def checks_table_html(by_id: dict) -> str:
    tex = (PAPER / "preprint.tex").read_text(encoding="utf-8")
    block = table_before_label(tex, "tab:metric-map")
    rows = []
    for line in block.splitlines():
        if "&" not in line or line.lstrip().startswith("%") or "Category" in line:
            continue
        cells = [prose(c) for c in re.sub(r"\\\\\s*$", "", line.strip()).split("&")]
        if len(cells) == 3:
            rows.append(cells)
    need(len(rows) == 6, f"offline-checks table: expected six categories, found {len(rows)}")
    out = []
    for (category, anchor, check), key in zip(rows, CATEGORIES):
        number_ = int(re.search(r"\d+", anchor).group(0))
        need(by_id[ANCHOR_RULE[key]]["number"] == number_, f"{category}: the paper anchors rule {number_}")
        out.append([CATEGORY_LABEL[key], f"Rule {number_}", check])
    return table(
        "The offline checks of AD4Edu-Eval, one per rule category, with the rule each category's "
        "controlled pairs are built on. Checks marked mech. run in the mechanical mode; the two marked "
        "local need a small local model.",
        ["Category", "Anchor rule", "Offline check"],
        out,
        "t-checks",
        numeric_from=99,
    )


def load_figures() -> dict:
    path = SITE / "assets" / "img" / "paper" / "figures.json"
    need(path.exists(), "run source/make_figures.py first")
    figures = json.loads(path.read_text(encoding="utf-8"))
    for key, fig in figures.items():
        need((SITE / fig["src"]).exists(), f"figure file missing: {fig['src']}")
        need(len(fig["alt"]) > 40, f"{key}: the figure has no usable alt text")
    return figures


def figure_html(fig: dict, lazy: bool = True) -> str:
    caption = fig["caption"].lstrip(" .")
    loading = ' loading="lazy" decoding="async"' if lazy else ""
    return (
        f'<figure class="fig"><img src="{esc(fig["src"])}" width="{fig["width"]}" height="{fig["height"]}" '
        f'alt="{esc(fig["alt"])}"{loading}>'
        f'<figcaption><strong>{esc(fig["title"])}.</strong> {esc(caption)}</figcaption></figure>'
    )


def figure_list_html(figures: dict, keys: list[str]) -> str:
    return "\n".join(f"<li>{figure_html(figures[key])}</li>" for key in keys)


def build() -> dict[str, str]:
    content = json.loads((SITE / "source" / "content.json").read_text(encoding="utf-8"))
    check_figures(content)
    rules = load_rules()
    pairs = load_pairs()
    results = load_results()
    figures = load_figures()
    by_id = {r["id"]: r for r in rules}

    families = [(f, FAMILY_LABEL[f]) for f in FAMILY_LABEL if any(r["family"] == f for r in rules)]
    scorer_rules = {c: {"number": by_id[i]["number"], "text": by_id[i]["text"]} for c, i in ANCHOR_RULE.items()}
    lecture = json.loads((SITE / "assets" / "media" / "lecture.json").read_text(encoding="utf-8"))
    need(len(lecture["cues"]) >= 2 and lecture["voice"] == "af_heart", "run source/make_audio.py first")

    values = {
        "ABSTRACT": esc(load_abstract()),
        "FIG_PIPELINE": figure_html(figures["pipeline"], lazy=False),
        "FIG_MOMENTS": figure_list_html(figures, ["moment-anatomy-1", "moment-anatomy-2", "moment-biology", "moment-math-1", "moment-math-2", "moment-ml"]),
        "FIG_PLAYER": figure_list_html(figures, ["player-dna", "player-anaphase", "player-transcription", "player-rough-er"]),
        "FIG_TOOL": figure_list_html(figures, ["tool-help", "tool-shortcuts", "tool-item", "tool-answer"]),
        "TABLE_CORPUS": corpus_table_html(),
        "TABLE_CHECKS": checks_table_html(by_id),
        "TABLE_RULES": rules_summary_html(rules),
        "RULES": rules_html(rules),
        "RULE_COUNT": str(len(rules)),
        "FAMILY_OPTIONS": options_html([("", "Any kind of content")] + families),
        "PAIR_EXAMPLES": pair_examples_html(pairs),
        "PAIR_COUNT": str(len(pairs)),
        "PAIRS_JSON": json.dumps(pairs, ensure_ascii=False).replace("</", "<\\/"),
        "SCORER_RULES_JSON": json.dumps(scorer_rules, ensure_ascii=False).replace("</", "<\\/"),
        "DEMO_JSON": json.dumps(lecture, ensure_ascii=False).replace("</", "<\\/"),
        "TRANSCRIPT": transcript_html(lecture),
        "LECTURE_TITLE": esc(lecture["title"]),
        "LECTURE_AUTHOR": esc(lecture["author"]),
        "LECTURE_ABOUT": esc(lecture["about"]),
        "LECTURE_FROM": clock(lecture["start"]),
        "LECTURE_TO": clock(lecture["end"]),
        "LECTURE_LENGTH": str(round(lecture["end"] - lecture["start"])),
        "LECTURE_URL": esc(f"https://www.youtube.com/watch?v={lecture['video']}&t={lecture['start']}s"),
        "BIBTEX": esc(content["bibtex"]),
        "BUILD_DATE": content["updated"],
        **results_html(results),
    }
    out = {
        "index.html": render((SITE / "source" / "pages" / "index.src.html").read_text(encoding="utf-8"), values),
        "404.html": render((SITE / "source" / "pages" / "404.src.html").read_text(encoding="utf-8"), values),
        "data/rules.json": json.dumps(rules, ensure_ascii=False, indent=1) + "\n",
        "data/pairs.json": json.dumps(pairs, ensure_ascii=False, indent=1) + "\n",
        "data/results.json": json.dumps(results, ensure_ascii=False, indent=1) + "\n",
    }
    return out


def clock(seconds: float) -> str:
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
    return f"{seconds // 60}:{seconds % 60:02d}"


def transcript_html(lecture: dict) -> str:
    """The demo as text: around each moment, what the lecturer says and the description."""
    items = []
    for cue in lecture["cues"]:
        stamp = f'<span class="stamp">{clock(cue["at"])}</span> '
        items.append(f'<li class="t-speech">{stamp}<span class="who">Lecturer:</span> \u201c{esc(cue["said"])}\u201d</li>')
        items.append(
            f'<li class="t-ad">{stamp}<span class="who">Description:</span> {esc(cue["text"])}'
            f' <span class="why">Reference description written by {esc(cue["writer"])}.</span></li>'
        )
    return "\n".join(items)


def main() -> int:
    check = "--check" in sys.argv[1:]
    out = build()
    stale = []
    for name, text in out.items():
        path = SITE / name
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    if check and stale:
        raise BuildError(f"out of date, run the build: {', '.join(stale)}")
    print(("checked " if check else "wrote ") + ", ".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
