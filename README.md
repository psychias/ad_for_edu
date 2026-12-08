# AD4Edu project page

The source and the built files of <https://psychias.github.io/ad_for_edu/>, the page for the paper
*AD4Edu: Benchmarking University Lecture Audio Description across Accessibility Standards, Metrics,
and Learner Preferences* ([arXiv 2610.17042](https://arxiv.org/abs/2610.17042)).

The page is plain HTML, CSS and JavaScript with no framework and no build tool beyond one Python
script. It loads nothing from other sites, except the demo lecture from YouTube after the visitor presses Play. GitHub Pages serves this branch from its root.

It is written for screen-reader and low-vision use first. See [ACCESSIBILITY.md](ACCESSIBILITY.md)
for what that means in practice, what has been tested, and how to walk through it with NVDA or
VoiceOver.

## Layout

```
index.html, 404.html          built pages (committed)
assets/css/site.css           one stylesheet, four colour themes
assets/js/site.js             display settings, the live region, the speech strip
assets/js/player.js           the demo lecture player
assets/js/rater.js            "Rate descriptions yourself"
assets/js/scorer.js           the mechanical mode of AD4Edu-Eval, ported from Python
assets/js/rules.js            filters for the rule list
assets/js/charts.js           charts drawn from the tables on the page
assets/media/                 the lecture demo's descriptions and the raters' study recordings
assets/fonts/                 Atkinson Hyperlegible Next and Mono (SIL Open Font License)
assets/img/paper/             the paper's figures, rendered from the paper source with their alt text and captions
data/*.json                   what the build extracted, for inspection and reuse
demo/rating-tool.html         a practice build of the rating tool with one made-up item
source/                       templates, the build script, the demo lecture script
tests/                        checks; see below
```

## Building

```bash
python source/make_figures.py     # renders the paper's figures to assets/img/paper/ (needs PyMuPDF, Pillow)
python source/build.py            # writes index.html, 404.html and data/*.json
python source/build.py --check    # fails if the committed files are out of date
python source/make_audio.py       # lecture-demo descriptions in the rating tool's voice; the raters' study recordings
```

The build reads three things that are not in this branch, and expects them next to this checkout
(or at the paths given in the environment variables):

| what | default location | variable |
|---|---|---|
| the code repository, `main` branch | `../ad_for_edu` | `AD4EDU_CODE` |
| the paper source | `../AD4Edu_Bench_rebuttal` | `AD4EDU_PAPER` |
| a clone of the `Hermeneia/AD4Edu-Preferences` dataset | `../data_anon/AD4Edu-Preferences` | `AD4EDU_PREFS` |

Nothing on the page is typed in from memory:

- The 45 rules come from `rules_for_slides.yaml`, numbered by `rule_applicability.csv`, the same
  numbering the paper prints.
- The 30 rated pairs are a fixed sample of the released `test_human` split: four per rule category
  and six natural pairs, chosen by the hash of the pair id. Only the two descriptions, the one-line
  screen summary, the category, the four pseudonymous rater choices, the two machine choices and the
  mechanical scores are kept. Transcript, slide text and every identifier are dropped, and the build
  fails if any of them reaches the output.
- The tables are parsed from the paper's own `tables/*.tex`, `appendix_D.tex` and `appendix_F.tex`,
  and the abstract from `preprint.tex`.
- The figures, their alt text and their captions come from the paper's `figures/*.tex` wrappers.
  Figures that show a lecture slide keep the paper's credit, and the footer repeats it.
- Every figure quoted in the prose is listed in `source/content.json` and must occur in the paper
  source, or the build fails.

## The demos and their audio

The lecture demo plays one minute of a corpus lecture (`source/lecture_demo.json`) from its
YouTube upload, through the privacy-enhanced player, and only once the visitor presses Play. No
lecture video is copied into this site. The three descriptions are reference descriptions read
from the AD4Edu-SFT release by id, spoken with the rating tool's own synthesiser and voice
(Kokoro, `af_heart`).

The rating demo plays the recordings the four raters heard: `source/make_audio.py` takes them
from the study build of the rating tool (build `12b81f9e`), checks that each text matches the
release, and writes them to `assets/media/voice/` as Opus with an MP3 copy. Nothing is
synthesised again for it.

`make_audio.py` needs ffmpeg and the rating tool's Kokoro set-up, and reads
`../annotation_tool_for_blv` (or `AD4EDU_TOOL`) and `../data_anon/AD4Edu-SFT` (or `AD4EDU_SFT`).

## Tests

```bash
python tests/test_site.py       # structure, links, privacy, colour contrast of every theme
python tests/scorer_parity.py   # the JavaScript scorer against the Python components, 812 descriptions
NODE_PATH=../annotation_tool_for_blv/harness/node_modules node tests/a11y.js   # axe-core and each demo, in jsdom
```

`a11y.js` needs `jsdom`, `axe-core` and `dom-accessibility-api`; the rating tool's harness already
has them installed, which is why `NODE_PATH` points there.

`assets/js/scorer.js` is a port of `src/ad_for_edu/compliance/components/` in the code repository.
Change one only together with the other, and run the parity test.

## Licence

The page's text and code are under Apache 2.0, like the code repository. The typeface is under the
SIL Open Font License (`assets/fonts/OFL.txt`). The descriptions and rater choices shown in the
rating demo come from the `AD4Edu-Preferences` dataset, which is for research use only.
