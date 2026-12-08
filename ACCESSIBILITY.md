# Accessibility of the AD4Edu page

The research is about blind and low-vision students, so the page is built for them first. This file
says what that means, what has been checked, and how to check it with a screen reader. The target is
WCAG 2.2 level AA.

## What the page does

**For screen-reader users**

- One `h1`, no skipped heading levels, landmarks, a skip link, and a list of the page's sections
  straight after the introduction.
- Everything can be read with JavaScript off. Scripts add the three demos and the rule filters.
- Only native controls: buttons, radio groups, checkboxes, selects, `details`, tables.
- One polite live region announces results in full sentences.
- The page does not talk over a screen reader. In the lecture demo, "Who speaks the description"
  offers *This page, as audio* or *My screen reader*. With the second, the description is sent to the
  live region and the lecture waits until *Continue the lecture* is pressed. The browser's own voice
  is used only by the two "Speak description" buttons of the rating demo, and only when pressed.
- Nothing plays or moves by itself.
- Every chart is drawn from the table that follows it and is hidden from assistive technology. The
  table has a caption and row and column headers.
- The rating demo has single-key shortcuts (`1`, `2`, `A`, `B`, `E`, `N`). They work only while the
  focus is inside the demo and outside text fields, are listed in the demo, and can be switched off
  under Display settings.

**For low-vision users**

- Display settings, behind the "Display" button at the top right (the second stop in the tab order): four colour themes (light, dark, yellow on
  black, black on white), four text sizes up to 200%, and wide line spacing. The choice is saved in
  the browser. Dark mode, increased contrast, forced colours and reduced motion set in the operating
  system are followed.
- Text is 18 px at the normal size, in Atkinson Hyperlegible Next.
- The layout is one column and sized in relative units, so it reflows at 400% zoom.
- Every text colour is at least 7:1 against its background in every theme; borders and the focus
  ring are at least 3:1. The focus ring is 0.2 rem thick with a gap around it.
- Buttons, radio buttons and checkboxes are at least 44 px high.
- Meaning is never carried by colour alone: charts use shapes and labels.

## What has been checked

| check | how | result on 8 December 2026 |
|---|---|---|
| WCAG A and AA rules of axe-core | `tests/a11y.js`, on the page as loaded and after each demo is used | no violations |
| Accessible name of every link and control | `tests/a11y.js` | all 167 named |
| Each demo by keyboard and form events | `tests/a11y.js` | 38 checks pass |
| Colour contrast of all four themes | `tests/test_site.py`, computed from the stylesheet | text at least 7:1, edges at least 3:1 |
| Heading order, labels, link targets, no autoplay | `tests/test_site.py` | pass |
| Layout at double text size in a 640 px window | screenshots, by eye | no clipped text, no sideways scrolling of the page |

axe-core runs here in jsdom, which has no layout engine, so it does not test contrast (the
stylesheet check does) or anything that depends on rendering.

## What has not been checked

**No blind or low-vision person has walked through this page with a screen reader yet.** Automated
checks find a minority of real barriers. Until the walkthrough below has been done, treat the page
as tested by machine only. The page says the same in its accessibility section.

Also not checked: JAWS, TalkBack, Windows forced-colours mode in a real browser, and speech
synthesis voices on each platform.

## Walkthrough for NVDA (Windows, Firefox or Chrome) and VoiceOver (macOS, Safari)

Do each step with the screen switched off or covered. Note anything that is silent, repeated,
confusing, or needs sight.

1. **Load the page.** The title is announced as "AD4Edu: audio description for university
   lectures". Press `Tab` once: "Skip to the main content". Press `Enter`; reading continues at the
   heading "AD4Edu".
2. **Headings.** List the headings (NVDA `Insert+F7`, VoiceOver rotor). There is one level-1
   heading; the level-2 headings match the ten entries of "On this page".
3. **Display settings.** `Tab` to "Display settings" and open it. Choose "Yellow on black" and
   "Largest". Each change is announced. Reload: the choices are kept.
4. **Lecture demo, descriptions off.** Go to "Hear a lecture with descriptions". Set Descriptions to
   Off and press "Play the lecture". You hear the lecturer only. Note what you could not follow.
5. **Descriptions as audio.** Press "Start again", set Descriptions to On, and play. At each pause a
   lower voice describes the slide and the lecturer waits. After the bullets there is no
   description; the status line says why.
6. **Descriptions through your screen reader.** Set "Who speaks the description" to "My screen
   reader" and start again. At each pause your screen reader speaks "Description: …" and the
   lecture stops. Find "Continue the lecture" and press it. Check that nothing is spoken twice and
   that the page's audio voice stays silent.
7. **The clip as text.** Read the list under "The whole clip as text". Each entry starts with a
   time and "Lecturer", "Description" or "No description".
8. **Tables.** In "What the paper found", move through the first table with table navigation
   (`Ctrl+Alt+arrows`). Row and column headers are announced. No chart is announced.
9. **Rating demo.** Go to "Rate descriptions yourself". Read the moment and both descriptions.
   Choose one with the radio buttons and press "Show the result". The result is announced once, as
   sentences, and focus is on it. Press "Next pair"; focus moves to "The moment".
10. **Shortcuts.** In NVDA's focus mode (`Insert+Space`), press `B` inside the demo: description B
    is chosen. Switch the shortcuts off under Display settings and confirm that `B` no longer does
    anything.
11. **Rules.** Go to "The 45-rule standard". Set "How it is checked" to "Checked mechanically". "14
    of 45 rules are shown" is announced. Move through the list by heading level 3.
12. **Scorer.** Go to "Score a description". Pick the second example and press "Score this
    description". The overall score and the low categories are announced, and focus is on the
    result, which contains a table.
13. **Zoom.** With the display back to normal, zoom the browser to 400%. Nothing is cut off, and
    only tables scroll sideways.

Please report what you find at <https://github.com/psychias/ad_for_edu/issues>.
