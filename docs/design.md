# GUI design notes

The goal is a plain catalogue tool, like a record shop's stock list: dense, legible, list-first, and nothing decorative. It's a utility you use for ten minutes, so the tracks and the decisions about them carry the page.

## What it avoids, and why

Generated interfaces tend to share a look: purple gradients, Inter everywhere, everything in a card, glass panels, cream backgrounds, Instrument Serif headings with one italic word, sparkle icons, pulsing dots, numbered sections, coloured left borders, eyebrow labels, arrows on every button, and made-up stats. Any one of these is fine on its own. Stacked together, they read as unedited. This app uses none of them:

- **Background:** white, with cool grey (`#F3F4F6`) for secondary surfaces. No cream, gradients, glows or glass.
- **Type:** IBM Plex Sans for text and IBM Plex Mono for code and the log. Both are self-hosted (`src/static/fonts`, SIL Open Font License), so the page makes no request to a font CDN. There's no italic display type.
- **Sections:** plain headings (Source, Themes, Check, Review and create) separated by space. Progress is shown once, in a step bar at the top, rather than by numbering every heading.
- **Review:** one tab per theme instead of a stack of expandable cards.
- **Notices:** the demo notice is a neutral grey strip with a thin alpha border. It has no icon and no coloured edge.
- **Copy:** says what happens, in full sentences, and states the demo caveat plainly. It uses no numbers that the app didn't compute.

## Tokens

| Token | Value | Notes |
|---|---|---|
| Ink | `#16181D` | 17.8:1 on white |
| Muted | `#5B616E` | 6.2:1 on white, used for captions |
| Accent | `#C4320A` | Main action, selection and focus only; white text on it is 5.5:1 |
| Surface | `#F3F4F6` | Secondary backgrounds, table headers |
| Line | `rgb(22 24 29 / 0.12)` | Alpha borders, so they blend with any surface |
| Radius | 6px | Buttons and inputs |
| Headings | 1.75 / 1.25 / 1.06 rem, weight 600 | `text-wrap: balance` |

## Small details

- `font-variant-numeric: tabular-nums` on text, so counts and hours don't jitter as they change.
- Buttons shrink to 97% on press, with a short strong ease-out (`cubic-bezier(.22, 1, .36, 1)`). This is switched off under `prefers-reduced-motion`.
- The current step in the step bar has `aria-current="step"`. Finished steps carry a ✓ as well as a colour change, so the bar doesn't depend on colour alone.

## Checks (24 Dec 2026)

- axe-core 4.14 found no WCAG 2.2 A/AA violations on the review step in demo mode. The track tables are drawn on a canvas, which axe can't inspect.
- Keyboard: Tab reaches the mode switch, then the main button, in reading order.
- The browser console shows no errors.
