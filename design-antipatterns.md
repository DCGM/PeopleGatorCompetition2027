# Design antipatterns for the competition website

Things that make a page look machine-generated, and what this site does instead.
Check the page against this list before changing its design.

A generic element is a problem when it is a *default*; the same element chosen on
purpose, once, is design. No single item proves anything; several together do.

## Layout

| Don't | Do instead |
|---|---|
| Generic hero: centered headline, subtitle, two buttons, a row of icon "facts" | Left-aligned title and one paragraph next to a real page from the data |
| Icon in a coloured box next to every section heading | Plain headings; type size and spacing carry the hierarchy |
| Icon on every menu item | Text menu; icons only where they are the control (GitHub logo, theme switch) |
| Cards around everything, cards with icon badges and status pills | Plain text, lists and tables; a border only where it groups something |
| Three identical cards in a row | A list or table sized to the content |
| A rule between every section | Whitespace between sections |
| Same padding and gap everywhere | Spacing that follows how much each section weighs |
| Everything centered | Left-aligned text; center only short captions |

## Surface

| Don't | Do instead |
|---|---|
| Same 8–16px radius and soft shadow on every container | Radii by role (inputs 4px, code 6px, images 2px), no decorative shadows |
| Glassmorphism, blurred sticky bars | Solid background with a hairline border |
| Glow, gradient text, purple-to-blue gradients | Flat colours from one small palette |
| Pure #000 / #fff backgrounds | Tinted off-white (paper) and off-black |
| Arrows in every button, hover glow | Plain labels; one primary button per page |

## Type

| Don't | Do instead |
|---|---|
| Inter / system-ui for everything | A serif for headings (fits historical documents) and a separate sans for body |
| Uppercase, letter-spaced "eyebrow" labels | Sentence case, normal tracking |
| Monospace for a "tech" feel | Monospace only for code, file names and field names |
| Uniform weights | Weight as hierarchy |

## Copy and content

| Don't | Do instead |
|---|---|
| Filler verbs ("empower", "unlock", "seamless") and slogan headlines | Say what the task is and what to submit |
| Heading followed by a subtitle that restates it | Go straight to the content |
| Stock illustrations, made-up example data | Real scans and real identifiers (Wikidata, NKČR) |
| "Coming soon" boxes styled as features | Plain status text with the date |
| Numbered lists where order means nothing | Bullets; numbers only for real sequences (the timeline) |

## Behaviour

| Don't | Do instead |
|---|---|
| Fade-in-on-scroll, pulsing dots, transition-all | No decorative motion; only smooth scrolling to anchors |
| Hover effects that are the only sign something is clickable | Links look like links (underlined) |
| Missing focus states | Visible focus outline on every control |

## Sources

- [pixelslop: AI slop pattern catalog](https://cdn.jsdelivr.net/npm/pixelslop@0.3.8/dist/skill/resources/ai-slop-patterns.md)
- [ux-skill wiki: Anti AI slop ban list](https://github.com/Laith0003/ux-skill/wiki/Anti-AI-slop-ban-list)
- [ux-skill wiki: How to detect AI slop in your design](https://github.com/Laith0003/ux-skill/wiki/How-to-detect-AI-slop-in-your-design)
- [The "Built with AI" tell: 12 signals that drop trust in 2026](https://www.utsubo.com/blog/built-with-ai-trust-signals-2026)
- [Inc.: Everyone sees the AI slop on your website](https://www.inc.com/joe-procopio/everyone-sees-the-ai-slop-on-your-website/91439980)
