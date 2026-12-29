"""The public site's own words, fonts, colors and home page order, and what the
editor may change about them.

This file is the same in both repositories (`desk/look.py` here, `engine/look.py` in
courtside-signals); tests in each check it against fixtures/look.css. Only
choices from the lists below ever reach the page: words are escaped, and fonts,
sizes and colors are looked up, so nothing typed can become HTML or CSS.

    text      {id: words}              only the ones that differ from the site's own
    style     {id: {font, size, color, highlight}}
    look      {heading_font, body_font, accent, paper}
    sections  [{id, show}]             every home page section, in order; [] is the site's own order
"""

import html
import re


class LookError(ValueError):
    pass


# id: (what it's called at the desk, part of the site, the site's own words, most characters, its size in CSS or None when only words can change)
TEXTS = {
    "brand": ("Site name", "Top of every page", "Courtside", 24, "22px"),
    "tab_ask": ("First tab", "Top of every page", "Ask", 18, None),
    "tab_season": ("Second tab", "Top of every page", "This season", 18, None),
    "tab_explore": ("Third tab", "Top of every page", "Explore", 18, None),
    "hero_title": ("Main heading", "Home page", "Ask the *game.*", 60, "clamp(44px, 7.5vw, 80px)"),
    "hero_text": ("Line under it", "Home page", "Any NBA stat question in plain English: careers, streaks, records, how rare a night was, where a player scores.", 220, "16px"),
    "hero_button": ("Button", "Home page", "Ask", 14, None),
    "games_title": ("Games heading", "Home page", "Games", 48, None),
    "questions_title": ("Questions heading", "Home page", "Questions of the week", 48, None),
    "headlines_title": ("Headlines heading", "Home page", "Today's headlines, as questions", 48, None),
    "stories_title": ("Stories heading", "Home page", "Stories from the numbers", 48, None),
    "examples_title": ("Examples heading", "Home page", "What you can ask", 48, None),
    "season_title": ("Heading", "This season page", "This season", 60, "clamp(40px, 6vw, 60px)"),
    "season_text": ("Line under it", "This season page", "Where every team and star stands today.", 220, None),
    "explore_title": ("Heading", "Explore page", "Explore", 60, "clamp(40px, 6vw, 60px)"),
    "explore_text": ("Line under it", "Explore page", "The long view: stories the numbers tell, the best primes ever, any two shooters side by side, and the records that could fall.", 260, None),
}

SECTIONS = {"games": "Games", "ask": "Heading and question box", "questions": "Questions of the week", "notes": "Your notes",
            "headlines": "Headlines", "stories": "Stories and tools", "examples": "What you can ask"}
FIXED = {"ask"}                         # can move, can't be hidden: it's what the site is for

# id: (name, kind, what Google Fonts calls it, CSS fallback)
FONTS = {
    "source-serif": ("Source Serif", "Serif", "Source+Serif+4:opsz,wght@8..60,500;8..60,600;8..60,700", '"Source Serif 4", Georgia, serif'),
    "playfair": ("Playfair Display", "Serif", "Playfair+Display:ital,wght@0,500;0,600;0,700;1,600", '"Playfair Display", Georgia, serif'),
    "fraunces": ("Fraunces", "Serif", "Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;0,9..144,700;1,9..144,600", '"Fraunces", Georgia, serif'),
    "lora": ("Lora", "Serif", "Lora:ital,wght@0,400;0,500;0,600;0,700;1,600", '"Lora", Georgia, serif'),
    "merriweather": ("Merriweather", "Serif", "Merriweather:ital,wght@0,400;0,700;1,700", '"Merriweather", Georgia, serif'),
    "roboto-slab": ("Roboto Slab", "Serif", "Roboto+Slab:wght@400;500;600;700", '"Roboto Slab", Georgia, serif'),
    "plex-sans": ("IBM Plex Sans", "Sans", "IBM+Plex+Sans:wght@400;500;600;700", '"IBM Plex Sans", "Segoe UI", sans-serif'),
    "inter": ("Inter", "Sans", "Inter:wght@400;500;600;700", '"Inter", "Segoe UI", sans-serif'),
    "space-grotesk": ("Space Grotesk", "Sans", "Space+Grotesk:wght@400;500;600;700", '"Space Grotesk", "Segoe UI", sans-serif'),
    "archivo": ("Archivo", "Sans", "Archivo:ital,wght@0,400;0,500;0,600;0,700;1,600", '"Archivo", "Segoe UI", sans-serif'),
    "barlow-condensed": ("Barlow Condensed", "Tall", "Barlow+Condensed:ital,wght@0,400;0,500;0,600;0,700;1,600", '"Barlow Condensed", "Arial Narrow", sans-serif'),
    "oswald": ("Oswald", "Tall", "Oswald:wght@400;500;600;700", '"Oswald", "Arial Narrow", sans-serif'),
    "bebas": ("Bebas Neue", "Tall", "Bebas+Neue", '"Bebas Neue", "Arial Narrow", sans-serif'),
}
SIZES = {"smaller": ("Smaller", 0.8), "normal": ("Normal", 1.0), "larger": ("Larger", 1.2), "largest": ("Largest", 1.4)}
COLORS = {"ink": ("Black", "--text"), "muted": ("Gray", "--muted"), "accent": ("Main color", "--accent"), "brass": ("Gold", "--accent-2")}
OWN_COLOR = {"hero_text": "muted"}      # everything else is ink
HIGHLIGHTS = {"italic": "Slanted, in the main color", "color": "In the main color", "plain": "Like the rest"}
ACCENTS = {"#17573f": "Green", "#1f4e8c": "Blue", "#1d2f5e": "Navy", "#8c2f1b": "Rust", "#7a1f3d": "Burgundy", "#5b3a8c": "Purple", "#b3400e": "Orange", "#2b2f33": "Charcoal"}
PAPERS = {"paper": ("Warm paper", None), "white": ("White", {"--bg": "#ffffff", "--raised": "#f7f7f6", "--row-alt": "#f7f7f6", "--border": "#e3e3e0"}),
          "cool": ("Cool gray", {"--bg": "#f1f4f6", "--raised": "#f7f9fa", "--row-alt": "#f7f9fa", "--border": "#d9dfe3"}),
          "cream": ("Cream", {"--bg": "#faf3e3", "--raised": "#fdf9ef", "--row-alt": "#fdf9ef", "--border": "#e8dcc0"})}
OWN = {"heading_font": "source-serif", "body_font": "plex-sans", "accent": "#17573f", "paper": "paper"}
EMPTY = {"text": {}, "style": {}, "look": {}, "sections": []}


# ---------------------------------------------------------------- checking

def clean(given):
    """What was asked for, without anything that's the site's own already. Raises LookError on a choice that isn't offered."""
    given = given or {}
    text, style, look = {}, {}, {}
    for id, words in (given.get("text") or {}).items():
        if id not in TEXTS:
            raise LookError("There's no text like that on the site.")
        name, _, own, most, _ = TEXTS[id]
        words = re.sub(r"\s+", " ", str(words or "")).strip()
        if len(words) > most:
            raise LookError(f"\u201c{name}\u201d is {len(words)} characters; the most is {most}.")
        if words and words != own:
            text[id] = words                                # emptied: back to the site's own
    for id, s in (given.get("style") or {}).items():
        if id not in TEXTS or not TEXTS[id][4]:
            raise LookError("That text only takes new words.")
        s = {k: v for k, v in (s or {}).items() if v}
        for k, known in (("font", FONTS), ("size", SIZES), ("color", COLORS), ("highlight", HIGHLIGHTS)):
            if k in s and s[k] not in known:
                raise LookError(f"That {k} isn't one of the choices.")
        own = {"size": "normal", "color": OWN_COLOR.get(id, "ink"), "highlight": "italic"}
        s = {k: s[k] for k in ("font", "size", "color", "highlight") if k in s and s[k] != own.get(k)}
        if s:
            style[id] = s
    for k, v in (given.get("look") or {}).items():
        if k not in OWN:
            raise LookError("That isn't a setting.")
        v = str(v or "").lower()
        if not v or v == OWN[k]:
            continue
        if k == "accent":
            shades(v)
        elif v not in (PAPERS if k == "paper" else FONTS):
            raise LookError("That isn't one of the choices.")
        look[k] = v
    listed = given.get("sections") or []
    ids = [s.get("id") for s in listed]
    if listed and (len(set(ids)) < len(ids) or set(ids) - set(SECTIONS)):
        raise LookError("The home page's sections don't add up. Reload and try again.")
    sections = [{"id": s["id"], "show": s.get("show") is not False or s["id"] in FIXED} for s in listed]
    if sections:
        sections += [{"id": id, "show": True} for id in SECTIONS if id not in ids]       # one added to the site since
        if [s["id"] for s in sections] == list(SECTIONS) and all(s["show"] for s in sections):
            sections = []
    return {"text": text, "style": style, "look": look, "sections": sections}


def words(site, id):
    return ((site or {}).get("text") or {}).get(id) or TEXTS[id][2]


def order(site):
    return (site or {}).get("sections") or [{"id": id, "show": True} for id in SECTIONS]


def changes(site, before=None):
    """[{id, what, was, now}] in plain words: what `site` changes, against `before` or the site's own."""
    site, before, out = {**EMPTY, **(site or {})}, {**EMPTY, **(before or {})}, []
    for id, (name, part, *_) in TEXTS.items():
        label = f"{part}: {name.lower()}" if name in ("Heading", "Line under it", "Button") else name
        if words(site, id) != words(before, id):
            out.append({"id": f"text.{id}", "what": label, "was": words(before, id).replace("*", ""), "now": words(site, id).replace("*", "")})
        a, b = before["style"].get(id) or {}, site["style"].get(id) or {}
        said = {"font": lambda v: FONTS[v][0] if v else "Same as other text", "size": lambda v: SIZES[v or "normal"][0],
                "color": lambda v: COLORS[v or OWN_COLOR.get(id, "ink")][0], "highlight": lambda v: HIGHLIGHTS[v or "italic"]}
        for k in said:
            if a.get(k) != b.get(k):
                out.append({"id": f"style.{id}.{k}", "what": f"{label}, {k}", "was": said[k](a.get(k)), "now": said[k](b.get(k))})
    names = {"heading_font": ("Heading font", lambda v: FONTS[v][0]), "body_font": ("Text font", lambda v: FONTS[v][0]),
             "accent": ("Main color", lambda v: ACCENTS.get(v, v)), "paper": ("Background", lambda v: PAPERS[v][0])}
    for k, (name, say) in names.items():
        a, b = before["look"].get(k) or OWN[k], site["look"].get(k) or OWN[k]
        if a != b:
            out.append({"id": f"look.{k}", "what": name, "was": say(a), "now": say(b)})
    a, b = order(before), order(site)
    if a != b:
        off = lambda x: [SECTIONS[s["id"]] for s in x if not s["show"]]
        ids = lambda x: [s["id"] for s in x]
        if off(a) != off(b):
            out.append({"id": "sections", "what": "Hidden sections", "was": ", ".join(off(a)) or "None", "now": ", ".join(off(b)) or "None"})
        if ids(a) != ids(b):
            say = lambda x: ", ".join(SECTIONS[i] for i in ids(x))
            out.append({"id": "sections", "what": "Section order", "was": say(a), "now": say(b)})
    return out


# ---------------------------------------------------------------- colors

def _rgb(c):
    return [int(c[i:i + 2], 16) for i in (1, 3, 5)]


def _mix(a, b, share):
    return "#" + "".join(f"{round(x + (y - x) * share):02x}" for x, y in zip(_rgb(a), _rgb(b)))


def contrast(a, b):
    def light(c):
        x = [v / 255 for v in _rgb(c)]
        x = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in x]
        return 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2]
    hi, lo = sorted((light(a), light(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def shades(color):
    """The main color for light and dark screens: ((color, soft), (color, soft)). Refuses one too pale to read."""
    if not re.fullmatch(r"#[0-9a-f]{6}", color):
        raise LookError("Write the color like #17573f.")
    if contrast(color, "#f1f4f6") < 4.5:
        raise LookError("That color is too light to read on the page. Pick a darker one.")
    dark = color
    while contrast(dark, "#0e1412") < 7:
        dark = _mix(dark, "#ffffff", 0.1)
    return (color, _mix("#ffffff", color, 0.1)), (dark, _mix("#141b18", dark, 0.14))


# ---------------------------------------------------------------- the page

def css(site):
    """The style sheet for these choices, to go after the site's own. "" when there are none."""
    site = {**EMPTY, **(site or {})}
    look, out, light = site["look"], [], []
    if look.get("heading_font"):
        light.append(f"--display: {FONTS[look['heading_font']][3]}")
    if look.get("body_font"):
        light += [f"--body: {FONTS[look['body_font']][3]}", f"--label: {FONTS[look['body_font']][3]}"]
    if light:
        out.append(f":root {{ {'; '.join(light)}; }}")
    day, night = [], []
    if look.get("paper"):
        day += [f"{k}: {v}" for k, v in PAPERS[look["paper"]][1].items()]
    if look.get("accent"):
        (a, a_soft), (b, b_soft) = shades(look["accent"])
        day += [f"--accent: {a}", f"--accent-soft: {a_soft}"]
        night += [f"--accent: {b}", f"--accent-soft: {b_soft}"]
    if day:
        out.append(f"@media not all and (prefers-color-scheme: dark) {{ :root {{ {'; '.join(day)}; }} }}")
    if night:
        out.append(f"@media (prefers-color-scheme: dark) {{ :root {{ {'; '.join(night)}; }} }}")
    for id, s in site["style"].items():
        at = f'html [data-edit="{id}"][data-edit]'
        rules = []
        if s.get("font"):
            rules.append(f"font-family: {FONTS[s['font']][3]}")
        if s.get("size"):
            rules.append(f"font-size: calc({TEXTS[id][4]} * {SIZES[s['size']][1]})")
        if s.get("color"):
            rules.append(f"color: var({COLORS[s['color']][1]})")
        if rules:
            out.append(f"{at} {{ {'; '.join(rules)}; }}")
        if s.get("highlight"):
            out.append(f"{at} em {{ font-style: normal; color: {'var(--accent)' if s['highlight'] == 'color' else 'inherit'}; }}")
    return "\n".join(out)


def fonts(site):
    """The Google Fonts address for the fonts these choices add, or None."""
    site = {**EMPTY, **(site or {})}
    used = [site["look"].get("heading_font"), site["look"].get("body_font"), *(s.get("font") for s in site["style"].values())]
    new = [FONTS[f][2] for f in dict.fromkeys(used) if f and f not in (OWN["heading_font"], OWN["body_font"])]
    return "https://fonts.googleapis.com/css2?" + "&".join(f"family={f}" for f in new) + "&display=swap" if new else None


def markup(words):
    """Words for the page: escaped, with *this* set apart."""
    return re.sub(r"\*([^*]+)\*", r"<em>\1</em>", html.escape(words))
