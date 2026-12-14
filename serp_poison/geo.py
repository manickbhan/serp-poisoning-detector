"""The wrong-place rule: does a local results page answer for another city or state?

The model reads this rule's verdict as one of its 46 inputs (``wrong_place``). It applies to a
local query (``near me``/``nearby``, the city in the query, or a local pack on the page) whose
target is a city: over the top 8 organic results it counts results that name the target (or the
target's state alone) and results that point to a different state. A page is wrong-place when
under 15 % name the target and at least 35 % (25 % for ``near me``) point elsewhere.

This is the state version of the rule the model was trained with; a later distance-based variant
is not part of model v2's inputs.
"""

import base64
import re
from typing import Iterable, Optional

ON_MAX = 0.15

ELSE_MIN = 0.35

ELSE_MIN_NEAR_ME = 0.25

TOP_N = 8

MIN_RESULTS = 3

US_STATES = {
    "alabama": "al",
    "alaska": "ak",
    "arizona": "az",
    "arkansas": "ar",
    "california": "ca",
    "colorado": "co",
    "connecticut": "ct",
    "delaware": "de",
    "florida": "fl",
    "georgia": "ga",
    "hawaii": "hi",
    "idaho": "id",
    "illinois": "il",
    "indiana": "in",
    "iowa": "ia",
    "kansas": "ks",
    "kentucky": "ky",
    "louisiana": "la",
    "maine": "me",
    "maryland": "md",
    "massachusetts": "ma",
    "michigan": "mi",
    "minnesota": "mn",
    "mississippi": "ms",
    "missouri": "mo",
    "montana": "mt",
    "nebraska": "ne",
    "nevada": "nv",
    "new hampshire": "nh",
    "new jersey": "nj",
    "new mexico": "nm",
    "new york": "ny",
    "north carolina": "nc",
    "north dakota": "nd",
    "ohio": "oh",
    "oklahoma": "ok",
    "oregon": "or",
    "pennsylvania": "pa",
    "rhode island": "ri",
    "south carolina": "sc",
    "south dakota": "sd",
    "tennessee": "tn",
    "texas": "tx",
    "utah": "ut",
    "vermont": "vt",
    "virginia": "va",
    "washington": "wa",
    "west virginia": "wv",
    "wisconsin": "wi",
    "wyoming": "wy",
    "district of columbia": "dc",
}

AU_STATES = {
    "victoria": "vic",
    "new south wales": "nsw",
    "queensland": "qld",
    "western australia": "wa",
    "south australia": "sa",
    "tasmania": "tas",
    "australian capital territory": "act",
    "northern territory": "nt",
}

CA_PROVINCES = {
    "ontario": "on",
    "quebec": "qc",
    "british columbia": "bc",
    "alberta": "ab",
    "manitoba": "mb",
    "saskatchewan": "sk",
    "nova scotia": "ns",
    "new brunswick": "nb",
}

REGIONS = {**US_STATES, **AU_STATES, **CA_PROVINCES}

REGION_ABBRS = frozenset(REGIONS.values())

_GENERIC = frozenset({"near", "best", "cheap", "local", "affordable", "nearby"})

_REGION_RE = {name: re.compile(rf"\b{name}\b") for name in REGIONS}

_ABBR_RE = re.compile(r",\s*([a-z]{2,3})\b|\b([a-z]{2})\s+\d{5}\b")

_ABBR_CASED_RE = re.compile(r",\s*([A-Za-z]{2,3})\b|\b([A-Za-z]{2})\s+\d{5}\b")

_WORD_ABBRS = frozenset({"or", "in", "me", "oh", "hi", "ok", "id", "de", "la", "pa", "ma", "al", "co", "mo"})

_NAMED_RE = re.compile(r"([a-z][a-z .]{2,30}),\s*[a-z]{2}\b")

_SHORT = {"saint": "st", "sainte": "ste", "fort": "ft", "mount": "mt"}


def place_of(uule: Optional[str]) -> Optional[str]:
    if not uule or not uule.startswith("w "):
        return None
    raw = uule[2:].replace(" ", "+")
    try:
        data = base64.b64decode(raw + "=" * (-len(raw) % 4), altchars=b"-_")
    except (ValueError, TypeError):
        return None
    i = data.find(b"\x22")
    if i < 0 or i + 1 >= len(data):
        return None
    return data[i + 2 : i + 2 + data[i + 1]].decode("utf-8", "replace") or None


def canon(text: Optional[str]) -> str:
    return " ".join(_SHORT.get(w, w) for w in _norm(text).split())


def _norm(text: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())


def _regions(text: str, cased: Optional[str] = None) -> set:
    found = {abbr for name, abbr in REGIONS.items() if _REGION_RE[name].search(text)}
    if cased is None:
        for m in _ABBR_RE.finditer(text):
            abbr = m.group(1) or m.group(2)
            if abbr in REGION_ABBRS:
                found.add(abbr)
        return found
    for m in _ABBR_CASED_RE.finditer(cased):
        written = m.group(1) or m.group(2)
        abbr = written.lower()
        if abbr in REGION_ABBRS and (abbr not in _WORD_ABBRS or written.isupper() or m.group(2)):
            found.add(abbr)
    return found


def _query_place(words):
    if (
        len(words) >= 3
        and words[-1] in REGION_ABBRS
        and not (words[-1] == "me" and words[-2] == "near")
    ):
        return words[-2], words[-1]
    return None, None


def _target(query_words, place):
    parts = [p.strip() for p in (place or "").split(",") if p.strip()]
    if len(parts) >= 2:
        city = _norm(parts[0]).strip()
        second = _norm(parts[1]).strip()
        if second in REGIONS:
            return city, REGIONS[second]
        if second in REGION_ABBRS:
            return city, second
        return city, REGIONS.get(city) if len(parts) == 2 else None
    return _query_place(query_words)


def _row_texts(row) -> tuple:
    text = " ".join([row.get("title") or "", row.get("snippet") or "", row.get("displayed_link") or ""])
    return text, text.lower()


def is_wrong_place_for(
    query: str,
    place: Optional[str],
    organic: Iterable[dict],
    local_count: int = 0,
) -> bool:
    rows = list(organic or [])[:TOP_N]
    qn = _norm(query)
    words = qn.split()
    city, region = _target(words, place)
    if not city:
        return False
    city = canon(city)
    near_me = "near me" in qn or "nearby" in qn
    if not (near_me or city in canon(qn) or local_count > 0):
        return False
    if len(rows) < MIN_RESULTS:
        return False
    query_regions = {
        abbr for name, abbr in REGIONS.items() if _REGION_RE[name].search(qn)
    }
    query_words = {w for w in words if len(w) >= 4} - _GENERIC
    city_re = re.compile(rf"\b{re.escape(city)}\b")
    slug = city.replace(" ", "")
    on = other = 0
    for row in rows:
        text, raw = _row_texts(row)
        named = {m.group(1).strip() for m in _NAMED_RE.finditer(raw)}
        if any(n.split()[-1] in query_words for n in named if n):
            on += 1  # a place the query itself names ("coworking marblehead")
            continue
        regs = _regions(raw, text)
        hit = city_re.search(canon(raw)) or slug in raw.replace(" ", "")
        if hit or (region and regs == {region}) or (regs and regs <= query_regions):
            on += 1
        elif regs and (not region or region not in regs) and not (regs & query_regions):
            other += 1
    n = len(rows)
    return on / n < ON_MAX and other / n >= (ELSE_MIN_NEAR_ME if near_me else ELSE_MIN)


def is_wrong_place(query: str, uule: Optional[str], organic: Iterable[dict], local_count: int = 0) -> bool:
    return is_wrong_place_for(query, place_of(uule), organic, local_count)
