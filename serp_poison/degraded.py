"""The degraded-page rule: did the organic block ignore most of the query?

Some results pages are complete and normal-looking but match only one word of the query
("james webb space telescope nasa" answered with Webb Wheel, F.W. Webb, Webb County). The model
reads this rule's verdict as one of its inputs (``degraded``). It judges the first 5 organic
results' titles, snippets and links against the query's significant words, with stemming, a few
synonyms, one-typo matches and a navigational exemption.
"""

import re
import statistics
import unicodedata
from typing import Iterable, List, Optional
from urllib.parse import urlsplit

SOURCE_LABEL_HOSTS = {
    "facebook": "www.facebook.com",
    "reddit": "www.reddit.com",
    "instagram": "www.instagram.com",
    "youtube": "www.youtube.com",
    "linkedin": "www.linkedin.com",
    "quora": "www.quora.com",
    "pinterest": "www.pinterest.com",
    "medium": "medium.com",
    "x": "x.com",
    "twitter": "x.com",
    "tiktok": "www.tiktok.com",
    "tiktok - make your day": "www.tiktok.com",
    "substack": "substack.com",
    "stack overflow": "stackoverflow.com",
    "threads": "www.threads.com",
    "lemon8": "www.lemon8-app.com",
    "soundcloud": "soundcloud.com",
    "deviantart": "www.deviantart.com",
    "twitch": "www.twitch.tv",
    "vimeo": "vimeo.com",
}

_SOURCE_LABEL_SEPARATOR = re.compile(r"\s+·\s+")


def source_label_host(source):
    if not isinstance(source, str) or not source.strip():
        return None
    head = _SOURCE_LABEL_SEPARATOR.split(source.replace("\xa0", " ").strip(), 1)[0]
    return SOURCE_LABEL_HOSTS.get(" ".join(head.split()).casefold())


STOPWORDS = frozenset(
    """
    a about an and are as at be best but by can do does for from get how i if
    in into is it its like me my near no not of on or our so than that the
    their them then there these this to top us vs was way we what when where
    which who why will with you your
    """.split()
)

MIN_TERMS = 2

TOP_N = 5

MAX_STRONG = 1

NAV_TOP = 2

NAV_MAX_TITLES = 2

TITLE_MAX_FULL = 2

BARE_MIN = 3

BARE_WORDS = 2

STEM = 5

TYPO_MIN = 5

SQUASH_MIN = 6

DROP_MAX_TERMS = 4

DROP_MAX_MENTIONED = 4

QUALIFIERS = frozenset("today now online free cheap near nearby latest".split())

DROP_MIN_LEN = 4

LOCAL_MIN = 2

RANKING_MIN = 2

RANKING_WORDS = frozenset("best top review reviews".split())

_RANKING = re.compile(
    r"\b(best|top|reviews?|reviewed|rated|ranked|ranking|vs|compared?|comparison|favorites?|tested)\b"
)

_LOCAL_WORDS = re.compile(r"\b(near|nearby|local|locally|locations?|find an?|closest|directions)\b")

_CITY_STATE = re.compile(
    r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)*,? (?:A[LKZR]|C[AOT]|D[EC]|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|"
    r"N[CDEHJMVY]|O[HKR]|PA|RI|S[CD]|T[NX]|UT|V[AT]|W[AIVY])\b"
)

_ZIP = re.compile(r"\b\d{5}\b")

LOCAL_HOSTS = (
    "yelp.", "maps.google.", "tripadvisor.", "angi.", "homeadvisor.", "thumbtack.",
    "yellowpages.", "bbb.org", "mapquest.", "nextdoor.", "groupon.",
)

_WORD = re.compile(r"[^\W_]+", re.UNICODE)

SYNONYMS = {
    "fridge": ("refrigerator",),
    "refrigerator": ("fridge",),
    "tv": ("television",),
    "television": ("tv",),
    "laptop": ("notebook",),
    "notebook": ("laptop",),
    "phone": ("smartphone", "cellphone", "mobile phone", "cell phone"),
    "smartphone": ("phone",),
    "cellphone": ("phone", "smartphone"),
    "car": ("auto", "vehicle", "automobile", "automotive"),
    "auto": ("car", "vehicle", "automotive"),
    "vehicle": ("car",),
    "apt": ("apartment",),
    "apartment": ("apt",),
    "cheap": ("affordable", "budget", "discount", "inexpensive", "low cost", "lowest price"),
    "doctor": ("physician",),
    "physician": ("doctor",),
    "lawyer": ("attorney",),
    "attorney": ("lawyer",),
    "couch": ("sofa",),
    "sofa": ("couch",),
    "sneaker": ("shoe",),
    "movie": ("film",),
    "film": ("movie",),
    "bike": ("bicycle",),
    "bicycle": ("bike",),
    "vet": ("veterinarian", "veterinary"),
    "kid": ("children", "child"),
    "ac": ("air conditioning", "air conditioner"),
    "nyc": ("new york",),
}


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def _words(query: str) -> List[str]:
    return _WORD.findall(_fold(query))


def terms(query: str) -> List[str]:
    out = []
    for word in _words(query):
        if len(word) > 1 and word not in STOPWORDS and word not in out:
            out.append(word)
    return out


def _one_typo(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1 or (
            len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
        )
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1 :] == short for i in range(len(long_)))


def _base(word: str) -> str:
    if len(word) >= 4 and word.endswith("s") and not word.endswith("ss") and not word.isdigit():
        return word[:-1]
    return word


def _synonym_in(word: str, tokens: List[str]) -> bool:
    alternatives = SYNONYMS.get(word) or SYNONYMS.get(_base(word)) or ()
    plain = {t for t in tokens} | {_base(t) for t in tokens} | {t[:-2] for t in tokens if t.endswith("es")}
    for alternative in alternatives:
        parts = alternative.split()
        if len(parts) == 1:
            if alternative in plain:
                return True
        elif any(
            tokens[i : i + len(parts) - 1] == parts[:-1] and _base(tokens[i + len(parts) - 1]) == parts[-1]
            for i in range(len(tokens) - len(parts) + 1)
        ):
            return True
    return False


def covered(words: Iterable[str], row: dict) -> List[str]:
    text = _fold(
        " ".join(str(row.get(key) or "") for key in ("title", "snippet", "link", "displayed_link"))
    )
    tokens = _WORD.findall(text)
    out = []
    for word in words:
        stem = _base(word)[:STEM]
        if any(token.startswith(stem) for token in tokens):
            out.append(word)
            continue
        if _synonym_in(word, tokens):
            out.append(word)
            continue
        if len(word) >= SQUASH_MIN and any(
            word.startswith(token) and "".join(tokens[i : i + 4]).startswith(word)
            for i, token in enumerate(tokens)
        ):
            out.append(word)
            continue
        if len(word) >= TYPO_MIN and any(
            _one_typo(word, token) for token in tokens if token[:1] == word[:1]
        ):
            out.append(word)
    return out


def _host(row: dict) -> str:
    link = str(row.get("link") or "")
    host = (
        urlsplit(link).hostname or ""
        if link.startswith(("http://", "https://"))
        else ""
    )
    if not host or re.search(r"(^|\.)google\.", host):
        # An unresolved /goto link: the displayed link starts with the host.
        shown = re.sub(r"^https?://", "", _fold(str(row.get("displayed_link") or "")).strip())
        host = re.split(r"[\s/›>]", shown, maxsplit=1)[0] if shown else ""
    return host.lower()


def _title_covered(words: Iterable[str], row: dict) -> List[str]:
    return covered(words, {"title": row.get("title")})


def _navigational(words: List[str], rows: List[dict]) -> bool:
    for row in rows[:NAV_TOP]:
        host = _host(row)
        named = [w for w in words if len(w) >= 3 and w in host]
        if not named or len(covered(words, row)) != len(words):
            continue
        if any(
            sum(1 for r in rows if _title_covered([w], r)) <= NAV_MAX_TITLES
            for w in named
        ):
            return True
    return False


def _bare(words: List[str], row: dict) -> bool:
    title = row.get("title") or ""
    return len(terms(title)) <= BARE_WORDS and len(_title_covered(words, row)) == 1


def _titles_degraded(words: List[str], rows: List[dict]) -> bool:
    named_two = sum(1 for row in rows if len(_title_covered(words, row)) >= 2)
    if named_two == 0:
        full = sum(1 for row in rows if len(covered(words, row)) == len(words))
        if full <= (1 if len(words) == 2 else TITLE_MAX_FULL):
            return True
    return (
        len(words) >= 3
        and named_two <= 1
        and sum(1 for row in rows if _bare(words, row)) >= BARE_MIN
    )


def _dropped(words: List[str], rows: List[dict]) -> bool:
    if len(words) > DROP_MAX_TERMS:
        return False
    dropped = 0
    for word in words:
        if word in QUALIFIERS or not word.isalpha():
            continue
        named = sum(1 for row in rows if _title_covered([word], row))
        mentioned = sum(1 for row in rows if covered([word], row))
        if len(words) == 2:
            if len(word) >= DROP_MIN_LEN and named == 0 and mentioned <= DROP_MAX_MENTIONED:
                return True
        elif named == 0 and mentioned <= 1:
            dropped += 1
    return dropped >= 2


def _local(row: dict) -> bool:
    raw = " ".join(str(row.get(key) or "") for key in ("title", "snippet"))
    host = _host(row)
    return bool(
        _LOCAL_WORDS.search(raw.lower())
        or _CITY_STATE.search(raw)
        or _ZIP.search(raw)
        or any(h in host for h in LOCAL_HOSTS)
    )


def _modifiers_ignored(query: str, rows: List[dict]) -> bool:
    words = _words(query)
    phrase = "".join(words)
    if any(phrase in _host(row).replace(".", "").replace("-", "") for row in rows[:NAV_TOP]):
        return False  # "best buy" -> bestbuy.com, "topgolf" -> topgolf.com
    if "near" in words and sum(1 for row in rows if _local(row)) < LOCAL_MIN:
        return True
    if RANKING_WORDS & set(words) and sum(
        1 for row in rows if _RANKING.search(_fold(str(row.get("title") or "")))
    ) < RANKING_MIN:
        return True
    return False


def _top(organic: Optional[list]) -> List[dict]:
    return [row for row in (organic or [])[:TOP_N] if isinstance(row, dict)]


def _significant(query: str) -> List[str]:
    words = terms(query)
    return [w for w in words if not w.isdigit()] or words


_SITE_OPERATOR = re.compile(r"(?:^|\s)site:(\S+)", re.IGNORECASE)


def site_operator_host(query: str) -> Optional[str]:
    match = _SITE_OPERATOR.search(str(query or ""))
    if not match:
        return None
    host = re.sub(r"^https?://", "", match.group(1).lower()).split("/", 1)[0]
    return host.lstrip("*.").removeprefix("www.") or None


def _site_ignored(host: str, rows: List[dict]) -> bool:
    # A wrapped social or forum row shows engagement text as its displayed link
    # ("70+ comments · 3 days ago") and names its site only in ``source``.
    for row in rows:
        for own in (_host(row), source_label_host(row.get("source")) or ""):
            own = own.removeprefix("www.")
            if own == host or own.endswith("." + host):
                return False
    return True


def is_degraded(query: str, organic: Optional[list]) -> bool:
    site = site_operator_host(query)
    if site:
        rows = _top(organic)
        return bool(rows) and _site_ignored(site, rows)
    rows = _top(organic)
    words = _significant(query)
    if not rows or not words:
        return False
    if _modifiers_ignored(query, rows):
        return True
    covs = [len(covered(words, row)) / len(words) for row in rows]
    if len(words) < MIN_TERMS:
        # One word: only a page about one of its stopwords instead.
        return len(_words(query)) > 1 and not any(covs)
    strong = sum(1 for c in covs if c > 0.5)
    one_word = strong <= MAX_STRONG and statistics.median(covs) <= 1 / len(words) + 1e-9
    if not one_word and not _titles_degraded(words, rows) and not _dropped(words, rows):
        return False
    return not _navigational(words, rows)
