"""SERP poisoning detector v2: score ONE Google results page, with no ranking history.

A poisoned page is a complete, normal-looking results page that is not the real answer to the
search. For city-targeted searches it is almost always results for another city or state. The
model reads only what one fetch has: the query, the requested location, device, page number and
the parsed page, so it can judge a keyword's first-ever search.

It is gradient-boosted trees (LightGBM, 400 trees over 46 page features) exported to plain JSON
in ``weights/poison_model_v2.json.gz``; scoring walks the trees in pure Python.
"""

import gzip
import json
import math
import os
import re

from . import degraded as google_degraded
from . import geo as google_geo
from . import page as pm

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "poison_model_v2.json.gz")

_model = None

PAGE_STARTS = ("0", "10")

HTML_FEATURES = ("html_kb", "n_script", "n_div", "n_a")

COUNT_KEYS = (
    "organic", "local", "ads", "paa", "ai_overview", "top_stories", "videos",
    "knowledge_graph", "related_searches", "images", "shopping",
)

FORUMS = {
    "reddit.com", "quora.com", "facebook.com", "youtube.com", "tiktok.com", "instagram.com",
    "x.com", "twitter.com", "linkedin.com", "pinterest.com", "yelp.com", "nextdoor.com",
    "medium.com", "threads.net", "tripadvisor.com",
}

DIRECTORIES = {
    "yelp.com", "angi.com", "thumbtack.com", "bbb.org", "yellowpages.com", "homeadvisor.com",
    "expertise.com", "mapquest.com", "nextdoor.com", "houzz.com", "porch.com", "manta.com",
    "chamberofcommerce.com", "superpages.com", "birdeye.com", "zocdoc.com", "healthgrades.com",
    "findlaw.com", "avvo.com", "justia.com", "lawyers.com", "martindale.com", "indeed.com",
}

_TOK = re.compile(r"[a-z0-9]+")

FEATURE_NAMES = (
    # the 19 page features of model v1 (page.numeric), same order
    "rel", "geo_title", "has_place", "mobile", "q_words", "near_me", "social_share",
    "titlekey_share", "distinct_share", "n_keys", *["f_" + k for k in pm.FEATS], "citystate_titles",
    # v2 additions
    "page2", "wrong_place", "degraded", "city_any_rate", "other_state_rate", "target_state_rate",
    "q_in_snippet", "q_all_title", "forum_share", "dir_share", "top3_forum", "dup_domain_share",
    "snippet_len", "title_len", "n_organic", "html_kb", "n_script", "n_div", "n_a",
    "c_related", "c_images", "c_shopping", "local_city_rate", "q_has_city", "q_len_chars",
    "brand_like", "gov_edu_share",
)


def _toks(s):
    return _TOK.findall((s or "").lower())


def counts(page):
    page = page or {}
    out = {}
    for k in COUNT_KEYS:
        v = page.get(k)
        out[k] = len(v) if isinstance(v, list) else int(bool(v))
    return out


def html_stats(html):
    if not html:
        return None
    return {
        "bytes": len(html), "n_script": html.count("<script"),
        "n_div": html.count("<div"), "n_a": html.count("<a "),
    }


def features(q, organic, device="desktop", uule=None, start=0, page_counts=None, local=None, html=None):
    q = q or ""
    org = list(organic or [])
    c = page_counts or {}
    rows, keys = pm._page(org)
    base = pm.numeric(q, device or "desktop", uule, rows, keys, {k: c.get(k, 0) for k in pm.FEATS})
    place = google_geo.place_of(uule) or ""
    parts = [x.strip() for x in place.split(",") if x.strip()]
    city = google_geo._norm(parts[0]).strip() if len(parts) >= 2 else ""
    region = None
    if len(parts) >= 2:
        sec = google_geo._norm(parts[1]).strip()
        region = google_geo.REGIONS.get(sec) or (sec if sec in google_geo.REGION_ABBRS else None)
    top = org[:8]
    texts = [
        " ".join([o.get("title") or "", o.get("snippet") or "", o.get("displayed_link") or ""]).lower()
        for o in top
    ]
    n = max(1, len(top))
    city_any = (
        sum(city in t or city.replace(" ", "") in t.replace(" ", "") for t in texts) / n if city else -1
    )
    regs = [google_geo._regions(t) for t in texts]
    other_state = sum(bool(r) and region not in r for r in regs) / n if region else -1
    target_state = sum(region in r for r in regs) / n if region else -1
    qw = [w for w in _toks(q) if w not in pm.STOP and len(w) > 2]
    q_in_snip = (sum(sum(w in t for w in qw) / len(qw) for t in texts) / n) if qw else 1.0
    q_all_title = (sum(all(w in (o.get("title") or "").lower() for w in qw) for o in top) / n) if qw else 1.0
    nk = max(1, len(keys))
    forum = sum(k in FORUMS for k in keys) / nk
    dirs = sum(k in DIRECTORIES for k in keys) / nk
    top3 = sum(k in FORUMS for k in keys[:3]) / 3
    allk = [pm.site_key(o) for o in org[:10]]
    dup = 1 - len(set(allk)) / max(1, len(allk))
    snip = sum(len(o.get("snippet") or "") for o in top) / n
    tlen = sum(len(o.get("title") or "") for o in top) / n
    h = html or {}
    nan = float("nan")
    loc = list(local or [])[:6]
    local_city = (
        sum(city in ((r.get("address") or "") + " " + (r.get("title") or "")).lower() for r in loc) / len(loc)
        if (loc and city) else -1
    )
    brand_like = float(len(qw) <= 3 and sum(qw[0] in k for k in keys[:3]) >= 2) if qw else 0.0
    gov = sum(k.endswith((".gov", ".edu")) for k in keys) / nk
    try:
        wrong_place = float(google_geo.is_wrong_place(q, uule, org, c.get("local", 0)))
    except Exception:  # noqa: BLE001
        wrong_place = 0.0
    try:
        degraded = float(google_degraded.is_degraded(q, org))
    except Exception:  # noqa: BLE001
        degraded = 0.0
    extra = [
        float(str(start or 0) != "0"), wrong_place, degraded, city_any, other_state, target_state,
        q_in_snip, q_all_title, forum, dirs, top3, dup, snip, tlen, len(org),
        (h["bytes"] / 1024) if h else nan, h.get("n_script", nan), h.get("n_div", nan), h.get("n_a", nan),
        c.get("related_searches", 0), c.get("images", 0), c.get("shopping", 0),
        local_city, float(bool(city) and city in q.lower()), len(q), brand_like, gov,
    ]
    return [float(x) for x in base] + [float(x) for x in extra]


def load(path=MODEL_PATH):
    """The model, loaded once per process."""
    global _model
    if _model is None:
        with gzip.open(path, "rt") as fh:
            m = json.load(fh)
        if list(m["features"]) != list(FEATURE_NAMES):
            raise ValueError("feature list does not match this scorer")
        m["uses_html"] = _splits_on(m, HTML_FEATURES)
        _model = m
    return _model


def score(params, page, html=None, model=None):
    """Poisoning score 0..1 for one parsed results page.

    ``params``: q, uule, device, start; ``page``: organic, local and the other blocks
    (see ``formats``); ``html``: the raw page HTML, when there is one."""
    params = params or {}
    page = page or {}
    m = model or load()
    x = features(
        params.get("q"), page.get("organic"), params.get("device") or "desktop",
        params.get("uule"), params.get("start") or 0, counts(page), page.get("local"),
        html_stats(html) if m.get("uses_html", True) else None,
    )
    return score_features(x, m)


def _splits_on(model, names):
    wanted = {FEATURE_NAMES.index(n) for n in names}
    stack = list(model["trees"])
    while stack:
        node = stack.pop()
        if "v" in node:
            continue
        if node["f"] in wanted:
            return True
        stack += (node["l"], node["r"])
    return False


def _leaf(node, x):
    while "v" not in node:
        v = x[node["f"]]
        if v != v:  # NaN: LightGBM's default direction for a missing value
            node = node["l"] if node["dl"] else node["r"]
        else:
            node = node["l"] if v <= node["t"] else node["r"]
    return node["v"]


def score_features(x, model=None):
    m = model or load()
    if not m:
        return None
    z = sum(_leaf(t, x) for t in m["trees"])
    return 1.0 / (1.0 + math.exp(-z))


def threshold(device="desktop", model=None):
    m = model or load()
    if not m:
        return None
    t = m["threshold"]
    return t.get(device or "desktop", t.get("desktop")) if isinstance(t, dict) else t


def is_poisoned(value, device="desktop", model=None):
    t = threshold(device, model)
    return value is not None and t is not None and value >= t


def applies(params):
    params = params or {}
    if params.get("tbm") or str(params.get("start") or 0) not in PAGE_STARTS:
        return False
    place = google_geo.place_of(params.get("uule")) or ""
    return len([x for x in place.split(",") if x.strip()]) >= 2
