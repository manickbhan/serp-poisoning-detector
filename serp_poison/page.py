"""Page features shared with detector v1: result relevance, site keys and block counts.

``numeric`` gives the first 19 of the model's 46 inputs, in ``model.FEATURE_NAMES`` order.
``site_key`` names a result by its registrable domain, else its social platform, else its title.
"""

import base64
import re

STOP = set(
    "a an the of for in on at to and or with near me my is are best top how what why who where when do does can i you "
    "your vs from by".split()
)

SOCIAL = {
    "reddit.com",
    "facebook.com",
    "instagram.com",
    "youtube.com",
    "tiktok.com",
    "x.com",
    "twitter.com",
    "quora.com",
    "pinterest.com",
    "linkedin.com",
    "yelp.com",
    "nextdoor.com",
}

HOSTISH = re.compile(r"^(https?://)?([\w-]+(\.[\w-]+)+)(\s|/|›|$)", re.I)

SLD2 = {
    "co.uk",
    "com.au",
    "co.nz",
    "co.za",
    "com.br",
    "co.in",
    "com.mx",
    "co.jp",
    "org.uk",
    "ac.uk",
    "gov.uk",
    "com.sg",
    "com.ar",
    "com.tr",
    "net.au",
    "org.au",
}

PLATFORM = {
    "reddit": "reddit.com",
    "facebook": "facebook.com",
    "instagram": "instagram.com",
    "youtube": "youtube.com",
    "tiktok": "tiktok.com",
    "x": "x.com",
    "twitter": "x.com",
    "linkedin": "linkedin.com",
    "quora": "quora.com",
    "pinterest": "pinterest.com",
    "yelp": "yelp.com",
    "threads": "threads.net",
    "medium": "medium.com",
    "vimeo": "vimeo.com",
    "tripadvisor": "tripadvisor.com",
}

FEATS = (
    "organic",
    "local",
    "ads",
    "paa",
    "ai_overview",
    "top_stories",
    "videos",
    "knowledge_graph",
)

CITY_STATE = re.compile(r"\b[a-z]+, [a-z]{2}\b")


def _toks(s):
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def _reg_domain(host):
    host = host.lower().strip(".")
    for p in ("www.", "m.", "mobile."):
        if host.startswith(p):
            host = host[len(p) :]
    parts = host.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in SLD2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def site_key(row):
    d = (row.get("displayed_link") or "").strip()
    m = HOSTISH.match(d)
    if m:
        return _reg_domain(m.group(2))
    src = (row.get("source") or "").split("·")[0].strip().lower()
    if src:
        return PLATFORM.get(src, src.replace(" ", "") + ".?")
    return "t:" + " ".join(_toks(row.get("title"))[:6])


def uule_place(uule):
    if not uule:
        return None
    t = uule.split(" ", 1)[-1].replace("+", " ").strip()
    try:
        b = base64.urlsafe_b64decode(t + "=" * (-len(t) % 4))
        i = b.find(b"\x22")
        name = b[i + 2 : i + 2 + b[i + 1]].decode("utf-8", "replace") if i >= 0 else ""
    except Exception:  # noqa: BLE001
        return None
    parts = [x.strip() for x in name.split(",") if x.strip()]
    return ", ".join(parts) if len(parts) >= 2 else None


def _page(organic):
    rows = [(site_key(o), (o.get("title") or "")[:60]) for o in (organic or [])[:8]]
    keys = []
    for o in organic or []:
        k = site_key(o)
        if k not in keys:
            keys.append(k)
    return rows, keys[:10]


def numeric(q, device, uule, rows, keys, feats):
    q = q or ""
    qw = [w for w in _toks(q) if w not in STOP and len(w) > 1]
    place = uule_place(uule)
    city = _toks(place.split(",")[0]) if place else []
    titles = [t for _, t in rows]
    tt = [_toks(t) for t in titles[:5]]
    if qw and tt:
        rel = sum(
            sum(any(x.startswith(y[:5]) for x in t) for y in qw) / len(qw) for t in tt
        ) / len(tt)
    else:
        rel = 1.0
    text8 = " ".join(titles[:8]).lower()
    geo = (
        (sum(" ".join(city) in t.lower() for t in titles[:8]) / max(1, len(titles[:8])))
        if city
        else -1
    )
    nk = max(1, len(keys))
    f = feats or {}
    return [
        rel,
        geo,
        float(bool(place)),
        float(device == "mobile"),
        len(qw),
        float("near me" in q.lower()),
        sum(k in SOCIAL for k in keys) / nk,
        sum(k.startswith("t:") for k in keys) / nk,
        len(set(keys)) / nk,
        len(keys),
        *[f.get(k, 0) or 0 for k in FEATS],
        len(CITY_STATE.findall(text8)),
    ]
