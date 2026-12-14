"""Read one results page from a SERP provider's JSON into the shape the model scores.

The model was trained on Google pages parsed into ``{"organic": [...], "local": [...], ...}`` with
each organic row holding ``title``, ``snippet``, ``displayed_link``, ``link`` and, for social
results, ``source``; each local row ``title`` and ``address``; other blocks are counted. Each reader
below maps one provider's field names onto that shape and returns ``(params, page)``, where
``params`` holds ``q``, ``uule``, ``device`` and ``start``.

Providers count page blocks (people also ask, related searches, videos) a little differently from
the parser the model was trained with, so a provider's score can differ slightly from the score of
the same page parsed from Google's HTML. The organic results and the local pack, which carry most of
the signal, map one to one.
"""

import base64

FORMATS = ("plain", "valueserp", "serpapi", "dataforseo", "brightdata")


def uule_for(location):
    """Google's ``uule`` for a canonical location name such as "Austin,Texas,United States"."""
    name = ",".join(p.strip() for p in str(location).split(",") if p.strip()).encode("utf-8")
    if len(name) > 255:
        raise ValueError("location name too long")
    raw = b"\x08\x02\x10\x20\x22" + bytes([len(name)]) + name
    return "w " + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _rows(value):
    if isinstance(value, dict):
        for key in ("places", "items", "results"):
            if isinstance(value.get(key), list):
                return value[key]
        return []
    return value if isinstance(value, list) else []


def _organic(rows, title="title", snippet="snippet", shown="displayed_link", link="link", source="source"):
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        row = {
            "title": r.get(title) or "",
            "snippet": r.get(snippet) or "",
            "displayed_link": r.get(shown) or "",
            "link": r.get(link) or "",
        }
        if isinstance(r.get(source), str) and r.get(source):
            row["source"] = r[source]
        out.append(row)
    return out


def _local(rows, title="title", address="address"):
    return [
        {"title": r.get(title) or "", "address": r.get(address) or ""}
        for r in rows
        if isinstance(r, dict)
    ]


def _start(page):
    try:
        return str((int(page) - 1) * 10) if page else "0"
    except (TypeError, ValueError):
        return "0"


def _params(q, location, device, start, uule=None):
    return {
        "q": q or "",
        "uule": uule or (uule_for(location) if location else None),
        "device": "mobile" if str(device or "").lower() in ("mobile", "true", "1") else "desktop",
        "start": start,
    }


def read_plain(data):
    """This package's own format (see README): ``q``, ``location`` or ``uule``, ``device``,
    ``page``, ``organic``, ``local`` and a ``counts`` object for the other blocks."""
    page = {"organic": _organic(_rows(data.get("organic"))), "local": _local(_rows(data.get("local")))}
    for key, n in (data.get("counts") or {}).items():
        page[key] = [{}] * int(n)
    q = data.get("q") or data.get("query")
    params = _params(q, data.get("location"), data.get("device"), _start(data.get("page")), data.get("uule"))
    return params, page


def read_valueserp(data):
    """ValueSERP and SerpWow (``search_parameters`` + ``organic_results``)."""
    sp = data.get("search_parameters") or {}
    info = data.get("search_information") or {}
    page = {
        "organic": _organic(_rows(data.get("organic_results"))),
        "local": _local(_rows(data.get("local_results"))),
        "ads": _rows(data.get("ads")),
        "paa": _rows(data.get("related_questions")),
        "ai_overview": data.get("ai_overviews") or data.get("ai_overview"),
        "top_stories": _rows(data.get("top_stories")),
        "videos": _rows(data.get("inline_videos")),
        "knowledge_graph": data.get("knowledge_graph"),
        "related_searches": _rows(data.get("related_searches")),
        "images": _rows(data.get("inline_images")),
        "shopping": _rows(data.get("inline_shopping")),
    }
    location = sp.get("location") or info.get("location_used")
    params = _params(sp.get("q"), location, sp.get("device"), _start(sp.get("page")), sp.get("uule"))
    return params, page


def read_serpapi(data):
    """SerpApi's Google engine (``search_metadata`` + ``organic_results``)."""
    sp = data.get("search_parameters") or {}
    page = {
        "organic": _organic(_rows(data.get("organic_results"))),
        "local": _local(_rows(data.get("local_results"))),
        "ads": _rows(data.get("ads")),
        "paa": _rows(data.get("related_questions")),
        "ai_overview": data.get("ai_overview"),
        "top_stories": _rows(data.get("top_stories")),
        "videos": _rows(data.get("inline_videos")) or _rows(data.get("video_results")),
        "knowledge_graph": data.get("knowledge_graph"),
        "related_searches": _rows(data.get("related_searches")),
        "images": _rows(data.get("inline_images")),
        "shopping": _rows(data.get("inline_shopping")) or _rows(data.get("shopping_results")),
    }
    location = sp.get("location_used") or sp.get("location_requested") or sp.get("location")
    start = str(sp.get("start") or "0")
    params = _params(sp.get("q"), location, sp.get("device"), start, sp.get("uule"))
    return params, page


#: DataForSEO item ``type`` -> the block it counts as.
_DFS_BLOCKS = {
    "local_pack": "local", "paid": "ads", "people_also_ask": "paa", "ai_overview": "ai_overview",
    "top_stories": "top_stories", "video": "videos", "knowledge_graph": "knowledge_graph",
    "related_searches": "related_searches", "images": "images", "shopping": "shopping",
}


def read_dataforseo(data):
    """DataForSEO's Google Organic "advanced" task result (``tasks[0].result[0].items``)."""
    task = (data.get("tasks") or [{}])[0]
    result = (task.get("result") or [{}])[0] or {}
    info = task.get("data") or {}
    page = {k: [] for k in ("organic", "local", "ads", "paa", "top_stories", "videos",
                            "related_searches", "images", "shopping")}
    page["ai_overview"] = page["knowledge_graph"] = None
    for item in sorted(result.get("items") or [], key=lambda i: i.get("rank_absolute") or 0):
        kind = item.get("type")
        if kind == "organic":
            page["organic"] += _organic([item], snippet="description", shown="breadcrumb", link="url")
        elif kind == "local_pack":
            page["local"].append({"title": item.get("title") or "", "address": item.get("description") or ""})
        elif kind in ("ai_overview", "knowledge_graph"):
            page[kind] = item
        elif kind in _DFS_BLOCKS:
            inner = item.get("items")
            page[_DFS_BLOCKS[kind]] += inner if isinstance(inner, list) and inner else [item]
    location = info.get("location_name") or result.get("location_name")
    keyword = info.get("keyword") or result.get("keyword")
    params = _params(keyword, location, info.get("device"), "0")
    return params, page


def read_brightdata(data):
    """Bright Data's SERP API with parsed JSON (``brd_json=1``: ``general`` + ``organic``)."""
    general = data.get("general") or {}
    organic = data.get("organic") if "organic" in data else data.get("organic_results")
    page = {
        "organic": _organic(_rows(organic), snippet="description", shown="display_link")
        if "organic" in data
        else _organic(_rows(organic)),
        "local": _local(_rows(data.get("snack_pack")), title="name"),
        "ads": _rows(data.get("top_ads")) + _rows(data.get("bottom_ads")),
        "paa": _rows(data.get("people_also_ask")) or _rows(data.get("related_questions")),
        "ai_overview": data.get("ai_overview"),
        "top_stories": _rows(data.get("top_stories")),
        "videos": _rows(data.get("videos")),
        "knowledge_graph": data.get("knowledge") or data.get("knowledge_graph"),
        "related_searches": _rows(data.get("related")) or _rows(data.get("related_searches")),
        "images": _rows(data.get("images")),
        "shopping": _rows(data.get("shopping")),
    }
    params = _params(general.get("query"), general.get("location"), "mobile" if general.get("mobile") else "desktop", "0")
    return params, page


def detect(data):
    """The format name of a parsed JSON document, or None."""
    if not isinstance(data, dict):
        return None
    if "tasks" in data:
        return "dataforseo"
    if "general" in data and ("organic" in data or "organic_results" in data):
        return "brightdata"
    # ValueSERP and SerpWow also send ``search_metadata``; only they send ``request_info``.
    if "request_info" in data and "organic_results" in data:
        return "valueserp"
    if "search_metadata" in data and "organic_results" in data:
        return "serpapi"
    if "search_parameters" in data and "organic_results" in data:
        return "valueserp"
    if "organic" in data and ("q" in data or "query" in data):
        return "plain"
    return None


READERS = {
    "plain": read_plain,
    "valueserp": read_valueserp,
    "serpapi": read_serpapi,
    "dataforseo": read_dataforseo,
    "brightdata": read_brightdata,
}


def read(data, fmt="auto"):
    """``(params, page)`` for one provider response; ``fmt`` names the provider or is ``auto``."""
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    name = detect(data) if fmt == "auto" else fmt
    if name not in READERS:
        raise ValueError("unrecognised results format; pass --format " + "|".join(FORMATS))
    return READERS[name](data)
