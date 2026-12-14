"""SERP poisoning detector v2: is this Google results page the real answer to the search?

    from serp_poison import check
    verdict = check(provider_json)          # a dict from any supported SERP provider
    verdict["poisoned"], verdict["score"]

Pure Python 3.9+, no packages. See README.md and MODEL_CARD.md.
"""

from . import formats, model
from .geo import place_of

__version__ = "2.0.0"
MODEL_VERSION = "v2 (26 Nov 2026)"


def check(data, fmt="auto", location=None):
    """Judge one results page.

    ``data``: one provider response, parsed from JSON; ``fmt``: ``auto`` or a name in
    ``formats.FORMATS``. Returns ``applies`` (False when v2 does not judge this search: no
    city-level location, a page past 2, or a vertical search), ``score`` 0..1, ``threshold`` for
    the device, ``poisoned`` and the ``query``, ``location``, ``device`` and number of organic
    results read. ``location`` ("Austin,Texas,United States") replaces the response's own, for a
    provider that echoes only a numeric location code."""
    params, page = formats.read(data, fmt)
    if location:
        params["uule"] = formats.uule_for(location)
    out = {
        "query": params.get("q"),
        "location": place_of(params.get("uule")),
        "device": params.get("device"),
        "organic_results": len(page.get("organic") or []),
        "applies": model.applies(params),
        "score": None,
        "threshold": None,
        "poisoned": None,
    }
    if not out["applies"]:
        return out
    score = model.score(params, page)
    out["score"] = score
    out["threshold"] = model.threshold(params.get("device"))
    out["poisoned"] = model.is_poisoned(score, params.get("device"))
    return out
