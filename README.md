# SERP poisoning detector v2

Google sometimes serves a results page that looks complete and normal but is not the real
answer to the search. We call this a **poisoned** page. For searches aimed at a city, the
poisoned page almost always lists results for another city or state. A rank tracker that
stores such a page records rankings that drop for no real reason.

This package scores **one** results page, with no ranking history. It tells you whether that
page is poisoned. It is the v2 model Search Atlas runs on its own Google results, with the
same weights and the same scoring code. It needs plain Python 3.9 or newer and no other
packages.

> **About the accuracy figures.** Every accuracy figure for this model, in this README and in
> [MODEL_CARD.md](MODEL_CARD.md), is measured against labels that AI models assigned. No
> person has checked those labels. Treat the figures as estimates until a human check of the
> labels is published.

## Check your SERPs

Save one results page from your SERP provider as a JSON file, then run:

```bash
python -m serp_poison my-page.json
```

```
my-page.json: "plumber near me" from Austin,Texas,United States (mobile, 10 organic results)
  POISONED  score 0.9994  (threshold 0.60 for mobile)
```

You can pass many files at once. Add `--json` to get one JSON verdict per line.

The exit status is:

| Status | Meaning |
|---|---|
| 0 | every page judged is clean |
| 1 | at least one page is poisoned |
| 2 | no page could be judged |
| 3 | bad arguments |

Try it on the two example pages in `examples/`. Both are real Google pages:

```bash
python -m serp_poison examples/poisoned-plumber-near-me-austin.json   # Contra Costa, Worcester, Tuba City ... for Austin
python -m serp_poison examples/clean-centralia-plumber.json           # Centralia plumbers for Centralia, WA
```

From Python:

```python
import json, serp_poison
verdict = serp_poison.check(json.load(open("my-page.json")))
verdict["applies"], verdict["score"], verdict["poisoned"]
```

## Supported formats

The script works out the format from the file. You can also name it with
`--format`.

| `--format` | Provider response |
|---|---|
| `valueserp` | ValueSERP and SerpWow Google search results |
| `serpapi` | SerpApi, Google engine |
| `dataforseo` | DataForSEO, Google Organic, `task_get/advanced` |
| `brightdata` | Bright Data SERP API with parsed JSON (`brd_json=1`) |
| `plain` | the format below, for any other source |

Some providers echo the location only as a numeric code. For those, name the location you
searched with `--location "Austin,Texas,United States"`.

`examples/providers/` holds the poisoned Austin page written in each provider's shape.

The `plain` format:

```json
{
  "q": "plumber near me",
  "location": "Austin,Texas,United States",
  "device": "mobile",
  "page": 1,
  "organic": [{"title": "...", "snippet": "...", "displayed_link": "https://m.yelp.com", "link": "https://..."}],
  "local": [{"title": "...", "address": "..."}],
  "counts": {"ads": 4, "paa": 4, "related_searches": 10}
}
```

- `location` is Google's canonical location name: city, region, country, separated by commas.
  You can give Google's encoded `uule` value instead.
- `counts` holds the number of rows in each other block on the page. The blocks are `ads`,
  `paa`, `ai_overview`, `top_stories`, `videos`, `knowledge_graph`, `related_searches`,
  `images` and `shopping`.

## What it judges, and what it does not

- **It judges only searches aimed at a city or region**, on page 1 or 2, of an ordinary web
  search. For any other search, the result has `applies: false` and no score: national
  searches, "near me" with only a country as location, and image or news searches are all
  left out. Poisoning outside city searches was too rare in the data to learn: 9 pages in
  about 2,065.
- **It is a wrong-place detector.** 288 of the 290 poisoned pages in the training data
  showed the wrong place. Pages that are off-topic, or filled with forum pages, were too rare
  to learn.
- **The labels come from AI judges, not people, and no person has checked them.** See
  [MODEL_CARD.md](MODEL_CARD.md).
- **Mobile is less proven than desktop.** The data held only 17 poisoned mobile pages in the
  held-out days.
- **Your provider may score a little differently from Google's own HTML.** Providers count
  blocks such as "people also ask" a little differently from the parser the model was trained
  with. The organic results and the local pack carry most of the signal, and they map one to
  one.

## How the score is made

The scorer turns the page into 46 numbers (`serp_poison/model.py`, `FEATURE_NAMES`). Among
them:

- how many results name the target city, how many name other states, and whether a
  hand-written wrong-place rule fires (`serp_poison/geo.py`);
- how much of the query the titles and snippets cover, and whether a degraded-page rule fires
  (`serp_poison/degraded.py`);
- the share of social, forum and directory sites, duplicate domains, and the size of each page
  block (`serp_poison/page.py`).

The weights file `serp_poison/weights/poison_model_v2.json.gz` holds 400 gradient-boosted trees,
exported from LightGBM to plain JSON, and one threshold for each device. The score is the
sigmoid of the trees' sum. A page is poisoned at or above 0.42 on desktop, or 0.60 on mobile.

## Tests

```bash
python -m unittest discover tests
```

The tests check four things:

- the two example pages score exactly as the production scorer pinned them;
- the same page scores the same in every provider format;
- a search that is not aimed at a city is not judged;
- the script's exit status matches the verdict.

## License

GNU Affero General Public License version 3, see [LICENSE](LICENSE), with one additional
term in [NOTICE](NOTICE):

- Anyone who changes this detector and shares it must publish the source of their version
  under the same license. Running a changed version as a web service also counts as sharing.
- Every copy or changed version must credit the original with a link to this repository,
  https://github.com/manickbhan/serp-poisoning-detector.
