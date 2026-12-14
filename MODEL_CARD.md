# Model card: SERP poisoning detector v2

| | |
|---|---|
| Model | Gradient-boosted trees (LightGBM), 400 trees over 46 page features, exported to JSON |
| Trained | 26 November 2026 |
| Input | One Google results page: query, requested location, device, page number, parsed results |
| Output | A score from 0 to 1, and poisoned or not at the device's threshold |
| Thresholds | desktop 0.42, mobile 0.60 |
| Scope | Google web searches aimed at a city or region, results pages 1 and 2 |
| Status | Runs on Search Atlas's own Google results to reject poisoned pages before they are stored |

## What poisoning is

A poisoned page is complete and looks normal, but it is not the real answer to the search.
The AI judges who labelled the data used three types:

- **wrong place**: the search asks for a city or region, but most results are for a
  different city or state;
- **off-topic**: most results ignore the query's topic or swap it for another;
- **filler**: most results are social, forum or directory pages where a normal page would show
  the businesses or sites the query asks for.

These are not poisoning:

- a mix of national and local sites;
- a relevant directory;
- forums for an opinion or how-to query;
- towns nearby in the same metro area;
- page 2 drifting from the topic;
- an ambiguous query.

In the data, wrong place was nearly all the poisoning: 288 of 290 poisoned pages. v2 is in
practice a wrong-place detector.

## Data

- **Pages.** 3,986 Google results pages picked uniformly at random from a rank tracker's own
  fetches, 21 to 25 November 2026, plus 1,162 hard cases. No rule or model chose the random
  pages.
- **Labels.** Three AI models judged every page on its own. The judges were
  gemini-3.5-flash-lite, claude-haiku-5-5 and grok-4.7-build-fast. Each judge saw the query, the
  requested location, the device, the page number, the full top 10 with snippets, and the
  local pack. A page became a label only when all three judges agreed.
- **Left out.** About 14.5 % of the random city pages got a split or mixed verdict, so they are
  not in the training data or in the numbers below.
- **How common poisoning was.** All three judges called 15 % of the random city-targeted pages
  poisoned (290 of 1,921). Outside city searches, they called 9 of about 2,065 poisoned.

The pages and labels are not released. The queries are customers' keywords.

## Features

The 46 inputs are computed from the one page. They include:

- the share of the top results that name the target city, the target state, or another state;
- the verdict of a hand-written wrong-place rule;
- the verdict of a degraded-page rule, which fires when results match only one query word;
- how much of the query the titles and snippets cover;
- the share of social, forum, directory, government and education sites;
- duplicate domains, the length of titles and snippets, and the number of rows in each page block.

Four raw-HTML size counts were blanked during training, because they follow the scraper's
version more than poisoning. No tree splits on them.

## Results

Every score is out of fold: five folds grouped by keyword, so no keyword in a test fold was
seen in training.

**Time split.** Thresholds were chosen on 21–23 November. The model was then measured on
random city pages from 24–25 November: 681 pages, 111 of them poisoned.

| | Precision | Recall |
|---|---|---|
| **v2** | **0.92** | **0.87** |
| Wrong-place rule alone | 1.00 | 0.47 |
| v1 (earlier model) | 0.32 | 0.44 |

- By device, desktop scored 0.93 precision and 0.88 recall on 94 poisoned pages. Mobile scored
  0.87 and 0.77, but on only 17 poisoned pages.
- On pages the wrong-place rule passed, which is what the model adds, v2 scored 0.90
  precision and 0.70 recall. That set had 1,507 pages, 155 of them poisoned.
- A cluster bootstrap over keywords, across all five days, puts precision at 0.92–0.98 and
  recall at 0.78–0.89. That range is optimistic, because the thresholds were picked on the
  same scores.
- Counting the left-out split pages as clean or as poisoned moves precision to about
  0.83–0.88. Real-world precision is therefore likely in the high 0.8s.

**Forward test.** The frozen model was scored on 26 November, a day it never saw, using 576
random city pages. One judge hit its quota that day, so a fourth model, kimi-for-coding-highspeed,
took its place. Only 253 pages got a unanimous verdict, 35 of them poisoned. Read the
numbers as a direction, not a final figure:

| 26 Nov, n=253 | Precision | Recall |
|---|---|---|
| **v2** | **0.90** (27 of 30 flags) | **0.77** |
| Wrong-place rule alone | 1.00 | 0.43 |
| v1 | 0.22 | 0.34 |

Calibration held on that day:

- 22 pages scored 0.9 or more, and the judges called all 22 poisoned.
- 216 pages scored under 0.1, and the judges called 2.8 % of those poisoned.

## How v1 became v2

- **v1** was trained on pages where copies of the same search, fetched by different
  identities, disagreed. A blind audit found that only about 16 % of those pages were
  really poisoned. Disagreement mostly reflects normal ranking variation, so v1 learned
  variation.
- **Two other label sources also failed.** Disagreement combined with off-topic results was
  right on 10 of 25 audited pages. Disagreement combined with social filler was right on 0 of
  11.
- **A model trained on a panel of disagreeing identities** reached 0.99 precision, but only
  0.53 recall on random pages. That is barely more than the wrong-place rule, because its
  labels were mostly the rule itself.
- **v2** was trained on uniformly random pages that three independent AI judges labelled. It
  was measured on later days than it was trained on.

## Limits

- **AI-judged labels.** No person had checked the labels when v2 was trained. The project's
  own rule is that a person checks a sample of the judges' labels before a number is
  published as final.
- **City searches only.** National searches, vertical searches and pages past 2 are not judged.
- **Wrong place only, in practice.** There were too few off-topic and filler pages to learn
  them: 7 of 299 positives.
- **Mobile.** The mobile threshold rests on 17 poisoned held-out pages.
- **Location leakage.** When the folds were grouped by location instead of keyword,
  precision was 0.92, so leakage between locations is moderate.
- **US, Canada and Australia.** The wrong-place rule knows the states and provinces of these
  three countries only.
- **Pages from SERP providers.** The model was trained on pages parsed from Google's HTML.
  Provider JSON counts some page blocks differently, which can move a score a little.
