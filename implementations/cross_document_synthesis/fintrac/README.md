# FINTRAC strategic intelligence corpus

27 FINTRAC publications (operational alerts, special bulletins, operational
briefs, sectoral and geographic advisories, and the 2018 terrorist financing
assessment) listed at <https://fintrac-canafe.canada.ca/intel/sintel-eng>,
with 149 questions for training and testing. Passages are cut from the
extracted text at load time, so the chunk size and overlap are parameters.

## Question types

| Category | Train | Test | What it tests |
| --- | ---: | ---: | --- |
| `single-doc` | 51 | 28 | One fact from one publication |
| `cross-doc` | 15 | 16 | Bridge, comparison and temporal questions across two publications |
| `aggregation` | 5 | 6 | Lists gathered across two to four publications (STR keywords, sectors, partners) |
| `scenario` | 9 | 10 | A client situation to match to the publication(s) that apply, often with the STR keyword to use |
| `null` | 4 | 2 | Plausible questions no publication answers (abstention) |

Three further cross-document questions (`split: "cross-split"`) span both
partitions; they load only with the `fintrac` corpus name.

Scenario questions are written the way a compliance analyst meets the problem:
the question describes a client's behaviour without naming the topic, so
retrieval must connect it to the right indicator list. For example, a client
whose utility bills are paid in exact cash amounts and who shops at hydroponics
stores should be matched to the illicit cannabis alert.

## Our AML question set (`questions-aml.json`)

A second question file, written by us and the primary eval for our
experiments; `questions.json` above, the original set (added in commit
`aeb1fd3` by GitHub user `ajwhiteway`), stays as it is and is run beside it
as the secondary eval. Questions start from what an AML department reads these
publications for (indicators, typologies, channels, geographies, and how they
change between versions) and are asked the way an analyst would, usually
without naming the publication. Every answerable question lists its answer
items with aliases. Ids are `fintrac::aml-NN`; the corpus names are
`fintrac-aml`, `fintrac-aml-train` and `fintrac-aml-test`. Same schema,
checks and split as `questions.json`, so the two sets can be pooled. The
target mix is in progress.

Its null questions (category `null`) have no answer in the corpus. Their
`type` says how they fail: `near-miss` (the topic is covered, the asked fact
is not), `false-premise` (the publication asked about does not exist) or
`out-of-scope` (no publication covers the topic). `near_documents` lists the
publications a near-miss resembles, the ones checked by hand for the missing
fact; it is not gold and the loader ignores it.

## Split

The split holds out whole publications. Test questions use only these 9
publications, grouped by topic so related publications stay together:

- underground banking: the 2022 advisory, the 2019 casino-related alert, the
  2023 updated indicators;
- drugs: illicit cannabis, illicit synthetic opioids;
- fraud: romance fraud, COVID-19;
- virtual currency and gambling: virtual currency ATMs, online gambling.

A question is `test` if all its evidence comes from those publications, `train`
if none does, and `cross-split` otherwise. Null questions are split by hash.
In our AML set a null follows the same rule over its `near_documents`, so a
near-miss of a test publication is a test question; a null with none is `test`
when the sha256 of its id is 0 mod 3. The build checks both rules.
A method tuned on train has therefore never seen a test publication's
evidence. The partition is recorded in `questions.json` under `split`.

## Evidence and gold

Each evidence entry names a publication and an anchor: a short locator phrase
of at most 20 words, not an excerpt. At load time the anchor is found in the
publication's extracted text (ignoring case, typographic quotes and dashes, and
line breaks) and becomes a character span, `FintracQuestion.evidence_spans`.
That span is the gold. It does not depend on chunking.

The gold passages (`supporting_ids`) are the passages of the loaded chunk config
that overlap a span. An anchor that crosses a passage boundary makes both
passages gold, and with overlapping chunks an anchor in the repeated text sits
in two passages. Every anchor must resolve or the build fails and names the
question.

## Scoring

### Answers: items

Each answerable question has required **items**: what a complete answer must
name. An item is a string or a list of aliases for the same thing:

```json
"items": ["LEGION", ["Canada Revenue Agency", "CRA"]]
```

A question without `items` is scored on its `answers`, taken as one item whose
aliases are the accepted answers, so a wrong answer scores 0.

| Metric | Meaning |
| --- | --- |
| `item_recall` | Share of required items the answer names (any alias). **Primary metric for FINTRAC experiments.** |
| `item_precision` | Share of the items the answer claims that are required items. Penalizes answers that list every candidate. |
| `item_f1` | Harmonic mean of the two |
| `item_complete` | 1 when every required item is named |

Matching ignores case, punctuation, spacing and `#`/`*` prefixes, so
"#ProjectLEGION" names `LEGION`, but a name must cover whole words (a
plural -s or -es allowed): "wire transfers" does not name `e-transfer`, and
"1,000" does not name `100`. Write an alias for each other form a name takes
("holding company", "holding companies"). Precision splits the answer on commas,
semicolons, slashes, line breaks, "and" and "or" after protecting item names;
each distinct item named is one correct claim, and a short segment that brings
in a word absent from the answers and items is a wrong claim. That split is a
heuristic (a short correct aside can count as a wrong claim), which is why
recall is primary. `fintrac.item_scores` returns all four.

Token F1 and exact match are still reported in every run and are the shared
metrics for cross-corpus tables, since MuSiQue and NaturalQuestions have no
items. They are not the basis for FINTRAC conclusions: token F1 penalizes a
correct list in another order or wording.

### Retrieval: evidence-span coverage

| Metric | Meaning |
| --- | --- |
| `generation_span_coverage` | Mean share of each evidence span covered by the passages sent to generation. **Primary retrieval metric.** |
| `generation_all_spans_covered` | 1 when every evidence span is fully covered (the multi-hop requirement) |
| `span_coverage_at_k`, `all_spans_covered_at_k` | The same over the top k retrieved passages, k = 5, 10, 20 |

Passage recall (`recall_at_k`, `generation_recall`) is also reported but must
not be used to compare chunk configs: with overlap, an anchor in the repeated
text makes two passages gold, so retrieving either one scores 0.5 recall
although the evidence is complete. Coverage counts it once.

`paired_comparison` bootstraps item recall, item precision, item F1 and both
generation coverage metrics alongside the original four.

### Null questions: abstention

A null question is scored by abstention alone: `correct_abstention` is 1 when
the method abstained without an execution failure. Nulls have their own
`null` group in a report, and `overall` keeps the answerable questions only, so
its answer and retrieval metrics mean the same with or without nulls. When a
run has both, `overall.abstention` gives the two rates that are always read
together: `null_abstention_rate` on nulls and `false_abstention_rate`, the
share of answerable questions the method abstained on. Failures count in
neither. `paired_comparison` adds `null_correct_abstention` and
`false_abstention` differences after the answer metrics. An answer that names
the missing fact as absent in its own words, instead of abstaining, scores as
not abstaining.

## Answers and the audit

Each answerable question carries an `answer_check`:

| Check | Meaning | Audited automatically |
| --- | --- | --- |
| `span` | An accepted answer appears in the evidence | yes |
| `items` | Every required item appears in the evidence or a publication title | yes |
| `title` | The answer names the evidence publication(s) | yes |
| `derived` | The answer is reasoned from the evidence (an order, a comparison, yes or no) | no, reviewed by hand |

Every build runs `fintrac.audit_answers`. It searches the extracted text within
500 characters (`AUDIT_WINDOW_CHARS`) of each evidence span, so it gives the
same verdict under every chunk config; every current answer lies within that
window. It fails if an audited answer is not backed by its evidence, which
catches both authoring mistakes and later edits to a FINTRAC page. A review by
a second person is still worthwhile for the 18 `derived` answers.

## How the corpus is built

The pipeline has three layers, each with its own hash or version:

| Layer | What | Identity |
| --- | --- | --- |
| 1. Raw HTML | The index and each page, saved per fetch under `raw/<UTC time>/` beside the snapshot | SHA-256 per page (`raw_sha256`) |
| 2. Extracted text | One text per publication: title, then sections headed `## <heading>`; a table row is one line, cells joined by ` \| ` | SHA-256 per publication (`text_sha256`), `EXTRACTION_VERSION` |
| 3. Passages | Cut from layer 2 by a `ChunkConfig` on every load | `ChunkConfig.key` (`CHUNKER_VERSION/c<size>-o<overlap>`) and `corpus_sha256` |

`manifest.json` here records layers 1 and 2 (no article text) and is committed.
Only a layer 2 change counts as drift: a page whose HTML changed but whose
extracted text did not (a template or "Date modified" edit) prints a notice and
passes. A manifest pinned under another `EXTRACTION_VERSION` is refused rather
than compared.

## Build

From the repository root:

```bash
export PYTHONPATH=aieng-advanced-rag
B=implementations/cross_document_synthesis/build_fintrac_corpus.py
python $B                # fetch the live site, save raw HTML, verify against the manifest
python $B --offline      # re-check the cached snapshot, no network
python $B --reextract    # rebuild the snapshot from its saved raw HTML, no network
python $B --pin          # accept this fetch and rewrite manifest.json
```

The snapshot (article text) lives in the corpus cache
(`$ADVANCED_RAG_CORPUS_CACHE/fintrac/snapshot.json`), never in the repository.
A fetch is written to a staging file and replaces the cached snapshot only when
it matches the manifest; a drifted fetch is kept as
`snapshot.drift-<UTC time>.json` and the cache is left untouched.
`--allow-drift` checks the questions against the new fetch without replacing
the cache.

- **After pulling** a change to the extraction code, or when the cached
  snapshot predates the current layout, run `--reextract`.
- **After changing the extraction code yourself**, bump `EXTRACTION_VERSION`,
  run `--reextract` to check every anchor still resolves, then `--reextract
  --pin` and commit the manifest.
- **When FINTRAC edits a page**, re-check the affected questions, then `--pin`
  and commit the manifest with any question changes.

## Chunk configs

The default is 1,500 characters with no overlap (`fintrac.DEFAULT_CHUNKS`).
Passages never cross a section, except that a section under 200 characters (a
page header such as "Reference number: ... May 2022") is folded into its
neighbour; a single sentence longer than the limit stays whole. Overlap repeats
the last characters of the previous passage, starting on a whole word.

```python
# from implementations/cross_document_synthesis, with PYTHONPATH including aieng-advanced-rag
from aieng.advanced_rag.corpora.fintrac import ChunkConfig
from synthesis_lab.corpora import load_fintrac

corpus = load_fintrac("fintrac-train", chunks=ChunkConfig(750, 125))
```

```bash
python implementations/cross_document_synthesis/run_benchmark.py --live \
  --corpus fintrac-train --method dense --per-category 0 \
  --chunk-size 750 --chunk-overlap 125 --output runs/fintrac-train/dense-c750-o125.json
```

Each config gets its own `corpus_sha256` and its own vector cache
(`vectors/<corpus>/<chunk key>/`). FINTRAC averages about 5.5 characters per
token under the `bge-small-en-v1.5` tokenizer, whose window is 512 tokens: the
default's longest passage is about 350 tokens, and every run report records how
many passages exceed the window (`embeddings.truncation`). Sizes above about
2,400 characters start to be truncated.

## Run

```bash
python implementations/cross_document_synthesis/run_benchmark.py --live \
  --corpus fintrac-test --method dense --per-category 0 \
  --output 'Arm Store/ri2-cross-corpus/fintrac-test/dense.json'
```

`fintrac-train` (80 answerable), `fintrac-test` (60) and `fintrac` (both,
plus cross-split) are corpus names. `fintrac-aml-train`, `fintrac-aml-test` and
`fintrac-aml` load our AML set the same way, null questions included. The
original set's corpus names (commit `aeb1fd3`, GitHub user `ajwhiteway`)
still exclude its six nulls, so earlier runs replay unchanged; load them with
`fintrac.load_questions(..., include_null=True)`.

## Not covered

The French pages (`-fra`) and content that exists only in a publication's PDF
are not part of the corpus. Footnotes are dropped by extraction.

## Rights

Crown copyright, reproduced under the Government of Canada
[terms and conditions](https://www.canada.ca/en/transparency/terms.html):
non-commercial reproduction is permitted with the full title, the author, a link
to the source and due diligence on accuracy. Commercial redistribution needs
written permission from FINTRAC. Article text and raw HTML therefore stay in
the local cache, and copies are not official versions. Questions and answers
are written for this repository; anchors are short locators of at most 20
words.

Attribution: Financial Transactions and Reports Analysis Centre of Canada
(FINTRAC), strategic intelligence publications,
https://fintrac-canafe.canada.ca/intel/sintel-eng.
