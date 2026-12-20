# Archive curation and Qwen handoff

[Open the 100-case review](data/archive/review.html) or inspect [the run report](data/archive/report.json). The sample includes 80 ranked examples and 20 controls drawn randomly from eligible earlier and training cases with available retrieval. The examples were chosen after seeing replies. Use this sample for debugging and reviewing evidence. Its measured lift cannot establish generalization.

## First run

The archive yielded 6,623 possible pairs. Of those, 5,560 had a quoted match and 1,063 await a metadata audit. Deterministic filters left 3,601 for model annotation. The shortlist consists of [166 earlier](data/archive/earlier/curated.jsonl), [249 training](data/archive/train/curated.jsonl) and [97 later](data/archive/later/curated.jsonl) examples. Each record keeps both the retrospective and blind context, the extracted question, a provisional action set, and the actual reply. These local records contain answers and must never be sent directly to the predictor. Validation and test have no reply-aware shortlist.

The portable curated folder contains 415 earlier and training prompts. Their *selection* used the answer, while their history input does not. Never use this subset to estimate generalization. The local rules and small model disagreed on 700 of 989 training request categories. Their disagreement is a warning about label quality, not an error-rate estimate.

## Data flow

1. Reuse the pinned, deduplicated source and participant index in [the pilot](README.md). Search all dates, retain the seven-day reply window, and reserve ambiguous and metadata-only matches. The mapping covers 110 of 150 mailbox owners and is frozen from sent-mail evidence through August 2001. Explicit addressees are treated as possible recipients. Undisclosed aliases, copied bodies, timezone errors and missing messages can change the inferred history. Replies may be missing. Match precision has not been audited.
2. Archive partitions preserve December 2000 through August 2001 for training, September and October for validation, and November for final testing. The earlier partition covers 1997 through November 2000. The later partition covers December 2001 through 2002, isolated from any model development for the original dates. Outlier years are flagged for date review. Pre-window history can be sparse. Never add later data to the training split.
3. Keep every pair with its rejection reason in screen.jsonl. Restrict model calls to quoted matches with a plausible request. The explicit cue, length, automation and question-count filters trade recall for cost. For example, a genuine request beginning with a vacation notice may be lost. Run Qwen2.5-1.5B-Instruct Q4_K_M locally on the request without its reply, then classify the response for non-skipped cases. The small model sees abbreviated text. Its category and primary action are weak votes. Rule-based categories and up to two proposed actions are also stored. Explicit uncertainty, routine replies and possible multiple requests are flagged. No automatic action is verified.
4. For each employee build a rolling 90-day index. Exclude current-thread ancestors, same normalized subjects and obvious duplicate excerpts. Use BM25 with a boost for long numerical identifiers. The blind condition reranks up to ten lexical candidates by cosine similarity from a quantized all-MiniLM-L6-v2 encoder (96 tokens) plus lexical relevance. Each prompt gets up to three earlier messages capped at 850 characters each. This is reranking, not exhaustive neural search. Recent and seeded random controls have the same caps. Text lengths and tokenizer counts can differ.
5. On development and later partitions only, search using novel words from the actual reply as well. Rank candidate evidence by the geometric mean of lexical scores, similarity to the request and reply, and matched terms. Keep high-scoring examples with plausible cues such as ownership, constraints or prior decisions. The score is heuristic and uncalibrated. The viewer shows up to two excerpts from this retrospective search. In contrast, the H200 history condition always uses blind retrieval. Different results between the viewer and those prompts are expected.
6. The viewer excludes the handpicked IDs when the pilot review files exist. Its notes and verified labels export separately. Mark ambiguous or bad matches. Verify actions only when the actual response supports them. The renderer removes some contact details, but names and other private information remain. Keep all derived data local or on authorized infrastructure.

## Rebuild on the Mac

Use Python 3.9–3.12 and two terminals. The server launcher uses the macOS ARM64 llama.cpp build. The embedding step downloads the ARM64 quantized ONNX model. The H200 client uses only the Python standard library.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-curation.txt
sh curator-server.sh
```

In the second terminal run the following. Stop the local annotation server after the screen stage finishes. If preprocessing already exists, start at pairs. The screen step resumes its cached labels when its prompt and input fingerprint matches. Run all dependent stages again after a change.

```sh
.venv/bin/python run_archive.py --from-step prepare
.venv/bin/python -m pytest -q
```

Use --from-step export to regenerate prompts and the viewer from completed model caches. The optional browser regression test requires Playwright and Chrome. For a fresh workspace, run the pilot build first to recreate the original handpicked samples. No model is called by export, review or package.

## H200 experiment

[The portable bundle](data/archive/h200-inputs.zip) contains aligned inference-only inputs for earlier, train, validation and the development review sample. It excludes actual reply labels, teacher retrieval, later data and November test prompts. The shipped client assumes an OpenAI-compatible server on localhost. No GPU deployment or remote transfer has been made.

After unpacking on the GPU host with the model already served, run:

```sh
python3 predict.py --data review --dry-run
python3 predict.py --data review --limit 20
python3 predict.py --data curated
python3 predict.py --data train --modes baseline,history,bm25,recent,random
```

The baseline prompt includes the incoming message, a verbatim decision excerpt and the earlier thread. History adds answer-blind context. Output files resume by condition and input/model fingerprint. Version the model alias when changing the deployment. To compare two completed predictions against the viewer export, supply baseline first:

```sh
python3 predict.py --score baseline-results.jsonl history-results.jsonl --verified verified.jsonl
```

Only manually verified action types are scored. Preserve parameters for separate review. The full automatic prompt files preserve the screened population for controls, including candidates that fail the later quality checks. Use audit.jsonl and references.jsonl on the curation host for review. Selection based on the reply is inappropriate for the held-out estimate. Build the independent 250 validation and 250 test labels before the final decision. Keep November sealed until the protocol is frozen.

## Generator inputs

[Generator inputs](data/archive/generator-inputs.zip) contains split-specific rows, a normalized message table per split, and the standard-library Pool adapter. [One worked example](data/archive/example.json) includes scorer-only answers for inspection. Keep that example out of model prompts. Rebuild from the completed archive with `python run_archive.py --from-step pools`.

For each trusted row, allow access only to the IDs in its pool. The shared table spans employees and time, so it must remain behind the adapter. Messages are cleaned excerpts of up to 1,500 characters. In the unpacked directory:

```python
from select_context import Pool
p = Pool("train")
row = next(x for x in p.rows() if x["id"].startswith("00fcf67097"))
candidates = p.materialize(row, row["pool"])
baseline = p.student(row, [])
with_history = p.student(row, [37217])  # illustrative selection only
```

Use the opaque row ID to join the separate local references file in the scorer. Never expose its reply, labels, latency or retrospective ranking to the generator. The selection is latent. There is no verified ground-truth subset. The current adapter does not implement reward optimization.

## Frozen development run

The comparison combines the review gallery and curated prompts by ID, preserving gallery order first. The shortlist uses actual replies for case sampling. The five prediction conditions only use information available before the reply. This is an exploratory development sample. Action changes measure sensitivity, and accuracy requires independently adjudicated references.

The first run used Qwen/Qwen3.6-35B-A3B at revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7` in BF16 with vLLM 0.35.0 on one H200 NVL. Start the model on the GPU host with an unused loopback port. When running the client elsewhere, forward that port via SSH. The client sends one prompt per request and keeps the replies used for comparison locally.

```sh
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3.6-35B-A3B \
  --revision 345d467b117d1fd5eda9b879a5988de9ae5f47a7 \
  --host 127.0.0.1 --port 18765 --max-model-len 8192 --max-num-seqs 48 \
  --enforce-eager --language-model-only --gpu-memory-utilization 0.88
```

From the local project directory after packaging the archive, run

```sh
.venv/bin/python frozen_review.py --prepare
.venv/bin/python predict.py --data data/archive/frozen --port 18765 --workers 32 --modes baseline,history,random,recent,bm25
.venv/bin/python frozen_review.py
.venv/bin/python tests/frozen_browser.py
```

Open `data/archive/frozen/comparison.html`. Search by ID prefix, recipient or subject. Action changes compare unordered type sets only. Read details and observed replies to judge whether the change helps. Preserve the output directory separately when changing serving options or checkpoint revisions because predictor resume keys only include model name and prompts.

The first run uses the same 428 unique cases for each condition, combining 415 shortlisted cases with 13 additional gallery cases. In the viewer, searching for `d0b28da0e0` shows a contribution decision. Searching for `00fcf67097` shows the master netting agreement. Examine the random control for each to distinguish retrieval signal from sensitivity to inserting arbitrary history.
