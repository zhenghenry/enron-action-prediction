# Enron action prediction

Predict the first intentional reply to a single Enron email request. A generator chooses one to three messages from a pool of 24 historical emails. A separate predictor proposes a structured action. A frozen judge grades the decision against the actual reply.

- [Active experiment and recovery](training/required_history.md) describes paired training, evaluation and checkpoint handling. Earlier pilot configurations are retained for comparison.
- [Data curation](ARCHIVE.md) covers the corpus and candidate generation.
- Use `python -m pytest -q` to run the local tests after installing the project dependencies. GPU training requires the separate server environment.

The private dataset contains the train and validation files for `data/dynamic-high/`. Keep targets and replies out of policy inputs. Place each paired checkpoint under `data/paired-history/step-NN/`. Checkpoint weights alone do not restore the controller ledger. Credentials, launch wrappers, generated viewers, pilot annotations and run logs stay outside Git. Links under `data/` refer to local outputs.

## Original pilot

Open [the history review](data/review.html). The 24 training examples include 20 decision hypotheses and four detail hypotheses. Record a prediction before and after reading the earlier mail. Reveal the reply and judge the difference before opening the proposed interpretation. Cases 9 and 19 concern successive requests on one issue, so treat them as related.

These examples were selected retrospectively using replies and earlier mail. The suggestions in cases.tsv are hypotheses, not independent predictions. Use the sample to refine eligibility rules, never to measure lift. The optional mine.py ranks messages using overlap with the observed reply for discovery only. contrast.py rebuilds from pinned case IDs without running the exploratory search. It checks temporal order, membership in the employee history, differing normalized subjects, reply evidence, and whether an earlier case would reveal a later target. A different subject does not guarantee a separate conversation.

The [original sample](data/control.html) remains available. The [inspection records](data/inspection.jsonl) include 16 proposed examples and four exclusions, all from December 2000 through August 2001. These are handpicked cases for refining a label guide. They cannot estimate prevalence, matching accuracy or retrieval gains. The labels are assistant judgments awaiting review.

## Reproduce the data-only pass

Run from this folder with Python 3.9 or later. No model or API key is needed.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python prepare.py
.venv/bin/python pairs.py
.venv/bin/python verify.py
.venv/bin/python curate.py
.venv/bin/python contrast.py
.venv/bin/python -m pytest -q
```

The viewer works offline. Inspect the request before revealing the response. Use Agree, Revise or Unsure and export your notes before closing the tab. The HTML embeds both prompts and answers. Keep the data directory local. Some contact details have been removed, but correspondence still identifies employees.

## What the first pass found

The pinned [Enron dataset](https://huggingface.co/datasets/corbt/enron-emails) has 517,401 source copies and 255,166 canonical messages under this fingerprint. Sent-folder evidence mapped 136 addresses to 110 mailbox owners. The estimates below precede semantic filtering. The metadata rule has not passed a precision audit and its candidates are excluded from the inspection set.

| Request dates in UTC | Quoted matches | Metadata candidates | Total |
|---|---:|---:|---:|
| Dec 2000 – Aug 2001 | 1,471 | 541 | 2,012 |
| Sep – Oct 2001 | 1,260 | 36 | 1,296 |
| Nov 2001 | 907 | 55 | 962 |

Only aggregate checks have run on the later splits. The sharp change in the mix of matching methods warrants a mailbox and format audit. The history index excludes known ancestors. Missing links, aliases and subject changes can leave related messages in the wider pool. A timestamp is a proxy for availability and a recipient address does not establish reading.

## Inspection findings

- Meter 1558 illustrates why history might help. On February 26 the employee described extending deal 604056. On March 15 another request to extend it elicited “done.” That reply supports a report of completion. It cannot prove execution.
- In the speaker example, an earlier calendar request supports interest in attending but does not establish that a revised date works.
- The call invitation with no proposed time exposes a taxonomy gap. Consider OFFER_AVAILABILITY separately from PROPOSE_ALTERNATIVE.
- A conference attendance approval took over 92 hours. A three-day cutoff would miss this example.
- Two operations in one request, a status update about approvals and missing context can all survive quoted matching. The exclusions illustrate these problems.

## Files and checks

- prepare.py pins the revision, records source checksums in data/profile.json, and writes copies, identities, messages and participant evidence to Parquet. Exact sender, timestamp, normalized subject and body define the copy fingerprint. Shared or conflicting addresses need review.
- pairs.py links direct recipients to responding authors. It excludes obvious automation, forwards and more than ten direct recipients. Quoted matching looks for a unique normalized opening fragment within seven days. The fallback requires a unique specific subject and a reply prefix. The earliest plausible match wins unless an ambiguous earlier candidate blocks it. Missing archive records and inline quotes can defeat these heuristics.
- data/examples.parquet holds model inputs by ID. data/pairs.parquet keeps target identifiers and latency separately. verify.py checks chronology, participants, duplicate requests and reconstructed thread overlap. It builds data/history.parquet with 90 days of earlier participant mail. Do not pass the reply, latency, reviewer notes or selected inspection memories into a blind baseline.
- curate.py uses stable example IDs, validates displayed evidence against the reply and checks selected memories against the employee history. Selection was manual and included inspection of replies. The viewer shows cleaned excerpts. Original records remain available by ID.
- The initial 500-example human benchmark has not been built. Before scaling, audit each matching tier separately and check category yield. Model scripts are experimental and outside the data-only workflow. No performance claim follows from the interrupted local probe.
