# Repository layout

| Path | What it is |
| --- | --- |
| `notebook/ledger_eyes.py` | The notebook source in jupytext "percent" format (`# %%` marks a cell). **This is the only notebook file to edit.** |
| `notebook/ledger_eyes.ipynb` | The notebook generated from the source; upload this one to Colab. Stored without outputs. |
| `docs/brief-format.md` | The brief's format, field by field: type, whether it is always there, whether it may be `null`, what it means; what each section covers; when the format version changes. |
| `docs/brief.schema.json` | The same rules as a JSON Schema (draft 2020-12). The last chapter carries an identical copy and checks every brief against it before saving. |
| `samples/tim-financial-tweets-sample.parquet` | 1,271 posts taken unchanged from the dataset, with their row in the full file; the quick check runs on them (see [The sample](data-and-labels.md#the-sample)). |
| `samples/replay-tweets.parquet` | 5,179 dated tweets naming NVDA, IBM or SPY from the last twelve months of StephanAkkerman/financial-tweets, authors removed, account names and links masked; the replay chapter reads it (see [The replay sample](data-and-labels.md#the-replay-sample)). |
| `samples/levels-prelabel-sample.csv` | Level pre-labels of the first 40 posts of the processing order: ids, levels, votes, model, prompt version and text fingerprints, no text (see [Level pre-labels](data-and-labels.md#level-pre-labels)). |
| `labels/levels-prelabel-v2.csv`, `labels/levels-review-template.csv` | The level pre-labels of 8,000 stock tweets (`gemma3:12b`, five samples, three votes, labelled on a Windows machine on 2 and 3 November 2026) and their 200-row review table (see [Level pre-labels](data-and-labels.md#level-pre-labels)). |
| `labels/levels-review-second-model.csv` | The same 200 rows judged by a second, larger language model: ids, pre-labels and review labels, no text; not human gold labels (see [The level review table](data-and-labels.md#the-level-review-table)). |
| `labels/levels-gemma4-two-models.csv` | Level labels of all 38,051 non-empty, non-duplicate posts by two models, `gemma4:12b` and `gemma4:26b` (prompt `v2`, five samples, three votes, labelled on a Windows machine from 17 to 19 November 2026): each model's label and votes, `agreed_label` where both gave the same one of the seven labels (30,105 posts), and text fingerprints, no text. Not yet read by the notebook. |
| `labels/levels-disagreed-assets-374.csv` | The 374 posts of that file where the two models disagree and at least one said `assets_dividends`, the smallest class: ids, both labels and votes, text fingerprints, no text. Kept for a later review. |
| `labels/levels-two-models-plus-374.csv` | The level labels meant for training, 30,479 posts: the 30,105 posts on which the two models agree (`source` `two_models_agreed`) and the 374 posts above with the label a third, larger language model gave after reading each post on its own, without seeing the two models' labels (`source` `third_model`, 20 November 2026). Ids, one label per post, its source, prompt version and text fingerprints, no text. Smallest class `assets_dividends` with 966 posts, so 6,762 posts when every class is drawn equally. Read by chapter 8 of the short notebook since 20 November 2026 (macro-F1 over the six levels 0.71 on its test set, with `VOCAB_SIZE` 5000). |
| `labels/levels-spot-check-200.csv` | A blind spot check of those labels: 200 posts drawn from the 6,762 the notebook uses (only posts labelled by the two models, 28 or 29 per class), re-labelled by a third, larger language model that did not see their labels (20 November 2026). Columns `post_id`, `label`, `review_label` and `review_second_choice` (filled where the reviewer found a second label reasonable); no text; not human gold labels. Same label on 155 of the 172 posts on the six levels (90%) and on 10 of the 28 posts labelled `none` (36%). Read by chapter 8 of the short notebook. |
| `scripts/check.sh` | The two checks: `quick` and `full`. |
| `scripts/build_notebook.sh` | Regenerates the `.ipynb` from the source. |
| `scripts/download_data.sh`, `scripts/download_data.py` | Downloads the dataset at its pinned revision into `data/raw/tim-financial-tweets-bba60269.parquet` (the same file the level script uses). Never overwrites a file that is already there. |
| `scripts/make_replay_sample.sh`, `scripts/make_replay_sample.py` | Draws the replay file from the local copy of StephanAkkerman/financial-tweets (downloaded at its pinned revision when missing). |
| `scripts/make_sample.py` | Draws the sample from the downloaded dataset. |
| `scripts/prelabel_levels.sh`, `scripts/prelabel_levels.py` | Level pre-labels of stock tweets through the local Ollama server: the draw, labelling with several samples per post (resumable), the review table, the review rows with their texts (into `data/` only), and a check of label files. |
| `scripts/env.sh` | Shared environment for the scripts (caches under `data/`, no token, no telemetry). |
| `requirements.txt` | Pinned package versions (Python 3.12). |
| `requirements-prelabel.txt` | The five packages `scripts/prelabel_levels.py` needs, with the same pins, for a machine that only pre-labels. |
| `.gitattributes` | Keeps scripts, CSV, JSON, text and Markdown files with LF line endings on every machine (Git on Windows would otherwise check them out with CRLF). |
| `data/` | Downloads, caches, executed notebooks and briefs. Ignored by Git. |
