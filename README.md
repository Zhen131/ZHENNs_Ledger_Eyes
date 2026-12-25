# Ledger Eyes

Reads 38,091 market posts, sorts them into bullish, neutral and bearish, then looks at what each post is really paying attention to.

![Two dashboards and a cross table for 30 posts of the sample](docs/img/crowd-dashboards.png)

Left: the share of bearish, neutral and bullish posts. Middle: the share of posts on each of six levels, by what they pay attention to. Right: the number of posts for each sentiment and level. These are just 30 posts from the repository's sample. **This only shows how the functions are used; it is not an evaluation**: the sentiment model was trained on chapter 5's training set, which may hold some of these posts.

## What it does

Ledger Eyes reads what the stock crowd writes, learns to tell bullish, neutral and bearish posts apart and to tell what a post pays attention to (from net assets and dividends to pure emotion), and turns what it finds into one small, fixed-format result file, the **brief** (`brief.json`). The brief is the interface: other programs read it, not the notebook.

The work is a single Jupyter notebook that runs from top to bottom on Google Colab. It uses one public dataset from Hugging Face, [TimKoornstra/financial-tweets-sentiment](https://huggingface.co/datasets/TimKoornstra/financial-tweets-sentiment) (38,091 short English posts about stocks and markets, each labelled bullish, neutral or bearish, MIT License), read at a pinned revision; it needs no keys or accounts. Two demonstration chapters read a second public dataset through a small file in this repository and a block of hand-written posts (see [The replay sample](#the-replay-sample)).

The chapters are described in [docs/notebook.md](docs/notebook.md).

## Quick start

**Google Colab**

1. Open <https://colab.research.google.com>, choose *File → Upload notebook* and pick `notebook/ledger_eyes.ipynb`.
2. Optionally change the switches in the first code cell.
3. Choose *Runtime → Run all*.

The notebook has not yet been run on Colab itself; it has been run locally with the same code path, including reading the `hf://` address directly.

What the notebook reads from the network is described in [docs/notebook.md](docs/notebook.md#run-on-google-colab).

**Run locally**

Requirements: Python 3.12 and a network connection for the first setup (package index, Hugging Face, NLTK data).

```bash
# 1. Environment
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. The dataset into data/raw/ (only needed for the full check)
scripts/download_data.sh            # TimKoornstra/financial-tweets-sentiment, about 2.6 MB
scripts/make_replay_sample.sh       # StephanAkkerman/financial-tweets, about 119 MB (downloaded once), and the replay file

# 3. Checks
scripts/check.sh quick
scripts/check.sh full
```

What the two checks do is in [docs/checks.md](docs/checks.md).

## Level pre-labels

Besides the dataset's bullish, neutral and bearish labels, stock tweets get a level label: **what does a post pay attention to, and how close to cash is it?**

The six levels, in ladder order: `assets_dividends`, `earnings`, `revenue_business`, `price_chart`, `story_macro`, `emotion_only`.

These are **silver labels**: a model gave them, not a person; the [review table](docs/data-and-labels.md#the-level-review-table) lets a person measure how often the model agrees, and a second, larger language model has already judged the same rows.

How the labels are made: [docs/data-and-labels.md](docs/data-and-labels.md#level-pre-labels).

## The replay sample

`samples/replay-tweets.parquet` holds 5,179 dated stock tweets that name NVDA, IBM or SPY, from the last twelve months of a second public dataset. The notebook's replay chapter reads it to show, week by week, which levels the crowd talking about one ticker stood on, without any key or account.

The window runs from **2025-10-21T15:28:28Z** to **2026-10-21T15:28:28Z**; the first post kept is from 2025-10-21 17:00 UTC, the last from 2026-10-21 14:34 UTC.

Source, license and how it was drawn: [docs/data-and-labels.md](docs/data-and-labels.md#the-replay-sample).

## Known limitations

- The notebook has not been run on Colab itself yet; it has been run locally with the same code path, including reading the `hf://` address directly.
- The posts are in English only.
- There is no independent test set: the test set is cut from the same dataset (10% of the working sample), so the scores describe posts like the training posts, not posts from another source or another year.
- The level labels are silver labels, not human annotation: the full file was labelled by `gemma3:12b`, the 40-post sample in `samples/levels-prelabel-sample.csv` by `qwen2.5:7b`. How often they are right is unknown until the human review is filled in; the review in `labels/levels-review-second-model.csv` comes from a second, larger language model and is not human gold labels either.

All limitations: [docs/limitations.md](docs/limitations.md).

## Data policy

The full dataset and everything computed from it (caches, executed notebooks, briefs, tables and quotes produced from the full data) stay in `data/`, which Git ignores. They are never committed, also not in this README or in `docs/`. Only [the sample](docs/data-and-labels.md#the-sample) and examples produced from the sample (or written by hand) may be committed; the examples in `docs/brief-format.md` and the sentences in the notebook are written by hand.

The exceptions: [docs/data-and-labels.md](docs/data-and-labels.md#data-policy).

## Documents

- [docs/notebook.md](docs/notebook.md): chapters, switches, interface, the brief, editing and text rules
- [docs/checks.md](docs/checks.md): running locally and the two checks
- [docs/data-and-labels.md](docs/data-and-labels.md): the samples, the level pre-labels, the data policy
- [docs/repository-layout.md](docs/repository-layout.md): what every file is
- [docs/limitations.md](docs/limitations.md): all known limitations
- [docs/brief-format.md](docs/brief-format.md): the brief, field by field
