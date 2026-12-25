# Data and labels

## The sample

`samples/tim-financial-tweets-sample.parquet` holds 1,271 posts taken unchanged from the dataset, with three columns: `tweet` and `sentiment` exactly as in the dataset (`sentiment` in the dataset's own coding, 0 neutral, 1 bullish, 2 bearish, not converted) and `row`, the post's row in the full file (from 0), so the notebook gives every post the same id, `tim:<row>`, as in the full file. `url` is not copied. The 1,202 rows of the first four steps below are sorted by `row`; the 69 rows that the fifth step appends follow them, sorted by `row` among themselves.

**Source and license.** [TimKoornstra/financial-tweets-sentiment](https://huggingface.co/datasets/TimKoornstra/financial-tweets-sentiment) on Hugging Face, revision `bba602698fd6f18226f6404fd8fb637ef67fa1eb`, released under the MIT License. Its card asks for no particular citation.

**How it was drawn.** `scripts/make_sample.py` read the local copy of the dataset and drew with seed 42, only from posts that are not empty after stripping and contain **no account name (`@` followed by a letter, digit or underscore) and no link (`http://`, `https://`, `www.`)**, so that no one's account name or link is copied into this repository; the posts drawn keep their text exactly. In order, each step drawing at random among the posts not yet taken and only as many as are still missing: 100 posts of each of the six levels of `labels/levels-prelabel-v2.csv`; until every class has 400 posts; until the bearish and the bullish class each have 150 posts with a ticker; until 60 posts contain emoji and 60 a negation; and last, appended after those rows, which stay unchanged and in their order, posts labelled `none` in `labels/levels-prelabel-v2.csv` until the sample holds 80 of them (the first four steps left only 11). The levels chapter learns `none` as a seventh class with the same number of posts in every class, so with too few `none` posts it could not split them in the quick check. Whether a post has a ticker is decided by the notebook's own cell of chapter 1, executed from the source.

**What it must hold** (checked by the quick check, all lower bounds): at least 200 posts per class after the conversion; at least 80 posts of each of the six levels and at least 80 labelled `none` (so the levels chapter can run in the quick check), and every appended row labelled `none`; at least 100 bearish and 100 bullish posts with a ticker (so the run with `TICKER_ONLY = True` and two classes can split); no empty text, no account name, no link.

**Regenerating it.** Download the dataset (`scripts/download_data.sh`), then run `bash -c 'source scripts/env.sh; .venv/bin/python scripts/make_sample.py'`. It prints the counts per class, per level, with a ticker, with emoji and with a negation, and a fingerprint of the list of rows; the same dataset and the same notebook give the same rows.

## The replay sample

`samples/replay-tweets.parquet` holds 5,179 dated stock tweets that name NVDA, IBM or SPY, from the last twelve months of a second public dataset. The notebook's replay chapter reads it to show, week by week, which levels the crowd talking about one ticker stood on, without any key or account.

**Source and license.** [StephanAkkerman/financial-tweets](https://huggingface.co/datasets/StephanAkkerman/financial-tweets) on Hugging Face, revision `ad27fe2d13415186a552a332cbff917530c69a29`, file `data/train.parquet`, released under the MIT License: tweets of finance accounts collected by a bot, with the time and the tickers they name. The local copy is `data/raw/stephan-financial-tweets-ad27fe2d.parquet` (118,702,051 bytes, SHA-256 `d751c3debd04f7d0a7334957d57ad565a69ed4751826b665da09f2a045b80897`, 667,409 rows).

**How it was drawn.** `scripts/make_replay_sample.py`, in order:

1. Only the posts of the last 365 days of the copy: from its latest `created_at` minus 365 days to its latest `created_at`, both included. The window runs from **2025-10-21T15:28:28Z** to **2026-10-21T15:28:28Z**; the first post kept is from 2025-10-21 17:00 UTC, the last from 2026-10-21 14:34 UTC.
2. Only the posts whose `tickers` name NVDA (a stock many people talk about), IBM (a stock known for its dividend) or SPY (a fund that follows the whole S&P 500): 5,615 posts. A post that names several of them counts for each one.
3. The authors are removed: only six columns are kept, `post_id`, `created_at` (UTC), `tickers` (the dataset's list, unchanged, other tickers included), `text`, `likes` and `views` (whole numbers, missing for 301 posts). The dataset's tweet id, author name, screen name, picture, link, media, quoted tweet, image text and its own sentiment label and score are not copied. In the text, every link becomes `http` and then every account name becomes `@user`, with exactly these two rules (Python regular expressions; the quick check holds its own copy of both):
   - link: `(?:https?://|www\.)\S+`, in any case;
   - account name: `(?<![A-Za-z0-9_])@[A-Za-z0-9_]+`.
4. Texts that are empty after stripping are left out (there were none), and one post is kept per text (the text after step 3, compared exactly, case and spaces included): the earliest one, and of two posts at the same second the one with the smaller row in the copy. 436 repeats were left out.
5. Every ticker is capped at 4,000 posts (`--max-per-ticker`); above the cap, a ticker would be drawn down evenly over time, every week in proportion, with seed 42 (`--seed`). No ticker reached the cap: every post was kept.
6. `post_id` is `stephan:` and the first 8 hexadecimal digits of the SHA-256 of the written text (UTF-8), so the file can be checked on its own. Rows are in the order of `created_at`.

The file holds 5,179 posts: 2,153 name NVDA, 155 IBM and 3,007 SPY (121 name both NVDA and SPY, 9 IBM and NVDA, 7 IBM and SPY). It is about 1 MB.

**Dates.** The notebook picks the posts from `REPLAY_START` at 00:00 UTC up to the end of `REPLAY_END` (the day itself is included, up to but not including 00:00 of the next day). A week runs from Monday to Sunday (UTC) and is named by its Monday; a month is named by its first day. When the dates do not start on a Monday (or on the 1st), the first and last buckets hold only part of their week (or month) but keep the name of its Monday (or 1st). The data has a gap: from December 2025 to early April 2026 there are almost no posts (none at all in January and March 2026), so the replay starts on 2026-04-06 by default.

**Regenerating it.** `scripts/make_replay_sample.sh` (it downloads the copy at the pinned revision without a token when it is missing, and never overwrites a copy that is there; `--output` writes elsewhere). It prints the copy's size and SHA-256, the posts kept after every step, the posts per ticker and the first and last time; the same copy gives the same ids and texts.

## Level pre-labels

A second kind of silver label, for stock tweets: **what does a post pay attention to, and how close to cash is it?** `scripts/prelabel_levels.sh` asks a language model (`qwen2.5:7b` by default), through an [Ollama](https://ollama.com) server running on the same machine, to put each post on one rung of a ladder of six levels by what it talks about (a post does not need to give a reason or take a position: a headline or an earnings calendar is labelled by its subject), or to say that it does not talk about stocks or markets at all. The ladder measures the crowd's **appetite for risk, not whether it is bullish or bearish**: the closer to levels 1 and 2, the calmer the attention; the closer to 5 and 6, the more heated. A bullish post and a bearish post can stand on the same level, and the labels are never checked against price moves. These are **silver labels**: a model gave them, not a person; the [review table](#the-level-review-table) lets a person measure how often the model agrees, and a second, larger language model has already judged the same rows.

The script is written to run the full labelling on another machine (a Windows PC with a graphics card, through Git Bash); this repository holds the script, its checks, a sample of 40 posts labelled on a laptop, and the full label file and the review table made on that machine. Chapter 9 of the notebook learns from the full label file and reports both reviews.

### The seven labels

In ladder order, closest to cash first (the order of every table and of the review draw):

| # | Label | Meaning (as given to the model) |
| --- | --- | --- |
| 1 | `assets_dividends` | net assets and dividends: price to book (P/B), book value, trading below book value, net assets, the balance sheet, dividends, dividend yield, payouts |
| 2 | `earnings` | profits: price to earnings (P/E), earnings per share (EPS), profit, profit margins, net income, guidance, earnings that beat or miss expectations |
| 3 | `revenue_business` | revenue and the business: price to sales (P/S), revenue, revenue growth, sales, deliveries, units sold, users or subscribers, orders, products, how the business is going |
| 4 | `price_chart` | the chart: the price itself or a price level, its trend, breakouts, support, resistance, moving averages, RSI, volume, turnover, candlestick patterns |
| 5 | `story_macro` | a story: news, analyst ratings and price targets, policy, interest rates, inflation, big industry trends, narratives such as a new technology that will change the world |
| 6 | `emotion_only` | emotion only: the post talks about a stock or the market but only takes a position, shows a feeling or waits, without anything of levels 1 to 5, such as to the moon, it is over, just buy, holding on |
| — | `none` | not about stocks or markets at all: small talk, adverts for airdrops or giveaways, only mentions of people and links, or a post that cannot be read. **Not a level**: it is counted apart, so that such posts do not swell level 6. |

The prompt asks what the post pays attention to, not for the writer's reason: an earnings call or an earnings date is `earnings`, a rating or a price target is `story_macro`, a net asset value announcement is `assets_dividends`, even without a word of opinion. Three rules are part of the prompt:

- **Two or more levels: the one closest to cash.** A post about revenue and about a story is `revenue_business`.
- **About a stock or the market, but only a position, a feeling or waiting, nothing of levels 1 to 5: `emotion_only`.**
- **Not about stocks or markets at all, or unreadable: `none`.**

Two more values are not labels: `unparsed` (no sample gave a usable answer) and `disputed` (the most frequent label did not get enough votes, see below). Neither is used for training; their counts are reported apart.

### The data

[TimKoornstra/financial-tweets-sentiment](https://huggingface.co/datasets/TimKoornstra/financial-tweets-sentiment) on Hugging Face (MIT License), file `data/train-00000-of-00001.parquet` at the pinned revision `bba602698fd6f18226f6404fd8fb637ef67fa1eb` (38,091 rows on 1 November 2026; columns `tweet`, `sentiment` and `url`). The first command that needs it copies the file byte for byte to `data/raw/tim-financial-tweets-bba60269.parquet` (through a temporary file, so an interrupted download leaves nothing half-written) and reads only that copy afterwards; if the copy cannot be read, the script says to delete it and run again. No token is sent. The commands that read the dataset stop when `HF_ENDPOINT` points to anything other than `https://huggingface.co` (no mirror is used silently) and when they are not started through `scripts/prelabel_levels.sh` (which sets `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` and the other settings of `scripts/env.sh`).

- **Post ids**: `tim:<row>`, where `<row>` is the row's position in the parquet file, counted from 0 (the table as read, index reset). An empty `tweet` is taken as an empty text. **Any other code that reads the same file must number its rows the same way**, so that the labels can be joined back to their posts.
- **Text fingerprint** (`text_hash`): the first 8 hexadecimal digits (lower case) of the SHA-256 of the `tweet` text as it is (UTF-8, not stripped, case kept). It cannot give the text back; it shows that an id still points to the same text.
- **Only the text goes to the model.** The dataset's `sentiment` and `url` are never passed to the draw or put into a request.

### Which posts

Three of the six levels are rare in a random draw (a few dividend posts among hundreds), so posts that seem to talk about them are drawn first:

1. Posts whose text is empty after stripping spaces are left out; so are **repeated texts** (the same after stripping spaces, **case counts**), keeping the one with the smallest row.
2. Three keyword pools, in ladder order. A word or phrase matches when no letter or digit touches it on either side, in any case (`p/e` matches `P/E`; `dividend` does not match `dividendo`). A post that matches several pools belongs to the **first** of them (closest to cash, as in the prompt's rule).
   - `assets_dividends`: dividend, dividends, yield, payout, book value, p/b, price to book, nav, balance sheet, net asset, net assets
   - `earnings`: p/e, pe ratio, earnings, eps, profit, profits, margin, margins, guidance, net income
   - `revenue_business`: revenue, revenues, sales, p/s, growth, subscribers, users, deliveries, units
3. Every pool is taken whole, or drawn down to `--pool-cap` (1,500) when it is larger.
4. The remaining places up to `--count` (8,000) are drawn from **every post not taken yet** (pool posts above the cap included). When the pools alone hold more than `--count` posts, the draw stops instead of cutting.
5. All the posts taken are shuffled: that is the processing order. A run stopped half-way has labelled a random part, with about the same shares of the pools.

All randomness comes from one `random.Random(seed)` of Python's standard library (pools above the cap in pool order, then the fill, then the shuffle), on the posts sorted by row, never from NumPy or pandas: two machines with other NumPy or pandas versions draw the same posts in the same order. The **selection fingerprint** is the SHA-256 of the ids in processing order, joined by newlines; `show-selection` prints it, so two machines can compare their draws before a long run. With the defaults, the draw on 1 November 2026 was: 1 empty text and 39 repeated texts left out, 38,051 usable posts; pools of 627, 2,125 and 940 posts, taken 627, 1,500 and 940; 4,933 drawn at random; first ids `tim:26653, tim:2541, tim:33761, tim:26129, tim:6044`; fingerprint `86297c21de2f125962efd1279d6bbca46cab0b107e42ad9f09c4253fe16b0c5c`.

The counts "per pool" and "random" always mean **the step that drew a post**, not which keyword it contains: the random part has posts with keywords too. Because the pools are drawn first, the shares of the levels in the label file are **not** the shares in the crowd; only the random part gives a picture of those (the full check prints it).

**The full run uses the default draw** (`--count`, `--pool-cap` and `--seed` left alone), so that every machine labels the same posts in the same order; only `--samples` and `--min-votes` may be changed, see below.

### Asking the model and counting votes

Every post is asked `--samples` times (5). Sample *i* (counted from 0) uses the seed `--seed` + *i* (42, 43, 44, 45, 46) and the temperature `--temperature` (0.7), so the samples can differ. One request goes to Ollama's `/api/chat`: a system message (what the posts are, the ladder with its meanings, the rules), sixteen hand-written example posts with their answers (at least one per label, one with two levels, two with a position only, an earnings calendar, a price level to wait for and an airdrop advert; none of them is a post of the dataset, which the label command checks before it starts), then the post itself. The request is not streamed, allows at most 64 tokens per answer (the longest answer, `{"level": "revenue_business"}`, needs about 10) and uses Ollama's structured output with a JSON Schema that allows only `{"level": <one of the seven labels>}`. The answer is read as JSON; its `level`, stripped and in lower case, must be one of the seven.

- An answer that cannot be used, or a request that takes longer than `--timeout`: the sample is asked again with a fixed reminder added to the system message and the same seed, up to `--max-attempts` (3) attempts. A sample whose attempts all fail is a **failed vote** and does not count.
- The votes: the most frequent label among the valid votes is recorded when it has at least `--min-votes` (3) votes; otherwise the post is `disputed`; with no valid vote it is `unparsed`.
- The column `votes` holds *votes of the recorded (or most frequent) label* / *valid votes*: five times `earnings` gives `earnings,5/5`; four `earnings` and one `price_chart` give `4/5`; one failed vote and three `earnings` give `3/4`; two, two and one give `disputed,2/5`; no valid vote gives `unparsed,0/0`.
- `--min-votes` must be more than half of `--samples` and at most `--samples` (5 with 3, 3 with 2); the script refuses anything else. A recorded label therefore always has a majority, and there is never a tie for first place.
- The server cannot be reached (connection refused or reset, a server error 5xx): the script waits and tries again; when that fails too, the whole run stops and the current post is not written at all, not even when some of its samples were answered. Start the server and run the same command again.

### Setting up

The script needs Python 3.12 and only five packages, listed in `requirements-prelabel.txt` with the same pins as `requirements.txt` (pandas, NumPy, pyarrow, huggingface_hub, fsspec), and Ollama with the model installed. **Installing Ollama and the model is done by a person** (`ollama pull qwen2.5:7b`, about 4.7 GB); the script never downloads a model and stops before labelling when the model is missing. It talks only to the Ollama server on a loopback address (`127.0.0.1`, `::1` or `localhost` over `http://`), refuses any other address before anything else happens, ignores every proxy setting and needs no key or account. Neither check contacts Ollama.

On macOS or Linux, the environment of [Run locally](checks.md#run-locally) has everything; a machine that only pre-labels can use the short list instead:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-prelabel.txt
```

On Windows, use **Git Bash** (it comes with Git for Windows) and the same bash scripts; `scripts/env.sh` finds the Python of a Windows virtual environment (`.venv/Scripts/python.exe`) by itself:

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-prelabel.txt
```

The repository's `.gitattributes` keeps scripts and CSV files with LF line endings on every machine (Git on Windows would otherwise turn them into CRLF, and bash cannot run a script with carriage returns). The script prints in UTF-8 and line by line, so that tweets with emoji do not stop it in a Windows terminal and its progress shows up in Git Bash.

### Running

```bash
scripts/prelabel_levels.sh show-selection          # the draw, no Ollama: pools, keyword hits, first ids, selection fingerprint
scripts/prelabel_levels.sh show-prompt             # the fixed prompt, the answer format and their fingerprint
scripts/prelabel_levels.sh label --sample --limit 40 --samples 3 --min-votes 2   # the sample of this repository
scripts/prelabel_levels.sh label                   # the full run -> labels/levels-prelabel-v2.csv
scripts/prelabel_levels.sh label --retry-unparsed  # ask again only for the unparsed rows
scripts/prelabel_levels.sh check-file labels/levels-prelabel-v2.csv   # before committing it
scripts/prelabel_levels.sh review-template         # labels/levels-review-template.csv
scripts/prelabel_levels.sh export-review           # the review rows with their texts -> data/review/levels-review-with-text.csv
```

**The order for the full run** (on the machine that labels):

1. `show-selection` and `show-prompt`: the selection fingerprint and the prompt fingerprint must be the ones above and in [Prompt versions](#level-prompt-versions).
2. A short trial into `data/` (ignored by Git), for example `scripts/prelabel_levels.sh label --output data/prelabel/trial.csv --limit 40`, and read its seconds per post. Five samples per post are 40,000 requests for 8,000 posts; at 0.3 to 0.5 seconds per request that is about 3 to 6 hours (on the laptop that labelled the sample, 0.39 seconds per request, 1.17 seconds per post with three samples). The real time is what the trial shows.
3. The full run: `scripts/prelabel_levels.sh label`. Only `--samples` and `--min-votes` may differ from the defaults, and only together: three samples need two votes (`scripts/prelabel_levels.sh label --samples 3 --min-votes 2`). They can only be chosen for an empty (or new) file: a file that already has rows keeps the settings it was started with (see **Resuming**). When the full file is labelled with three samples, write it in the run's notes, because its votes are then out of 3, not 5.
4. `scripts/prelabel_levels.sh check-file labels/levels-prelabel-v2.csv` (with `--samples` and `--min-votes` as used); commit the file only when it passes.
5. `review-template`, then `check-file labels/levels-review-template.csv --labels labels/levels-prelabel-v2.csv`, and commit it.

**Resuming.** Every labelled post is appended as one line and flushed to disk at once. A new run reads the file and skips every id already in it, `unparsed` and `disputed` ones included. A partial last line, left by a run that was stopped while writing, is dropped and that post labelled again. A file whose rows come from another model or prompt version, or whose ids or fingerprints do not fit the data, stops the run instead of being added to. **The settings record**: the first run on a file writes its settings (count, pool cap, seed, samples, temperature, min votes, attempts, model, prompt version, keyword list, data revision and selection fingerprint) to `data/prelabel/<the file's path in the repository, with / as __>.settings.json` (for a file outside the repository, the first 16 hexadecimal digits of the SHA-256 of its full path); every later run compares its own settings with it and stops, naming the setting, when one differs. A file with rows but no record (copied from another machine) gives a warning and takes this run's settings; a row whose valid votes are more than this run's `--samples` stops the run in any case. `--limit N` caps the posts asked in one run. Every run adds one line to `data/prelabel/levels-runs.jsonl` (start and end, settings, posts, requests, seconds, failures, whether and why it stopped; no text). Progress goes to the terminal; redirect it into `data/` when the run is left in the background.

**`--retry-unparsed`** asks again only for the rows written as `unparsed`; `disputed` rows are never asked again, because too few votes is a valid result and asking again would be choosing the answer. A new result that is not `unparsed` (`disputed` too) replaces its row in place (the file is rewritten through a temporary file, so its order and row count stay the same). The same seeds are used, and the same request usually gets the same answer, so it mainly helps after timeouts and passing failures, not after bad answers.

### Options of `label`

| Option | Default | Meaning |
| --- | --- | --- |
| `--sample` | off | Write to `samples/levels-prelabel-sample.csv` instead of `labels/levels-prelabel-v2.csv`. Only the output changes: the data, the draw and the order are the same. |
| `--output` | as above | Label file. |
| `--source` | the pinned dataset | A local parquet file with the dataset's columns (for tests). |
| `--count` | `8000` | Posts to draw. Must stay at the default for the full run. |
| `--pool-cap` | `1500` | Most posts taken from one keyword pool. Must stay at the default for the full run. |
| `--seed` | `42` | Draw, order and review draw; sample *i* asks the model with seed + *i*. Must stay at the default for the full run. |
| `--samples` | `5` | Questions per post. |
| `--min-votes` | `3` | Votes the most frequent label needs; more than half of `--samples` and at most `--samples`. |
| `--temperature` | `0.7` | The model's temperature; at 0 the samples would hardly differ. |
| `--model` | `qwen2.5:7b` | Ollama model; it must already be installed. |
| `--host` | `http://127.0.0.1:11434` | Ollama server; loopback addresses only. |
| `--timeout` | `120` | Seconds one request may take; a timeout is a failed attempt. The first request also loads the model. |
| `--max-attempts` | `3` | Attempts per sample: the first question and two with the reminder. |
| `--connect-retries` | `3` | Extra tries when the server cannot be reached, before the run stops. |
| `--connect-wait` | `5` | Seconds between those tries. |
| `--limit` | none | Label at most this many posts in this run. |
| `--retry-unparsed` | off | Ask again only for the `unparsed` rows. |

`show-selection` takes `--source`, `--count`, `--pool-cap` and `--seed`; it reads the data and draws without contacting Ollama and prints the rows, the posts left out, every pool's posts and how many were taken, the random part, every keyword's hits, the first five ids, the selection fingerprint, the copy's SHA-256 and the keyword list's fingerprint (no text). `review-template` takes `--labels`, `--output`, `--size` (200) and `--seed` (42); `export-review` takes `--template`, `--labels`, `--source` and `--output`, and refuses an output path inside the repository but outside `data/`. Relative paths are relative to the repository.

**`check-file <csv file>`** checks the format of a label file or of a review table, telling them apart by their header, with nothing but the standard library (no dataset, no Ollama; it runs with `requirements-prelabel.txt` alone). Both kinds: UTF-8 without a BOM (a file saved by Excel usually starts with one, and the message says so), LF line endings only, a newline at the end. A label file: the six columns; `level` one of the seven labels, `unparsed` or `disputed`; `votes` as `N/M` with N ≤ M, `unparsed` exactly `0/0`, a label with a majority (N ≥ 1 and N > M / 2), `disputed` with N ≥ 1 and M ≥ 1; ids `tim:<number>`, each once; fingerprints of 8 lower-case hexadecimal digits; one model and one prompt version in the whole file. With `--samples N` no row may count more than N valid votes; with `--min-votes K` every label needs at least K votes and every `disputed` fewer. A review table: the three columns, ids `tim:<number>` each once, `prelabel` one of the six levels, `human_label` empty or one of the six levels or `none`; with `--labels <label file>` every id must be in that label file with that label. It prints one summary line and exits with 0, or lists the first problems with their line and column and exits with 1. `review-template` runs the same checks on the label file first. **Run it on the label file before committing it, and on the review table after filling it in.**

### The level files

| File | Rows |
| --- | --- |
| `labels/levels-prelabel-v2.csv` | the 8,000 posts of the default draw, labelled on a Windows machine (RTX 4060 Ti) with **`gemma3:12b`, five samples and three votes**, 13.5 hours without a break: 7,292 rows with 5/5 votes, 353 with 4/5, 337 with 3/5, 18 `disputed` (2/5), 0 `unparsed`; per label 695 `assets_dividends`, 991 `earnings`, 682 `revenue_business`, 1,186 `price_chart`, 2,506 `story_macro`, 1,157 `emotion_only`, 765 `none`. A run that adds to this file (resuming, `--retry-unparsed`) must pass `--model gemma3:12b --samples 5 --min-votes 3`, or the script stops |
| `samples/levels-prelabel-sample.csv` | the first 40 posts of the same processing order, labelled on a laptop with **`qwen2.5:7b`, three samples and two votes**: not the model of the full file |
| `labels/levels-review-template.csv` | the review table, 200 rows (made from the full file); `human_label` is still empty |
| `labels/levels-review-second-model.csv` | the same 200 rows judged by a second, larger language model (see [The level review table](#the-level-review-table)) |

Both label files have the same six columns, in this order, one row per post in processing order:

| Column | Meaning |
| --- | --- |
| `post_id` | The post's id, `tim:<row>` (see [The data](#the-data)). |
| `level` | One of the seven labels, `unparsed` or `disputed`. |
| `votes` | Votes of the recorded (or most frequent) label / valid votes, for example `4/5`. |
| `model` | The Ollama model that gave the label (`gemma3:12b` in the full file, `qwen2.5:7b` in the sample). |
| `prompt_version` | The prompt version (`v2`). |
| `text_hash` | The text fingerprint (see [The data](#the-data)). |

The sample and the full file number their posts the same way (both come from the same parquet file); they are still two files, because they were labelled with different settings. A label file never mixes models, prompt versions or settings; the script stops instead. **Do not open and save these files with Excel**: it adds a BOM and CRLF line endings, which `check-file` refuses.

Where the files come from: the ids and fingerprints refer to the TimKoornstra dataset (MIT License); the labels were given by a local model through Ollama with prompt v2: silver labels from a model, not human annotation.

### Level prompt versions

The prompt lives only in the script (never in a separate file, whose line endings could change on another machine): `PROMPT_VERSION = "v2"`, the labels and their meanings (`LEVELS_V2`), the hand-written examples (`EXAMPLES_V2`), the system message, the retry reminder and the answer format. Its fingerprint is the SHA-256 of `json.dumps({"first": <messages of a first request>, "retry": <messages of a retry>, "format": <answer format>}, ensure_ascii=True, sort_keys=True, separators=(",", ":"))`, with the placeholder `<post>` in place of the post; for v2 it is `3f8c06a7371553ff57b3894fbfabf2308743542c5089b226d0a40ab8ea0ce7fa`. **Version v1** asked for the reason the writer gives; it labelled only a first trial of the 40 sample posts, was replaced before any file labelled with it stayed in the repository, and is not in the script any more. **The released versions start with v2.** `show-prompt` prints the whole prompt and the fingerprint, and the quick check pins it (`LEVEL_PROMPT_FINGERPRINTS` in `scripts/check.py`). Once a file labelled with a version is committed, the text of that version never changes: a changed character needs a new version in the code, new file names and a new line in `LEVEL_PROMPT_FINGERPRINTS`. The seven labels and the two failure values are part of the files' format and do not change with a new prompt.

### The level review table

`labels/levels-review-template.csv` holds 200 rows for a person to check, with three columns: `post_id`, `prelabel` (the model's level) and `human_label` (empty). The rows are drawn from `labels/levels-prelabel-v2.csv`, leaving out `none`, `unparsed` and `disputed`, **taking the six levels in turn**: the rows of every level (in file order) are shuffled with their own `random.Random(42)`; then, round after round, every level in ladder order gives its next row, a level with no rows left being skipped, until 200 rows are drawn or none are left. The rows of the table are in drawing order. With enough rows in every level this gives 33 or 34 rows per level; a rare level gives all its rows and the other levels fill its places.

To fill it in, run `scripts/prelabel_levels.sh export-review`: it writes the same rows, in the same order, with the original texts to `data/review/levels-review-with-text.csv`, which Git ignores; **this file with the texts must never enter the repository.** Read a text there and write into `human_label` of the template one of the six levels, or `none` when the post does not talk about stocks or markets; then run `check-file labels/levels-review-template.csv --labels labels/levels-prelabel-v2.csv`. A level's agreement is the share of its rows whose `human_label` equals `prelabel`. Because every level has about the same number of rows in the table while the levels are not equally common, **an overall agreement must weight each level's agreement by that level's share of the rows of `labels/levels-prelabel-v2.csv` that have one of the six levels**; the plain share of matching rows in the table is not the overall agreement.

**The second-model review.** `labels/levels-review-second-model.csv` holds the same 200 rows, in the same order, with three columns: `post_id`, `prelabel` (as in the review table) and `review_label`, the level (or `none`) that a second, larger language model gave after reading each post on its own; where it judged a row as a borderline case, its own label was kept too. **These are not human gold labels**: they show how often two language models agree, not how often the pre-labels are right. The file holds ids and labels only, no text. Chapter 9 reports both reviews with the same measures (rows, strict agreement, agreement per level, the weighted agreement above, a confusion matrix of review labels against pre-labels). The human review, the column `human_label` of `labels/levels-review-template.csv`, is still empty and left for a person to fill in; once it is, chapter 9 reports both side by side.

## Data policy

The full dataset and everything computed from it (caches, executed notebooks, briefs, tables and quotes produced from the full data) stay in `data/`, which Git ignores. They are never committed, also not in the README or in `docs/`. Only the sample above and examples produced from the sample (or written by hand) may be committed; the examples in `docs/brief-format.md` and the sentences in the notebook are written by hand.

One exception: the four files of [Level pre-labels](#level-pre-labels) (`samples/levels-prelabel-sample.csv`, `labels/levels-prelabel-v2.csv`, `labels/levels-review-template.csv` and `labels/levels-review-second-model.csv`) are computed from the dataset, but they hold only post ids, levels, vote counts, the model name, the prompt version and a short text fingerprint, not a single character of any post, so they are committed. The same holds for the two-model files `labels/levels-gemma4-two-models.csv` and `labels/levels-disagreed-assets-374.csv` and for `labels/levels-two-models-plus-374.csv` and `labels/levels-spot-check-200.csv`. The copy of the dataset (`data/raw/tim-financial-tweets-bba60269.parquet`), the settings records and run log in `data/prelabel/`, and the level review rows with their texts (`data/review/levels-review-with-text.csv`) and every other working file of the reviews in `data/review/` stay in `data/`.

A second exception: the replay file `samples/replay-tweets.parquet` (see [The replay sample](#the-replay-sample)) holds posts of StephanAkkerman/financial-tweets with their text, drawn unchanged except that the authors were removed (no author name, screen name, picture or link column) and account names and links in the text were masked; it counts as a sample of the quick check, like the sample above. **The original tweet ids are not kept, because each one gives the address of its tweet** (the dataset's links are a fixed prefix followed by the id); the posts are named by a fingerprint of their masked text instead. **The texts are the original texts** apart from the masked account names and links: searching the web for a sentence of one can still find the original tweet and its author. The replay file is meant for the demonstration only, and neither the README nor `docs/` quotes any of its posts. The local copy of that dataset (`data/raw/stephan-financial-tweets-ad27fe2d.parquet`) and everything computed from it, including the replay's charts and briefs, stay in `data/`.
