# The notebook

## Chapters

Chapters: 0 The question and the data · 1 Loading · 2 A first look · 3 Cleaning · 4 Tokenization · 5 Training, validation and test sets · 6 Vectorization · 7 Models · 8 Evaluation · 9 Levels: what does a post pay attention to? · 10 Reading the crowd: two dashboards · 11 Replay: one ticker, week by week · 12 Paste box: read your own posts · 13 The brief: check and save. Chapters 1 and 2 read the posts, convert the dataset's labels to the notebook's order and mark the posts that name a ticker such as `$TSLA`; chapters 3 to 8 clean the posts, cut them into tokens, split them, turn them into three kinds of vectors (word counts, TF-IDF and averaged word vectors trained with Word2Vec), train a one-layer network on each, choose one with the validation set and evaluate all three on the test set against two baselines; chapter 9 learns the six levels (and `none`, for posts that are not about stocks) from the level pre-labels in this repository the same way and measures the labels against two reviews; chapter 10 reads any batch of posts with both models into two dashboards and a cross table (`read_the_crowd`); chapter 11 replays the dated tweets of one ticker from `samples/replay-tweets.parquet` week by week (or month by month) and puts three tickers side by side by month; chapter 12 reads posts pasted into one string; chapter 13 checks the brief against its format and saves it.

Besides the notebook, `scripts/prelabel_levels.sh` gives stock tweets one of six levels (what a post pays attention to, from assets and dividends to posts that give no reason at all) through a language model running on the same machine; chapter 9 learns from these labels (see [Level pre-labels](data-and-labels.md#level-pre-labels)).

Earlier, longer versions of this notebook read another dataset and had more chapters; they are in the repository's history.

## Run on Google Colab

The first code cell after the switches installs the packages Colab lacks (for example `emoji`, `contractions` and `gensim`) at the pinned versions; everything else, including TensorFlow/Keras and Hugging Face `tokenizers`, is used as Colab ships it, and the next cell prints the versions. The notebook reads the dataset straight from Hugging Face (`DATA_SOURCE`, an `hf://` address at a pinned revision, about 2.6 MB) without a token, and NLTK downloads its stop words and WordNet the first time. Chapter 9 reads the level label file and the two review files of this repository from GitHub (`LEVEL_LABELS_SOURCE`, `LEVEL_REVIEW_SOURCE`, `LEVEL_SECOND_REVIEW_SOURCE`, raw addresses of the `main` branch; they can be read only once the repository has been pushed, otherwise upload the files and give their paths). Chapter 11 reads the replay file of this repository from GitHub in the same way (`REPLAY_SOURCE`, the raw address of `samples/replay-tweets.parquet` on the `main` branch, about 1 MB; readable only once the repository has been pushed, otherwise upload the file and give its path). Nothing else is downloaded: the word vectors of chapters 6 and 9 are trained in the notebook. To read your own posts, change the text of `PASTED_POSTS` in chapter 12 (one post per line) and run its two cells again. The last chapter saves the brief to `data/brief.json` in the Colab session.

The notebook has not yet been run on Colab itself; it has been run locally with the same code path, including reading the `hf://` address directly.

## Switches

All switches are in the notebook's first code cell (tag `parameters`), one plain assignment per line, each with a comment of the form `# default: ...; ...`. Results are reported with the defaults. A switch marked "two-state" has one other value, and the quick check's second run flips all of them at once.

| Switch | Default | Other values | Meaning |
| --- | --- | --- | --- |
| `DATA_SOURCE` | `hf://datasets/TimKoornstra/financial-tweets-sentiment@bba602698fd6f18226f6404fd8fb637ef67fa1eb/data/train-00000-of-00001.parquet` | a local `.parquet` path with the columns `tweet` and `sentiment` (and optionally `row`) | Where the posts come from: the dataset's file at a pinned revision. |
| `WORK_DIR` | `data` | any folder | Cache and saved brief. |
| `RANDOM_SEED` | `42` | any integer | Seed for the working sample, the split, the networks and Word2Vec. |
| `SAMPLE_PER_CLASS` | `50000` | any positive integer | Most posts per class in the working sample. |
| `N_CLASSES` | `3` | two-state: `2` | Classes the models use: bearish, neutral and bullish; with 2 the neutral posts are left out. |
| `TICKER_ONLY` | `False` | two-state: `True` | With `True` the working sample keeps only posts that name a ticker. |
| `EMOJI_TO_WORDS` | `True` | two-state: `False` | Emoji become English words before special characters are removed; with `False` they are deleted. |
| `KEEP_NEGATIONS` | `True` | two-state: `False` | Negation words survive the stop word step; with `False` the plain NLTK list is used. |
| `BPE_VOCAB_SIZE` | `5000` | any positive integer | Target vocabulary of the subword tokenizer of chapter 4 (single characters are always kept). |
| `VOCAB_SIZE` | `5000` | any positive integer | Most words the word-count and TF-IDF vectorizers of chapter 6 keep. |
| `EPOCHS` | `5` | any positive integer | Passes over the training set in chapter 7. |
| `BATCH_SIZE` | `50` | any positive integer | Posts per training step in chapter 7. |
| `WORD2VEC_DIM` | `100` | any positive integer | Numbers in every word vector of chapter 6 (gensim's own default). |
| `WORD2VEC_WINDOW` | `5` | any positive integer | Words on each side that count as a word's neighbours in chapter 6 (gensim's own default). |
| `WORD2VEC_MIN_COUNT` | `5` | any positive integer | Uses in the training set a word needs to get a vector (gensim's own default). |
| `WORD2VEC_EPOCHS` | `5` | any positive integer | Passes of Word2Vec over the training set (gensim's own default). |
| `LEVEL_LABELS_SOURCE` | `https://raw.githubusercontent.com/Zhen131/ZHENNs_Ledger_Eyes/main/labels/levels-prelabel-v2.csv` | a local path such as `labels/levels-prelabel-v2.csv`, or another address with the same columns | The level label file chapter 9 learns from. The default address can be read only once this repository has been pushed to GitHub; without a network, use the local path (on Colab, upload the file first). May not be empty. |
| `LEVEL_REVIEW_SOURCE` | `https://raw.githubusercontent.com/Zhen131/ZHENNs_Ledger_Eyes/main/labels/levels-review-template.csv` | a local path, another address with the same columns, or `""` (not read) | The human review table (column `human_label`). |
| `LEVEL_SECOND_REVIEW_SOURCE` | `https://raw.githubusercontent.com/Zhen131/ZHENNs_Ledger_Eyes/main/labels/levels-review-second-model.csv` | a local path, another address with the same columns, or `""` (not read) | The review by a second, larger language model (column `review_label`). |
| `LEVEL_BALANCE` | `True` | two-state: `False` | With `True` chapter 9 draws the same number of posts from each of its seven classes (the size of the smallest class); with `False` it uses every labelled post. |
| `LEVEL_EPOCHS` | `20` | any positive integer | Passes over chapter 9's training set. |
| `REPLAY_SOURCE` | `https://raw.githubusercontent.com/Zhen131/ZHENNs_Ledger_Eyes/main/samples/replay-tweets.parquet` | a local path such as `samples/replay-tweets.parquet`, or another address of a file with the same columns | The replay file chapter 11 reads. The default address can be read only once this repository has been pushed to GitHub; the checks always pass the local path. |
| `REPLAY_TICKERS` | `["NVDA", "IBM", "SPY"]` | not meant to be changed | The three tickers of the replay file: the ones `REPLAY_TICKER` may name and the ones compared month by month. |
| `REPLAY_TICKER` | `"NVDA"` | two-state: `"SPY"` (or `"IBM"`) | The ticker replayed week by week: one of `REPLAY_TICKERS`, upper case, without `$`. |
| `REPLAY_START` | `"2026-04-06"` | any date `"YYYY-MM-DD"` | First day of the replay (from 00:00 UTC). The default is the first Monday after the gap in the data (see [The replay sample](data-and-labels.md#the-replay-sample)); the file reaches back to 2025-10-21. |
| `REPLAY_END` | `"2026-10-21"` | any date `"YYYY-MM-DD"` not before `REPLAY_START` | Last day of the replay, included (up to 00:00 UTC of the next day). The default is the last day of the file. |
| `REPLAY_BUCKET` | `"W"` | two-state: `"M"` | Weeks (Monday to Sunday, named by their Monday) or calendar months (named by their 1st). The three tickers are always compared by month. |
| `REPLAY_MIN_BUCKET_POSTS` | `20` | any positive integer | Fewest posts a week or month needs before its sentiment shares are drawn, and fewest posts on the ladder before its level shares are; below it the shares are left blank (`null` in the brief). |

The cell right after the setup cells checks the switches and stops with the switch's name on a value the notebook cannot work with.

## Interface

These names are fixed; later chapters build on them. Their parameters are locked by the quick check (`INTERFACE_NAMES` and `INTERFACE_PARAMETERS`, and for chapters 9 and 10 `LEVEL_INTERFACE_NAMES` and `LEVEL_INTERFACE_PARAMETERS`, in `scripts/check.py`).

| Name | Chapter | Meaning |
| --- | --- | --- |
| `df_all` | 1 | Every post of the data source: a pandas table with exactly the columns `post_id`, `text`, `label` and `has_ticker`, in file order. Nothing is removed while reading (empty and repeated posts stay). Created in chapter 1 and kept unchanged until the end of the notebook. |
| `post_id` | 1 | Stable id of a post: `tim:<row>`, the post's row in the full file, from 0. A file with a `row` column (the sample) takes the row from that column, so a post has the same id in the sample and in the full file, and the same id as in the level pre-label files. Derived from the position in the file, never from random numbers. |
| `text` | 1 | The post as written (`tweet` in the file); an empty value becomes an empty string. |
| `label` | 1 | 0 bearish, 1 neutral, 2 bullish (`LABEL_NAMES`), converted from the dataset's `sentiment` (0 neutral, 1 bullish, 2 bearish) by `RAW_TO_LABEL`. |
| `has_ticker` | 1 | True when the text names a ticker: `$`, 1 to 5 letters in any case, optionally a dot and one or two letters, with no letter or digit right before the `$` or right after the code (`TICKER_PATTERN`; the cell of chapter 1 is the only place the rule is written). Also a function, `has_ticker(texts)`, that gives the column for any texts. |
| `df` | 2 | The working sample: the classes in use, the same number of posts in each (at most `SAMPLE_PER_CLASS`), only posts with a ticker when `TICKER_ONLY`; columns `post_id`, `text`, `label`, `has_ticker`, and from chapter 3 `clean_text`. |
| `clean_texts(texts)` | 3 | Cleans raw texts with the current switches, the same steps in the same order as the cells of chapter 3; returns a pandas Series (same index when given a Series). |
| `CLASS_LABELS` | 5 | The labels in use, in column order: `[0, 1, 2]`, or `[0, 2]` with two classes. |
| `split_train_val_test(posts, seed, label_column="label", labels=None)` | 5 | Splits posts into training, validation and test sets, about 80 / 10 / 10, stratified by `label_column`, for any number of classes. Stops when a class of `labels` has no post or a class has fewer than `MIN_POSTS_PER_CLASS` (10) posts. Returns `(train, validation, test)`. |
| `train_df`, `val_df`, `test_df` | 5 | The three parts of the working sample. |
| `count_vectorizer`, `tfidf_vectorizer`, `word2vec_vectorizer` | 6 | The three vectorizers, fitted on the training set only. `word2vec_vectorizer.model` is the trained gensim Word2Vec model; its `transform` returns a dense float32 table, the other two sparse float32 matrices. Each has `vocabulary_` (word → position). |
| `vectorizers` | 6 | `{"count": ..., "tfidf": ..., "word2vec": ...}`. |
| `fit_vectorizers(cleaned_texts)` | 6 | Trains the three vectorizers anew on the given cleaned texts, the way chapter 6 does; returns a dictionary with the same keys. |
| `vectorize_texts(cleaned_texts, fitted=vectorizers)` | 6 | Turns cleaned texts into all three kinds of vectors; returns `{name: matrix}`, one row per text. |
| `to_targets(labels_of_posts, labels=CLASS_LABELS)`, `build_network(n_features, labels=CLASS_LABELS)`, `predict_proba(model, matrix, labels=CLASS_LABELS)`, `predict_labels(model, matrix, labels=CLASS_LABELS)` | 7 | The one-layer network and its helpers, for any number of classes: one sigmoid unit for two classes, one softmax unit per class for more; probabilities have one column per label of `labels`, a tie in `predict_labels` goes to the earlier column. |
| `class_scores(true_labels, predicted_labels, labels=CLASS_LABELS)`, `macro_f1(...)`, `evaluate(...)` | 7 | Per-class precision, recall, F1 and support; their mean F1; one row of the evaluation table. They sit in a cell of definitions only and work with any number of classes (pass the labels, for example `labels=list(range(6))` for six classes). |
| `models` | 7 | `{"count_network", "tfidf_network", "word2vec_network"}`, each with `model`, `vectors` (the key in `vectorizers`) and `history`. |
| `selected_model_name`, `selected_model`, `selected_vectorizer` | 7 | The model chosen by macro-F1 on the validation set (a tie goes to the model listed first), and its vectorizer. |
| `sentiment_proba(cleaned_texts)` | 7 | Class probabilities from the chosen model for any cleaned texts: a NumPy array, one row per text, one column per label of `SENTIMENT_PROBA_LABELS`; every row adds up to 1. |
| `SENTIMENT_PROBA_LABELS`, `BULLISH_COLUMN` | 7 | The label of each column of `sentiment_proba` (bearish first); the probability of bullish is the last column. |
| `score_texts(texts)` | 7 | Raw texts in: cleaned with `clean_texts`, scored with `sentiment_proba`; returns a pandas table, one row per text (same index when given a Series), with one probability column per class in use (`p_bearish`, `p_neutral`, `p_bullish`) and `call`, the class of the highest probability (a tie goes to the earlier column). |
| `train_post_ids` | 7 | The `post_id`s of the training set. |
| `df_all_is_sample` | 1 | `True` when `df_all` is a part of the full file (its ids come from a `row` column, as in the sample), `False` for the full file. Chapter 9 needs it to tell which label rows must be found. It is decided from the ids alone: `False` exactly when they are `tim:0`, `tim:1`, … in order without a gap. This assumes the full file is always read whole; a full file read with rows missing would be taken for a part, and chapter 9 would then stop requiring every label row to be found. |
| `LEVEL_LABELS` | 9 | The six levels, in ladder order: `["assets_dividends", "earnings", "revenue_business", "price_chart", "story_macro", "emotion_only"]`. Not the same as `LEVEL_LABELS` in `scripts/check.py`, which holds the seven labels of the label files (with `none`); the check makes sure the notebook's list equals its `LEVEL_SIX`. |
| `LEVEL_CLASSES` | 9 | The seven classes chapter 9's networks learn: `LEVEL_LABELS` and `"none"` (last). `none` is not a level. |
| `LEVEL_DISPLAY_NAMES` | 9 | Dictionary: each of the six levels → a short English name for charts (for example `"1 assets & dividends"`). Not called `LEVEL_NAMES`: in `scripts/prelabel_levels.py` that name is the list of the seven labels. |
| `LEVEL_GROUPS` | 9 | Dictionary: each of the six levels → one of three groups, `numbers` (levels 1 to 3), `chart_story` (4 and 5) or `emotion` (6); `none` is not in it. The groups are listed in order in `LEVEL_GROUP_NAMES`. |
| `level_train_df`, `level_val_df`, `level_test_df` | 9 | The three parts of chapter 9's posts, with the columns `post_id`, `level`, `text`, `has_ticker` and `clean_text`. |
| `level_vectorizers` | 9 | Chapter 9's three vectorizers, fitted on its own training set, with the keys of `vectorizers`. |
| `level_models` | 9 | `{"count_network", "tfidf_network", "word2vec_network"}`, each with `model` (seven softmax outputs), `vectors` and `history`. |
| `selected_level_model_name`, `selected_level_model`, `selected_level_vectorizer` | 9 | The network chosen by macro-F1 over the six levels on the validation set (a tie goes to the network listed first), and its vectorizer. |
| `level_proba(cleaned_texts)` | 9 | The chosen network's probabilities of the seven classes for any cleaned texts: a NumPy array, one row per text, columns in the order of `LEVEL_CLASSES`; every row adds up to 1. |
| `level_texts(texts)` | 9 | Raw texts in: cleaned with `clean_texts`, scored with `level_proba`; returns a pandas table, one row per text (same index when given a Series), with the columns `p_<class>` for the seven classes (`p_assets_dividends` … `p_none`) and `call`, the class of the highest probability, which may be `none` (a tie goes to the class closer to cash). |
| `level_review_agreement(table, label_column, weights)` | 9 | The agreement of a review table's labels (`label_column`, only the rows filled in) with its pre-labels: rows, strict agreement, agreement per level, weighted agreement (`weights`: each level's share of the label file's rows with one of the six levels) and the confusion matrix. |
| `crowd_from_calls(sentiment_calls, level_calls, sentiment_classes=None)` | 10 | Counts two equally long lists of calls (sentiment class names; names of `LEVEL_CLASSES`) into the same result as `read_the_crowd`, without any model. `sentiment_classes` lists the sentiment classes in use, bearish first; `None` takes them from `CLASS_LABELS` and `LABEL_NAMES`. A class in use without calls keeps its row, with a share of 0. |
| `read_the_crowd(texts)` | 10 | Raw texts in: both models' calls (`score_texts`, `level_texts`) counted into a dictionary with exactly these keys: `n_posts` (integer); `calls` (pandas table, one row per text, the index of the input when it is a Series and 0, 1, … otherwise; columns `sentiment` and `level`); `sentiment_shares` (dashboard 1: each sentiment class in use → share of all posts; with no post the keys stay and every value is `None`); `level_shares` (dashboard 2: each of `LEVEL_LABELS` → share of the posts **not** called `none`; when there are none, the keys stay and every value is `None`); `n_none` (integer: posts called `none`); `cross_counts` (pandas table: rows the sentiment classes in use, columns `LEVEL_LABELS`, posts not called `none`); `summary` (one English sentence, from a fixed template). |
| `draw_the_crowd(result)` | 10 | Draws the two dashboards and the cross table of `read_the_crowd`'s result. |
| `brief` | top | The result dictionary; see below. |
| `BRIEF_SCHEMA_TEXT`, `BRIEF_SCHEMA` | 11 | The format rules, identical to `docs/brief.schema.json`. |
| `brief_problems(document)`, `validate_brief(document)` | 11 | Every way a brief breaks the rules; raise when there is one. |
| `save_brief(brief, path)` | 11 | Converts, checks and writes a brief; writes nothing when the check fails. |
| `brief_path` | 11 | Where the brief was saved: `WORK_DIR/brief.json`. The checks read the brief from there. |

Chapters 11 and 12 add these names (not locked by the quick check):

| Name | Chapter | Meaning |
| --- | --- | --- |
| `read_replay(source)` | 11 | Reads the replay file from a path or a web address: `(table, SHA-256 of the bytes)`; the table has the six columns of [The replay sample](data-and-labels.md#the-replay-sample), the row in the file as its index. Stops naming `REPLAY_SOURCE` when the file cannot be read or lacks a column. |
| `replay_table`, `replay_sha256` | 11 | The replay file as read. |
| `replay_posts(table, tickers, start, end)` | 11 | The posts naming one of `tickers` (a list) from `start` at 00:00 UTC to the end of `end`. |
| `bucket_of(times, bucket)`, `bucket_starts(start, end, bucket)` | 11 | The Monday (`"W"`) or the 1st (`"M"`) of every time; every week or month of a period, in order, empty ones included. |
| `crowd_by_bucket(calls, times, bucket, start, end, min_posts)` | 11 | One row per week or month, counted with `crowd_from_calls`: `start`, `n_posts`, `n_with_level`, `level_counts`, `sentiment_counts`, `level_shares`, `sentiment_shares` (shares `None` below `min_posts`). |
| `read_crowd_of(texts)` | 11 | `read_the_crowd` for a Series of texts; with no text, the counts of no post without asking a model. |
| `replay_result` | 11 | The replay's numbers, saved as the brief's `replay` section. |
| `PASTED_POSTS` | 12 | The paste box: one post per line. |

### The brief

The brief has a fixed format, version **2.2**. [docs/brief-format.md](brief-format.md) describes it field by field (type, whether the field is always there, whether it may be `null`, what it means), says which posts each section covers and when the version changes; [docs/brief.schema.json](brief.schema.json) holds the same rules as a JSON Schema. In short:

- Top level, always present: `format_version` (the version above), `generated_at` (UTC, ISO 8601), `scope`, `dataset` (chapters 0 to 3), `sentiment` (chapters 4 to 8), `levels` (chapter 9: the level label file and how it matched the posts, the posts drawn per class, the split, the networks with their seven-class evaluation, confusion matrices and three groups, and both reviews; chapter 10's demonstration is not a result and is not in the brief) and `replay` (chapter 11: the replay file read, the ticker, the period, the counts and shares of every week or month, and the three tickers by month; no text of any post; chapter 12's paste box is not in the brief). The top level ends with `replay`: no further section is planned. Every section starts as `null` in the notebook and is filled by its chapter before the brief is saved.
- `scope`: `source` (the `DATA_SOURCE` value), `granularity` (`"batch"`: one result for the whole dataset), `tickers` (`"all"` or `"has_ticker_only"`, describing the working sample only), `n_classes`.
- A value that cannot be computed (for example a share with a zero denominator) is `null`, never 0, NaN or infinity, and only the fields the format document marks "Null: yes" may be `null`. `save_brief` converts numpy and pandas values to plain values (NaN and infinity become `null`), checks the result against the rules, and writes it only when it passes; the JSON writer also refuses NaN.
- The rules allow no other fields. Adding or changing a field means changing the rules, the format document and the format version together (see [Versions](brief-format.md#versions) and [Editing the notebook](#editing-the-notebook)).

## Editing the notebook

1. Edit `notebook/ledger_eyes.py` only.
2. Regenerate the notebook: `scripts/build_notebook.sh` (writes `notebook/ledger_eyes.ipynb`; cell ids come from the cell content, so an unchanged source gives a byte-identical file).
3. Run `scripts/check.sh quick`.

Changing the brief's format (a new field, a changed field): change `docs/brief.schema.json`; copy its text unchanged into `BRIEF_SCHEMA_TEXT` in the last chapter (13); set the new `format_version` in the rules' `const`, in the cell that creates `brief` and in `docs/brief-format.md`, following [Versions](brief-format.md#versions); update the field tables of `docs/brief-format.md`. The quick check fails until the two copies of the rules are identical, the document lists exactly the fields of the rules and every brief passes them. The locked counterexamples in `scripts/check.py` may only be added to.

Writing rules for the notebook: one cell does one thing; every code cell, or short run of related code cells, is preceded by an explanation cell; explanation cells are English, then a line with `***`, then Chinese; code comments are English only. New switches go into the parameters cell in the same form, all package installs stay in the single install cell right after it, and chapter 13 (check and save the brief) stays the last chapter: a new chapter goes before it.

### Text rules

The quick check scans every text file in the repository outside `data/` and `.venv/` and rejects:

- private numbering, in the forms the private log uses: file-name prefixes (two digits, optionally one of the capital letters A–D or Q, optionally a round suffix `-R` or `-` plus a number, then `_W` and a week number), review codes (two digits, a capital A–D, then `-R`), `W` followed by two digits, `Q` followed by two digits, and week numbers written in Chinese. A bare "two digits and a letter" is deliberately not flagged, because it collides with normal notation such as 50D (50 days) or 10B (10 billion). Before scanning, the check tests these rules on built-in examples (`NUMBERING_MUST_MATCH` and `NUMBERING_MUST_NOT_MATCH` in `scripts/check.py`): every log code form must be caught and no normal notation may be;
- names of chat assistants and their vendors, the two-letter capitalised abbreviation for artificial intelligence, and co-author trailers;
- local home paths and user names.

Chinese text is allowed only in the notebook's explanation cells, after the `***` line. The exact patterns are in `FORBIDDEN_PATTERNS` in `scripts/check.py`.
