# qgen

This repo contains two programs that generate forecasting questions:

* [`generate_questions.py`](#generate_questionspy), which takes a single seed question or topic and generates questions for it.
* [`generate_suite.py`](#generate_suitepy), which generates questions from a file of seeds. This program uses a pool of worker process to generate questions for multiple seeds at once, and combines the results into a single spreadsheet.

This repo contains a single helper program:

* [`sync_prices.py`](#sync_pricespy), which keeps the price table used for cost figures up to date.


Both programs use the same workflow to generate a group of questions for each seed:

1. **Background Research**: Runs background research on a single seed. The results are shared between every question associated with a seed.
2. **Generation**: Generates a suite of questions for a seed.
3. **Validation and Repair**: Uses a suite of validators to double check whether a seed has certain desirable properties. If any validator fails, the question is then repaired and re-validated. If the repaired still fails a validation check, this process repeats up to two times before the question is droppped.
4. **Judging**: Each judge in the config scores the surviving question on a scale from  0 to 10.

We generate three types of: **binomial** (yes/no), **multinomial** (unordered options) and **ordinal** (ordered bins). 

## Quick start

There are two ways to provide the tool with input:

**1. To generate questions that riff off of a single topic or question**, use `generate_questions.py`:

```bash
# Generate questions based on a topic
python generate_questions.py --topic "Arctic sea ice" --binomial 2 --ordinal 1

# Generate questions based on a seed question. Each of the seed question's answers
# should be prefixed with --answer
python generate_questions.py --question "Will the Fed cut rates before 1 July 2027?" \
    --answer Yes --answer No --binomial 2
```

**2. To generate questions that riff off of each topic or question in a fle**, use `generate_suite.py`. By default, this program reads [`data/example_seeds.csv`](data/example_seeds.csv). We've configured this file with three example seeds as an example. See [Seed file](#seed-file)) for details:

```bash
python generate_suite.py --dry-run    # check the settings and see the plan, spending nothing
python generate_suite.py              # run every seed in data/example_seeds.csv
python generate_suite.py --seeds data/my_seeds.csv
```

The API keys should be set as environment variables — see [API keys](#api-keys).

## Setup

Using Python3.11, run:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### API keys

Our three programs reads model API keys from the following environmental variables. 


| Environment variable | Needed for |
| --- | --- |
| `OPENAI_API_KEY` | `gpt-*` models |
| `ANTHROPIC_API_KEY` | `claude-*` models |
| `GEMINI_API_KEY` | `gemini-*` models |
| `OPENROUTER_API_KEY` | models served through OpenRouter. Set `OPENROUTER_BASE_URL` to use another OpenAI-compatible endpoint. |

Currently, validation and judging use OpenAI models. Consequently,`OPENAI_API_KEY` is always needed. The current config (which runs each of the four stages on a `gpt-*` model) only needs this key.

## generate_questions.py

To generate questions from a topic, use the following template:

```bash
python generate_questions.py --topic "US-China semiconductor export controls" --binomial 3
```

To generate questions from a seed question, using the following template:

```bash
python generate_questions.py \
    --question "Will the Fed cut rates before 1 July 2027?" \
    --criteria "Resolves on the FOMC's published target range." \
    --answer Yes --answer No \
    --binomial 2 --multinomial 1 --ordinal 1
```
The question stem of a seed question is entered after the argument `--question` and each answer is entered after the argument `--answer`. A question needs at least two answers. To submit resolution criteria for a question, use the argument `--criteria`.

In both cases, `--binomial <int>`, `--multinomial <int>` and `--ordinal <int>` specify the number of binomial, multinomial and ordinal questions that should be generated. You must ask for at least one question.

### Options

| Flag | Meaning |
| --- | --- |
| `--question TEXT` / `--topic TEXT` | The seed topic or question. |
| `--criteria TEXT`, `--answer TEXT` (repeatable) | A question `--question`'s resolution criteria and answers. |
| `--binomial N`, `--multinomial N`, `--ordinal N` | How many questions of each type to generate. |
| `--select-best` / `--no-select-best` | Write only the best scoring questions to the output. The best scoring questions score above the `--select-best-threshold` and are in the top 50% of generated questions. |
| `--select-best-threshold SCORE` | Questions below this score are filtered out. (Default: 7.5). |
| `--token-report` | Prints a per-stage token and a cost report. |
| `--config PATH` | The config file that the program should use. (Default: `config/generate_questions.json`). |
| `--output-dir DIR` | The directory that outputs should be put into. (Default: `output_dir`). |
| `-v` / `-q` | More / less terminal output. |
| [model settings](#model-settings) | The model, effort, speed and token cap used for each stage and `--repair-attempts`. |


## generate_suite.py

```bash
python generate_suite.py                               # generate a question for every seed in the default seed file (data/example_seeds.csv)
python generate_suite.py --seeds data/my_seeds.csv     # specifies a different seed file
```
Since this program can consume hundreds of dollars (depending on its settings and the number of seeds questions), before starting question generation, `generate_suite.py` prints the question generation plan, which includes seeds, workers, models, etc. and explicitly asks the user whether it should `Start this run? [y/N]`. Pass `--yes` to skip this question.

### Seed file

A seed file is a pipe-delimited CSV with a header row and three columns. Answers are joined with `§§§`. Fields that contains a pipe, a quote or a line break should be quoted as usual for a CSV:

```
question|resolution_criteria|answers
Will NASA cancel Mars Sample Return before 1 October 2027?|"Resolves per NASA's announcements (""https://nasa.gov"")."|Yes§§§No
What will the 10y-2y Treasury spread be on 20 November 2027?|Resolved with FRED data.|Below 0%§§§0% to 1%§§§Above 1%
US midterm elections||
```
A row which contains one column is interpreted as a topic. `data/example_seeds.csv` is the seed file that the default config points at.
