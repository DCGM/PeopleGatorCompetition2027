# PeopleGatorCompetition2027

ICDAR 2027 Competition on Person Identity Discovery in Historical Documents.
Website: https://dcgm.github.io/PeopleGatorCompetition2027/

## Evaluation

```sh
uv run peoplegator-evaluate GROUND_TRUTH PREDICTIONS -m public/metadata.jsonl -o report.json
```

* `GROUND_TRUTH`: directory or zip with one `document_id/page_id.jsonl` per page (boxes with
  `type`: `face` or `mention`) and a `metadata.jsonl` listing **every** person, known and hidden.
* `PREDICTIONS`: directory or zip with one `document_id/page_id.jsonl` per page.
* `-m/--metadata`: the public `metadata.jsonl` given to participants; its IDs are the known ones.
  If left out, `PREDICTIONS/metadata.jsonl` is used.
* `-o/--output`: the full report as JSON: score, counts, identity mapping and every decision,
  traced to file and line.
* `--iou-face`, `--iou-mention`, `--min-shared`, `--label-averaging {micro,macro}`,
  `--pooling {dataset,document,page}`: evaluation settings.

Default thresholds live in one file,
[`src/peoplegator_competition/evaluation_defaults.json`](src/peoplegator_competition/evaluation_defaults.json):
the minimum IoU for face boxes and for mention boxes, and the minimum number of shared boxes
for mapping a new ID to a hidden person. The evaluator and the website demo both read it
(`web/evaluation_defaults.json` is a link to it), so changing it there changes both.

From Python: `peoplegator_competition.eval.evaluate_folders(...)` returns the same report as a
Pydantic `EvaluationReport`.

## Docker

The `Dockerfile` builds a runtime with uv (locked dependencies, no dev tools) on a slim
Python 3.13 image. It has no entrypoint: `peoplegator-evaluate` and `python3` with the package
installed are on `PATH`, so platforms such as Codabench can run their own command.

```sh
docker build -t peoplegator-eval:0.1.0 .
docker run --rm -v "$PWD/data:/data" peoplegator-eval:0.1.0 \
    peoplegator-evaluate /data/gt /data/pred -m /data/public/metadata.jsonl -o /data/report.json
```

With rootful Docker add `--user "$(id -u):$(id -g)"` so the report is owned by you; with
rootless Docker leave it out (container root already maps to your user).

## Development

The Python package lives in `src/peoplegator_competition` and is managed with [uv](https://docs.astral.sh/uv/).

```sh
uv sync                    # create .venv with the package and dev tools
uv run ruff format .       # format
uv run ruff check .        # lint (all rules, see pyproject.toml)
uv run pyright             # type check (strict; same as Pylance in VS Code)
uv run pytest              # tests
```
