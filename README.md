# PeopleGatorCompetition2027

ICDAR 2027 Competition on Person Identity Discovery in Historical Documents.
Website: https://dcgm.github.io/PeopleGatorCompetition2027/

## Development

The Python package lives in `src/peoplegator_competition` and is managed with [uv](https://docs.astral.sh/uv/).

```sh
uv sync                    # create .venv with the package and dev tools
uv run ruff format .       # format
uv run ruff check .        # lint (all rules, see pyproject.toml)
uv run pyright             # type check (strict; same as Pylance in VS Code)
uv run pytest              # tests
```
