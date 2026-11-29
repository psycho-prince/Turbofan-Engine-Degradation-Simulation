# Contributing

Contributions should keep experiments reproducible and separate benchmark evidence from hypotheses.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

## Pull request checklist

- Describe the user-facing or research change and its motivation.
- Preserve engine-level train/validation separation and keep official test labels out of fitting.
- Document changes to features, labels, metrics, or data handling.
- Do not commit raw NASA archives, checkpoints, or fabricated benchmark scores.
- Include exact commands and environment details for any reported experiment.

## Style

Use type hints for public functions, keep the CLI usable from the repository root, and format Python with Ruff's default rules and the configured 100-character line length.
