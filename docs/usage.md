# Usage and Configuration

## Installation

Use Python 3.11 or 3.12, create a virtual environment, and install the application from its root directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` lists the runtime libraries and installs the local package. For tests and linting, run `python -m pip install -r requirements-dev.txt`.

## Gradio interface (optional)

```bash
python -m pip install -r requirements-ui.txt
python -m datawizard ui
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). The three tabs cover inspection, baseline evaluation, and LCEL/agent questions with tool traces. Use `--port 7861` for another port, or `python -m datawizard --data-dir /path/to/csv-files ui` for another dataset directory.

Copy CSVs directly into the configured data directory and refresh the list. For the sample classification evaluation, enter target column `target` and select classification. Inspection and evaluation work without an API key. Model-dependent actions read `.env` on the server and display API errors without exposing credentials. Each question starts a new conversation; dataset caching lasts until the UI server stops. Configuration presence does not verify API access or quota. Restart after editing `.env` and stop with Ctrl+C.

## Reproduce the UI result

Follow the [README testing walkthrough](../README.md#try-the-gradio-interface) for platform-specific setup, the browser steps, and the actual classification screenshot. The recorded result uses `classification-dataset.csv`, target `target`, task `classification`, and seed 42: 455 training rows, 114 test rows, and accuracy `0.956140350877193`.

To reproduce it in a second terminal while the UI runs, activate the same virtual environment from the project root and run:

```bash
python -m datawizard evaluate classification-dataset.csv --target target --task classification
```

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATA_DIR` | `data` | CSV directory, resolved relative to the launch directory. |
| `OPENAI_API_KEY` | Empty | Required only for `ask` and `summarize`. |
| `OPENAI_MODEL` | Empty | Explicit API model name; use one supporting tool calls. |
| `MAX_ITERATIONS` | `8` | Maximum agent turns, from 1 to 50. |

A global `--data-dir` option overrides `DATA_DIR`. Set it before the subcommand. Existing environment variables take precedence over `.env` values.

## Commands

| Command | LLM needed? | Result |
| --- | --- | --- |
| `download` | No | Fetches two public example datasets; existing files are retained. |
| `list` | No | Lists allowed CSV filenames. |
| `ui --port 7860` | Only for LLM actions | Starts the optional local Gradio interface. |
| `inspect FILE` | No | Shape, column names/types, missing counts, and distinct counts. |
| `inspect FILE --method head` | No | First five rows. |
| `inspect FILE --method info` | No | pandas DataFrame information. |
| `evaluate FILE --target COLUMN --task classification` | No | Random forest holdout accuracy. |
| `evaluate FILE --target COLUMN --task regression` | No | Random forest holdout R² and MSE. |
| `summarize FILE` | Yes | Explanation based on actual file metadata. |
| `ask "QUESTION"` | Yes | Tool-using agent response. |
| `ask "QUESTION" --mode manual --trace` | Yes | Explicit tool loop plus a trace of calls and results. |

The console script `datawizard` and `python -m datawizard` are equivalent. Use `--help` on the application or any subcommand for its arguments.

## Example workflow

```bash
python -m datawizard download
python -m datawizard list
python -m datawizard inspect classification-dataset.csv --method head
python -m datawizard inspect regression-dataset.csv --method info
```

Choose the exact target name shown by inspection. For your own file with a categorical target named `outcome`:

```bash
python -m datawizard evaluate my-data.csv --target outcome --task classification
python -m datawizard ask "Evaluate classification for my-data.csv using outcome as the target." --trace
```

The first command calculates directly; the second allows the model to select and execute the corresponding tool. Generated explanations should be checked against the returned metrics.

## Troubleshooting

| Problem | Action |
| --- | --- |
| No files listed | Check the working directory and `DATA_DIR`; files must be directly inside it. |
| Model configuration error | Set both `OPENAI_API_KEY` and `OPENAI_MODEL`. Offline commands work without them. |
| API authentication/model error | Verify the account's credentials and access to the chosen model. |
| API rate-limit error | Check provider rate limits and quota before retrying. |
| Unknown target | Inspect column names and supply the exact name. |
| Classification split error | Check that classes have enough samples for both train and test subsets. |
| Missing target values | Clean the target explicitly before evaluation. |
| Unsupported inspection method | Use `head`, `tail`, `describe`, `info`, or `missing_values`. |
| Agent reaches its limit | Narrow the question or adjust `MAX_ITERATIONS` within the supported range. |
