# Validation Record

Checked on **24 December 2026**, using **Python 3.12.15** on macOS.

## Completed checks

| Check | Result |
| --- | --- |
| Editable installation with development dependencies | Passed |
| Dependency compatibility (`uv pip check`) | Passed |
| Offline test suite | 15 tests passed |
| Ruff lint and formatting | Passed |
| Download of public CSV samples | Passed |
| CLI inspection of both samples | Passed |
| Classification training and evaluation | Passed |
| Regression training and evaluation | Passed |

The offline suite covers path restrictions and symlinks, cache refresh, read-only inspection, captured `info()` output, input size and empty-file checks, preprocessing, repeatable evaluation, target validation, shared tool state, both agent loops, tool-call IDs, unknown tools, iteration limits, LCEL context, and CLI configuration errors.

The agent tests use scripted model responses while executing the actual registered tools. They validate orchestration, not real-model tool selection or answer quality.

## Sample results

These are local baseline measurements with seed 42 and an 80/20 split, not cross-validated performance estimates.

| Dataset | Target | Train / test rows | Metrics |
| --- | --- | --- | --- |
| `classification-dataset.csv` | `target` | 455 / 114 | Accuracy: `0.956140350877193` |
| `regression-dataset.csv` | `target` | 16,512 / 4,128 | R²: `0.8160975433399924`; MSE: `0.24098743032783193` |

The regression run retained the source file's exported `Unnamed: 0` index column as an input feature. Remove such identifiers when preparing a dataset for a meaningful predictive evaluation.

## Live model check

A minimal real request was attempted with the model identifier `gpt-6-luna`, using the existing API credential. The provider returned **`RateLimitError`**. This does not establish that the model is available to the account or that it works with the application's pinned SDK.

Real-provider validation of `summarize`, `ask --mode executor`, and `ask --mode manual` remains pending. Set an available `OPENAI_MODEL`, resolve the provider limit, and rerun these commands to validate the full workflow.

No live LLM result is claimed. Local data analysis and the offline orchestration checks completed independently of that provider failure.

## Live model recheck — 25 December 2026

The existing API credential successfully listed models, including `gpt-5.4-mini`. This establishes model-list access, not successful inference.

A minimal real request using the application's `Settings.create_model()` and pinned LangChain/OpenAI integration was attempted with `gpt-5.4-mini`, with automatic retries disabled for the probe. The provider returned HTTP **429**, `RateLimitError`, with code **`credit_balance_exhausted`** and type **`insufficient_quota`**.

Only `OPENAI_MODEL=gpt-5.4-mini` was set in the local, ignored `.env`; the credential and other settings were preserved. No successful live-model response or model/SDK compatibility is claimed. Full `summarize`, executor, and manual-agent validation remains pending until API credit is restored. Further model attempts were stopped after the quota error.

## Gradio interface — 25 December 2026

- Installed optional `gradio==6.34.0` alongside the existing pinned runtime libraries. `uv pip check` passed.
- Full offline suite: **22 passed**, comprising 15 core tests and 7 UI cases. UI coverage includes real CSV inspection, restricted paths, explicit target validation, actual local evaluation, both tool loops with scripted models, LCEL output, sanitized quota errors, and layout construction without initializing a provider model.
- Ruff lint and formatting passed for `src` and `tests`.
- Browser checks at `http://127.0.0.1:7860`: initial metadata/preview rendering, the missing-target error, and a real local classification evaluation returning accuracy `0.956140350877193`.
- The LCEL question button was tested against the real provider. It displayed the sanitized API-credit-exhausted error. No successful live LCEL or agent response is claimed; offline scripted tests remain separate evidence.
- Documented optional installation and launch commands in the README and usage guide. The interface screenshot at `docs/images/interface.png` was subsequently replaced with the project owner's supplied desktop capture on 25 December 2026.
