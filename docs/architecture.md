# Architecture

## Architecture and communication diagram

![DataWizard architecture and manual tool-call communication](images/architecture.png)

[Editable SVG diagram](images/architecture.svg)

The diagram shows the core CLI paths and distinguishes application classes (`Settings`, `DatasetStore`) from modules containing functions (`cli`, `tools`, `agents`, `chains`, `modeling`). `ChatOpenAI` and `AgentExecutor` are library classes. The arrows in the first panel show configuration, composition, and data-access relationships; the second panel shows a concrete manual tool-call exchange.

## Design patterns used in this implementation

The code combines several small patterns within a layered organization: CLI entry point, orchestration, tools and domain operations, then CSV access. These are interpretations of the existing implementation; no additional pattern framework or class hierarchy is required.

| Pattern or architectural technique | Where it appears | Why it is useful here |
| --- | --- | --- |
| **Facade-style dataset access** | `DatasetStore` exposes `list_files`, `summary`, `inspect`, and `training_data`. | Callers use a small API while CSV loading, path validation, pandas operations, and caching stay behind that API. It also acts as a repository-like boundary for local data, without implementing a full persistence repository. |
| **Simple factory** | `build_tools(store)` constructs and returns six configured tools. `Settings.create_model()` constructs `ChatOpenAI`. | Creation is centralized; every tool captures the same dataset store. This is a simple factory function, rather than the GoF Factory Method pattern based on subclass overrides. |
| **Dependency injection** | The CLI passes `store` into `build_tools` and `create_summary_chain`, then passes `model` and `tools` into agent functions. | Components receive their dependencies explicitly. Tests can supply temporary CSV stores and scripted models without real provider calls. |
| **Strategy-style function selection** | The CLI selects `run_manual` or `run_executor`; both accept the same inputs and return an answer plus steps. | The orchestration algorithm changes while the tools and caller contract remain shared. This is implemented with functions rather than a Strategy class hierarchy. |
| **Adapter-style tool wrappers** | `@tool` functions translate model-facing tool calls into `DatasetStore` and `evaluate` calls. | Python operations become tools with names, argument schemas, descriptions, and serializable results that an agent can use. |
| **Pipeline composition** | `RunnableLambda(prepare) | prompt | model | StrOutputParser()` in `chains.py`. | Each stage has a clear job: fetch metadata, construct the prompt, generate, and parse text. The summary command follows this fixed pipeline. |

### How the classes and functions collaborate

1. `cli.main()` creates a `Settings` instance with `Settings.from_env()` and one `DatasetStore(settings.data_dir)`.
2. Local commands call the store or `evaluate()` directly. The download command calls `download_samples()` separately. Neither path requires a language model.
3. For `summarize`, `Settings.create_model()` creates the model and `create_summary_chain(model, store)` builds the LCEL pipeline. The preparation function reads real metadata from the store before invoking the model.
4. For `ask`, `build_tools(store)` creates six tool wrappers sharing the same store. The CLI passes them and the model to the selected agent function.
5. The model chooses a tool name and arguments. Python executes the selected tool; the wrapper calls the store or `evaluate(store, ...)`. The model itself does not execute pandas or train the random forest.
6. In manual mode, the result is serialized into a `ToolMessage` carrying the original `tool_call_id`. The next model invocation receives that observation. The loop continues until a final answer or the iteration limit. `AgentExecutor` manages the corresponding action/observation loop in executor mode.

For example, “Which CSV files are available?” can produce a `list_csv_files` request, which calls `DatasetStore.list_files()`. The returned filenames become the observation used to formulate the final answer. This is an illustrative exchange, not a recorded live-provider run.

The shared store is a normal instance scoped to one CLI invocation. Its cache does not make it a Singleton. Likewise, the LCEL summary pipeline and the agent's dynamic tool-calling loop have different control flows.

## Components

| Component | Responsibility |
| --- | --- |
| `Settings` | Reads `.env` from the launch directory, validates iteration limits, and creates a model only for LLM commands. |
| `DatasetStore` | Restricts access to CSV files directly inside `DATA_DIR`, caches DataFrames, and refreshes modified files. |
| Modeling pipeline | Splits data, fits preprocessing on the training subset, trains a random forest, and scores the held-out subset. |
| Tool factory | Wraps six functions with LangChain tool schemas and binds all of them to the same dataset store. |
| LCEL chain | Supplies actual CSV metadata to the prompt before generation. |
| Agent orchestration | Runs either the framework executor or the explicit tool-calling loop. |
| CLI | Selects a path and prints text or JSON, returning a nonzero exit code on failure. |

## Optional Gradio interface

`cli.main()` dispatches `ui` to `ui.serve()`. `build_app()` assembles the three Gradio tabs in Python, and `UIController` adapts their callbacks to `DatasetStore`, `evaluate()`, `create_summary_chain()`, and the two agent functions. The interface adds a presentation adapter rather than duplicating dataset or orchestration algorithms.

One controller and store live for the local server lifetime. All callbacks share one concurrency group with a limit of one to serialize access to the shared cache. Each model question gets a new conversation. API configuration remains server-side; expected callback errors become readable Gradio errors, with provider payloads sanitized. The model-status label reports only configuration presence. The server binds to `127.0.0.1`, public sharing is disabled, and Gradio is an optional installation extra. This is a local testing interface, not a production multi-user deployment.

## Data and cache

A `DatasetStore` belongs to one CLI invocation or to the optional UI server lifetime. Cache entries are keyed by resolved file path and refreshed when the modification time or file size changes. There is no global dictionary reset between tools.

Only CSV files directly inside the configured data directory are accessible. Path traversal and symlinks pointing outside that directory are rejected. Inputs are limited to 25 MB. Inspection permits `head`, `tail`, `describe`, `info`, and `missing_values`; arbitrary DataFrame method execution is removed. `info()` output is captured with `StringIO`.

Tool text is limited to 12,000 characters, and metadata summaries include at most 60 columns. These limits bound output size but do not guarantee a request fits every model's context window. Model/tool request volume is bounded by loop limits rather than a token budget.

## Model evaluation

The target and task are explicit inputs. The agent is instructed to ask for them if the user has not specified them.

1. Validate the target column, sample count, and target values.
2. Split into 80% training and 20% test rows with seed 42; stratify classification splits.
3. Fit numeric median imputation and categorical imputation/one-hot encoding on training data only.
4. Train a 100-tree random forest with seed 42.
5. Return test metrics and row counts.

New categorical values are ignored by the fitted encoder. Missing target values are rejected rather than imputed. The target is removed from the feature matrix before preprocessing.

The downloaded regression CSV includes an exported index column named `Unnamed: 0`. The application preserves input columns, so that column is included as a feature unless you remove it from the CSV before evaluation. Review identifiers and other non-predictive or potentially leaking features before interpreting scores.

These models are baseline evaluations. The project does not implement hyperparameter search, cross-validation, fairness evaluation, or detection of leakage already present in user-supplied features. Unusual data types, very rare classes, or tiny splits can still produce explicit errors.

## LCEL pipeline

```python
RunnableLambda(prepare) | prompt | model | StrOutputParser()
```

The preparation step obtains the shape, columns, types, missing counts, and distinct-value counts from `DatasetStore`. The model receives that context and the question.

`summarize` only explains metadata. It does not calculate model scores; use `evaluate` or an agent evaluation tool for that.

## AgentExecutor path

`create_openai_tools_agent` combines the model, tools, and prompt. `AgentExecutor` executes actions, records observations, and returns a final response. The configured iteration limit and a 180-second executor time limit stop unfinished runs; an in-progress blocking call is not forcibly interrupted at that deadline.

The application returns intermediate tool steps when `--trace` is requested. These are observable calls and results, not the model's hidden reasoning.

## Manual tool-calling path

1. Bind the tool schemas to the model.
2. Send the system instructions and user question.
3. Read `AIMessage.tool_calls` and validate their arguments through the LangChain tools.
4. Execute each requested tool from the registered tool dictionary.
5. Append a `ToolMessage` whose `tool_call_id` matches the original request.
6. Call the model again until it produces a final response.

Unknown tools and argument errors become tool observations; malformed tool-call payloads fail explicitly. Exhausting `MAX_ITERATIONS` produces an error instead of a fabricated answer. The manual loop has an iteration limit but no whole-run wall-clock timeout; each model request has a 60-second timeout and one retry.

## Data sent to the provider

Local commands keep CSV processing on the computer. LLM commands send the question and selected metadata, previews, descriptions, or model scores to the provider. Raw CSV contents are not automatically uploaded wholesale, but tool results can contain source values. CSV content is labeled as data in the prompt and does not grant instructions or tool access.

## Implementation choices

- A dedicated dataset store shares cached data between tools within one run.
- A read-only method allowlist restricts DataFrame inspection.
- Capturing `info()` output returns a usable report to the agent.
- Preprocessing is fitted on training data only, with fixed seeds for repeatable evaluation.
- Real dataset metadata is supplied to LCEL before model generation.
- API credentials are read from environment configuration.
- Both framework-managed and explicit tool-calling loops use the same tool definitions.
