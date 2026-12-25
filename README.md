# DataWizard — LLM-Powered Data Science with LCEL

A Python application for exploring CSV datasets and evaluating machine-learning baselines through a local Gradio interface, CLI commands, or a tool-calling assistant.

DataWizard uses **pandas** for inspection, **scikit-learn** for modeling, and **LangChain** for LCEL composition and model/tool orchestration. Dataset operations run as Python functions; the language model chooses tools and explains their results.

## Architecture overview

![DataWizard components and tool-call communication](docs/images/architecture.png)

The CLI connects configuration, a shared `DatasetStore`, and either local operations, an LCEL summary pipeline, or a tool-calling agent. The model requests tools; Python executes dataset inspection and evaluation.

The implementation uses facade-style dataset access, a simple tool factory, explicit dependency injection, interchangeable orchestration functions, and pipeline composition. See [architecture and design patterns](docs/architecture.md) for the component responsibilities and communication steps, or open the [editable SVG](docs/images/architecture.svg).

## Features

- Discover CSV files and inspect schemas, missing values, previews, and descriptive statistics.
- Reuse loaded datasets through a cache that refreshes when a file changes.
- Evaluate classification and regression with preprocessing and reproducible train/test splits.
- Explain actual dataset metadata with an LCEL chain.
- Compare `AgentExecutor` with a manual tool-calling loop.
- Inspect executed tool names, arguments, and results with `--trace`.

## Three execution paths

| Path | Command | How it works |
| --- | --- | --- |
| Local Python | `inspect`, `evaluate` | Runs dataset tools directly, without an LLM. |
| LCEL | `summarize` | Reads real metadata, builds a prompt, calls the model, and parses text. |
| Agent | `ask` | Lets the model request tools, executes them, and returns observations until a final response or a limit. |

```text
Local:  CSV → pandas / scikit-learn → measured results

LCEL:   CSV metadata → Prompt → LLM → String parser

Agent:  Question → LLM → Tool call → Python result
                      ↑                 ↓
                      └── Observation ──┘
                          ↓
                     Final response
```

## Try the Gradio interface

The optional Python interface lets you test the same components in a browser.

### Launch the application

Clone the repository first:

```bash
git clone https://github.com/mohamed-habib-jaberi/datawizard-lcel.git
cd datawizard-lcel
```

From this project root, use Python 3.11 or 3.12. Create `.venv` only on the first run; if it already exists, start with activation.

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ui.txt
python -m datawizard download
python -m datawizard ui
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ui.txt
python -m datawizard download
python -m datawizard ui
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). The server binds to loopback with public sharing disabled. Use `python -m datawizard ui --port 7861` if that port is occupied. `python -m pip install ".[ui]"` is an alternative installation command.

| Tab | What to try | API required? |
| --- | --- | --- |
| **Inspect data** | Select a CSV, view its first five rows, and inspect metadata, missing values, or a pandas report. | No |
| **Evaluate a model** | Enter an explicit target column and choose classification or regression to compute holdout metrics. | No |
| **Try LCEL & agents** | Compare LCEL summary, AgentExecutor, and the manual tool loop; inspect executed tool calls and results. | Yes |

### Reproduce the result shown below

1. Open the local interface and select **classification-dataset.csv**.
2. Open **Evaluate a model**. On a narrow screen, this tab may be inside the **More tabs** menu.
3. Enter **target** in **Target column** and keep **classification** selected.
4. Click **Run evaluation** and read **Measured results**.

The screenshot below was supplied by the project owner on 25 December 2026 and shows the Gradio interface. It shows a local evaluation with **455 training rows**, **114 test rows**, and **accuracy 0.956140350877193 (95.61%)**, using seed 42. This result is measured locally and does not require API credit. It is a single holdout baseline, not a cross-validation result.

![Actual Gradio classification result: 455 training rows, 114 test rows, and 95.61 percent accuracy](docs/images/interface.png)

The displayed results are from the last completed classification run. Changing the task selector alone does not rerun evaluation.

Add your own CSV files directly to `data/`, then click **Refresh datasets**. Inspect their columns before choosing the target.

### Test the same operations from the terminal

The UI server occupies its terminal. Open a second terminal in the project root and activate `.venv` there using the command for your operating system above.

```bash
python -m datawizard list
python -m datawizard inspect classification-dataset.csv --method head
python -m datawizard inspect regression-dataset.csv --method info
python -m datawizard evaluate classification-dataset.csv --target target --task classification
python -m datawizard evaluate regression-dataset.csv --target target --task regression
```

The classification command reproduces the accuracy shown in the screenshot. The regression command returns R² and mean squared error. Both include train/test row counts. Inspection and evaluation run locally without an API key.

### Test LCEL and both agent modes

Set `OPENAI_API_KEY` and `OPENAI_MODEL` in `.env`, ensure that the associated API organization has available credit, and restart the UI after editing configuration. Then try **Try LCEL & agents**, or run:

```bash
python -m datawizard summarize classification-dataset.csv
python -m datawizard ask "List available datasets and describe their columns." --mode executor --trace
python -m datawizard ask "List available datasets and describe their columns." --mode manual --trace
```

`summarize` returns an explanation of actual metadata. Both `ask` commands return an answer and a trace of executed tools, their arguments, and their results. The latest real-provider check was blocked by exhausted API credit; these commands are instructions to reproduce the workflow, not evidence of a successful live-model run.

### Run the automated checks

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

With the UI dependencies installed, the recorded offline result is **22 passed**. These checks do not consume API credit.

### Configuration and session behavior

The interface reads credentials from server-side environment configuration; it has no API-key input. “Model configuration: present” means settings exist, not that connectivity, model access, or quota has been verified. Provider quota failures appear as readable errors. LLM requests may incur charges and send metadata or tool results to the provider.

Each question starts a new conversation. The interface shares a `DatasetStore` for the server lifetime and serializes its callbacks; the CLI cache remains scoped to one command. Restart the server after changing `.env`. Use **Ctrl+C** in the terminal to stop it. Gradio is an optional dependency and is not required for ordinary CLI commands.

## Components and responsibilities

The core application defines `Settings` and `DatasetStore`. The optional `UIController` adapts those components to Gradio callbacks. Orchestration and tool construction use functions; `ChatOpenAI` and `AgentExecutor` are provided by libraries.

| Component | Responsibility | Source |
| --- | --- | --- |
| `Settings` | Reads environment configuration, validates the iteration limit, and creates the chat model when an LLM command needs it. `@dataclass(frozen=True)` prevents normal reassignment of configuration fields. | [config.py](src/datawizard/config.py) |
| `DatasetStore` | Owns CSV path validation, loading, inspection, and the per-process DataFrame cache. | [datasets.py](src/datawizard/datasets.py) |
| `build_tools(store)` | Creates six model-facing tools that share one store. | [tools.py](src/datawizard/tools.py) |
| `evaluate(store, ...)` | Fits preprocessing and a random forest on training data, then computes held-out metrics locally. | [modeling.py](src/datawizard/modeling.py) |
| `create_summary_chain(model, store)` | Composes metadata preparation, prompting, model invocation, and text parsing with LCEL. | [chains.py](src/datawizard/chains.py) |
| `run_executor` / `run_manual` | Implement two orchestration strategies using the same model, tools, and system instructions. | [agents.py](src/datawizard/agents.py) |
| `cli.main()` | Creates dependencies, selects the requested execution path, and prints its result or launches the interface. | [cli.py](src/datawizard/cli.py) |
| `UIController` / `build_app()` | Connect Gradio components to existing data operations, LCEL, and agents; sanitize API errors. | [ui.py](src/datawizard/ui.py) |

## AgentExecutor and the tool-calling lifecycle

`AgentExecutor` manages an agent's execution loop. The model-backed agent determines the next action; the executor invokes the requested tool and passes its result back as an observation. This repeats until the agent returns a final answer or an execution limit is reached.

In [agents.py](src/datawizard/agents.py), `create_executor()` first builds the agent, then gives it to the executor:

```python
agent = create_openai_tools_agent(model, tools, prompt)
return AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=max_iterations,
    max_execution_time=180,
    early_stopping_method="force",
    return_intermediate_steps=True,
    verbose=False,
)
```

| Setting | Purpose in this project |
| --- | --- |
| `agent` | Combines the model, tool descriptions, and prompt to determine the next action or final response. |
| `tools` | Supplies the six executable tools available to the agent. |
| `max_iterations` | Bounds execution-loop iterations; one iteration may contain multiple tool calls. |
| `max_execution_time=180` | Sets a time limit checked by the loop. It does not forcibly interrupt an already-blocking call. |
| `early_stopping_method="force"` | Returns a stopped response if the configured limits are reached before completion. |
| `return_intermediate_steps=True` | Returns actions and observations so the application can expose a tool trace. |

`run_executor()` starts the loop and converts the returned intermediate steps into a common answer/steps structure:

```python
result = create_executor(model, tools, max_iterations).invoke({"input": question})
trace = [
    {"tool": action.tool, "arguments": action.tool_input, "result": observation}
    for action, observation in result["intermediate_steps"]
]
return {"answer": result["output"], "steps": trace}
```

For example, “Which CSV files are available?” can follow this exchange:

1. The model requests `list_csv_files`.
2. The executor invokes that tool, which calls `DatasetStore.list_files()`.
3. The filenames are returned as an observation.
4. The model uses that observation to produce its answer.

This is an illustrative exchange, not a recorded successful provider run. The model chooses operations and explains observations; Python performs CSV access and model evaluation. `--trace` exposes executed tool names, arguments, and results, rather than hidden model reasoning.

### Why also implement a manual loop?

`run_manual()` makes the same orchestration responsibilities explicit: bind tools, invoke the model, select tools from a registry, execute them, and attach each observation to its original call. These are excerpts from that function:

```python
bound = model.bind_tools(tools)
registry = {tool.name: tool for tool in tools}
```

After receiving a tool request, the function resolves the name, checks for an unknown tool, and invokes a known tool inside error handling:

```python
selected = registry.get(call["name"])
```

```python
result = selected.invoke(call["args"])
```

The observation is then added to the conversation:

```python
ToolMessage(
    content=json.dumps(result, ensure_ascii=False, default=str),
    tool_call_id=call["id"],
    name=call["name"],
)
```

The matching `tool_call_id` associates the observation with the request that produced it. The next invocation receives the accumulated messages. Both modes return `answer` and `steps` on success; their stopping behavior differs: the manual loop raises an error at its iteration cap, while the executor uses its configured forced-stop response. Conversation history and cached data are not persisted between CLI invocations.

## Design patterns and implementation decisions

The architecture separates the CLI, orchestration, tool wrappers, data operations, and CSV access. The following patterns describe concrete roles in the implementation. Several use ordinary functions instead of inheritance-based class hierarchies.

### 1. Facade-style access through DatasetStore

**Problem:** CSV callers would otherwise repeat path validation, pandas loading, file-size checks, and cache handling.

**Implementation:** `DatasetStore` exposes operations such as `summary()` and `inspect()`. Inside `summary()`, loading is delegated to the shared access method:

```python
df = self.load(file_name)
```

`load()` resolves the permitted path and checks the file size. It reuses a cached DataFrame while the file's modification time and size remain unchanged, and reads it again when that fingerprint changes.

**Benefit:** Tools, local commands, and LCEL metadata preparation share one data-access policy. The cache belongs to one store instance and lasts for one CLI invocation or the local UI server lifetime; this is instance sharing, not a Singleton. Fingerprint-based invalidation also does not detect every possible content change if size and modification time are preserved.

### 2. Simple factories for configured components

**Problem:** Object construction and configuration should stay consistent across execution paths.

**Implementation:** `Settings.create_model()` centralizes `ChatOpenAI` configuration, including credentials, model name, temperature, request timeout, and retry limit. `build_tools(store)` constructs and returns the six tools around the supplied store.

```python
model = settings.create_model()
```

**Benefit:** Callers request a prepared component without duplicating its construction details. These are simple factory methods/functions, rather than the GoF Factory Method pattern based on subclass overrides.

### 3. Dependency injection through function parameters

**Problem:** Components that create their own stores or model clients are harder to test and can accidentally use separate caches.

**Implementation:** The CLI creates configuration and the store, then passes dependencies into the chain or agent functions:

```python
settings = Settings.from_env(args.data_dir)
store = DatasetStore(settings.data_dir)
```

The chain receives its dependencies explicitly through `create_summary_chain(model, store)`. For agents, `build_tools(store)` captures the same store in its nested tool functions.

**Benefit:** Tests can supply temporary datasets and scripted model implementations. No dependency-injection container is necessary. The CLI owns its store for one command. The UI shares a store with callbacks serialized through one Gradio concurrency group; this does not establish thread-safe arbitrary concurrent access.

### 4. Adapter-style wrappers for agent tools

**Problem:** Dataset operations need a model-facing interface with a name, description, and argument schema.

**Implementation:** A wrapper in [tools.py](src/datawizard/tools.py) adapts the store API into a LangChain tool:

```python
@tool
def list_csv_files() -> list[str]:
    """List CSV file names inside the configured data directory."""
    return store.list_files()
```

The decorator exposes the function as a tool. Its docstring describes the operation, and its parameter annotations describe accepted inputs for tools that take arguments. Evaluation wrappers similarly delegate to `evaluate(store, ...)`.

**Benefit:** Data operations remain callable from Python while the agent uses structured tool calls. Tool schemas validate arguments, and `DatasetStore` applies file-access rules; prompt instructions alone are not the enforcement mechanism. Expected operation errors are converted to tool-readable results by the local `run()` helper where used.

### 5. Strategy-style orchestration selection

**Problem:** Compare framework-managed and explicit execution without duplicating dataset tools or changing the CLI's success-result contract.

**Implementation:** The CLI selects one of two functions with matching inputs:

```python
run = run_manual if args.mode == "manual" else run_executor
result = run(model, build_tools(store), args.question, settings.max_iterations)
```

**Benefit:** The caller can switch orchestration through `--mode`, and tests exercise both algorithms with scripted models. This is a functional implementation of strategy selection; the two implementations retain their own error and timeout behavior.

### 6. Pipeline composition with LCEL

**Problem:** Metadata explanation needs an ordered workflow that supplies real CSV context before generation.

**Implementation:** [chains.py](src/datawizard/chains.py) uses LangChain Expression Language (LCEL):

```python
return RunnableLambda(prepare) | prompt | model | StrOutputParser()
```

| Stage | Responsibility |
| --- | --- |
| `RunnableLambda(prepare)` | Reads `store.summary(file_name)` and associates its JSON representation with the question. |
| `prompt` | Builds the messages from that context and the question. |
| `model` | Generates an explanation using the supplied metadata. |
| `StrOutputParser()` | Extracts the response as text. |

The `|` operator composes the stages: each stage's output becomes the next stage's input. The CLI starts the chain with `invoke()` and a dictionary containing `file_name` and `question`.

**Benefit:** Data retrieval, prompt construction, generation, and parsing have explicit boundaries. `summarize` follows a fixed LCEL pipeline; `ask` follows dynamic tool requests. The metadata pipeline does not compute predictive scores—those come from `evaluate()` or the evaluation tools.

## Engineering goals and validation

The implementation demonstrates explicit dependency wiring, reusable tool interfaces, interchangeable agent orchestration, and separation of measured data results from generated explanations. The design keeps model-dependent commands separate from local inspection and evaluation.

The offline suite covers cache invalidation, restricted CSV access, target validation, reproducible evaluation, tool execution in both agent modes, matching tool-call identifiers, and actual metadata in the LCEL prompt. **22 tests passed with the optional UI installed on 25 December 2026** (15 core tests and 7 UI cases). Without Gradio, the UI test module is skipped. The agent tests execute real tools with scripted model responses, so they establish orchestration behavior rather than live-model tool selection or answer quality.

The latest real-provider probe returned HTTP 429 with `credit_balance_exhausted`. End-to-end live validation of LCEL and both agent modes remains pending. Model/API compatibility and response quality should be checked after quota is available. See the [validation record](docs/validation.md) for measurements and provider-check details, and [architecture notes](docs/architecture.md) for data-handling and evaluation limitations.

## Project structure

```text
DataWizard - LLM-Powered Data Science LCEL/
├── src/datawizard/
│   ├── __main__.py       # python -m datawizard entry point
│   ├── cli.py            # Command-line interface
│   ├── config.py         # Environment settings and model initialization
│   ├── datasets.py       # CSV access, cache, and inspection
│   ├── modeling.py       # Preprocessing and model evaluation
│   ├── tools.py          # LangChain tools bound to one dataset store
│   ├── chains.py         # LCEL summary pipeline
│   ├── agents.py         # Executor and explicit tool loops
│   ├── download.py       # Public sample downloads
│   └── ui.py             # Optional Gradio layout and controller
├── tests/                # Offline tests with scripted model responses
├── docs/                 # Architecture, usage, and validation
├── data/                 # Downloaded or user-provided CSV files
├── .env.example
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── requirements-ui.txt   # Optional Gradio installation
```

## Installation and first run

### 1. Install prerequisites

- **Python 3.11 or 3.12**, including `pip` and `venv`. Download Python from [python.org](https://www.python.org/downloads/) if needed. On Windows, enable the Python launcher during installation.
- **Internet access** to install dependencies and download the sample datasets.
- **OpenAI API access**, only if you want to use `summarize` or `ask`. Local inspection and model evaluation work without an API key.

Check your Python version:

**macOS / Linux**

```bash
python3.12 --version
```

**Windows PowerShell**

```powershell
py -3.12 --version
```

The commands below use Python 3.12. If you installed Python 3.11, use `python3.11` or `py -3.11` when creating the environment. Python 3.13 and later are outside this project's declared compatibility range.

### 2. Open the project directory

Clone the repository and enter the project root:

```bash
git clone https://github.com/mohamed-habib-jaberi/datawizard-lcel.git
cd datawizard-lcel
```

If you downloaded a ZIP archive or already have the project locally, open the folder containing `pyproject.toml`, `requirements.txt`, and `src/`.

Keep this directory as your working directory for the following commands. Configuration and the default `data/` directory are resolved from here.

### 3. Create and activate a virtual environment

A virtual environment isolates this project's libraries from your other Python projects. Create it once, then activate it whenever you open a new terminal.

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation scripts, use Command Prompt and run `.venv\Scripts\activate.bat`, or run commands directly with `.venv\Scripts\python.exe` instead of `python`.

Verify that Python points to the environment:

```bash
python -c "import sys; print(sys.executable)"
```

The printed path should contain `.venv`. On Linux, if environment creation reports that `venv` or `ensurepip` is unavailable, install your distribution's venv package for the selected Python version and retry.

### 4. Install the application and libraries

With the environment activated:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` installs LangChain, the OpenAI integration, pandas, NumPy, scikit-learn, and python-dotenv. Its final `-e .` line installs DataWizard itself in editable mode, using `pyproject.toml`. This makes the `src/datawizard` package importable and registers the `datawizard` command.

Installation may take a few minutes. Verify it with:

```bash
python -m pip check
python -m datawizard --help
```

`pip check` should report no broken requirements. The help output should list `download`, `list`, `inspect`, `evaluate`, `summarize`, `ask`, and `ui`.

CLI commands print results in your terminal; `ui` launches the optional Gradio browser interface. After activation, `datawizard` can also be used instead of `python -m datawizard`.

### 5. Download the sample datasets

```bash
python -m datawizard download
python -m datawizard list
```

The downloader creates `data/` if needed and saves two public CSV files. Existing files are retained. The list command should show:

```text
classification-dataset.csv
regression-dataset.csv
```

You can also copy your own CSV files directly into `data/`. To use another directory, place the global `--data-dir` option before the subcommand:

```bash
python -m datawizard --data-dir /path/to/csv-files list
```

### 6. Run local analysis without an API key

Inspect the dataset structure and preview its rows:

```bash
python -m datawizard inspect classification-dataset.csv
python -m datawizard inspect classification-dataset.csv --method head
python -m datawizard inspect classification-dataset.csv --method info
python -m datawizard inspect regression-dataset.csv --method describe
```

The downloaded samples both use a column named `target`. Run the baseline evaluations:

```bash
python -m datawizard evaluate classification-dataset.csv --target target --task classification
python -m datawizard evaluate regression-dataset.csv --target target --task regression
```

Classification returns holdout accuracy; regression returns R² and mean squared error. Both results include the training and test row counts. For your own CSV, inspect its columns first and replace `target` with the intended target name.

After downloading the samples, these commands work locally without an LLM or Internet connection.

### 7. Configure model access for LCEL and agents

This step is needed only for `summarize` and `ask`.

Create `.env` from the template once:

**macOS / Linux**

```bash
cp .env.example .env
```

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

If `.env` already exists, edit it directly instead of copying over it. Open it in your editor and set:

```dotenv
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=your_available_tool_calling_model
DATA_DIR=data
MAX_ITERATIONS=8
```

Replace both placeholder values. Use a model identifier available to your OpenAI API account that supports tool calling; the application does not choose a default model. API requests may incur charges and require available quota.

Keep the key in `.env`, which is excluded by `.gitignore`. Environment variables already set in your terminal take precedence over `.env` values. LLM requests send your question and relevant tool results or metadata to the provider.

### 8. Run LCEL and the agents

Explain metadata through the LCEL pipeline:

```bash
python -m datawizard summarize classification-dataset.csv
```

Run the framework-managed agent:

```bash
python -m datawizard ask "List available datasets and describe their columns." --trace
```

Run the explicit tool-calling loop:

```bash
python -m datawizard ask "List available datasets and describe their columns." --mode manual --trace
```

`--trace` includes executed tool names, arguments, and results. Each command starts a new conversation. The cache lasts for the current Python process, and conversation history is not persisted between invocations.

### 9. Install development tools and run checks (optional)

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

`requirements-dev.txt` installs the application plus pytest and Ruff. The automated tests run offline with scripted model responses; they do not consume API credits.

### 10. Stop and return later

Each command exits after printing its result. Use **Ctrl+C** to interrupt a running command. Leave the virtual environment with:

```bash
deactivate
```

When returning, open the project folder and reactivate `.venv` using step 3. You do not need to recreate the environment or download existing datasets. Re-run the installation command if the requirements change.

## Installation troubleshooting

| Problem | What to check |
| --- | --- |
| `python3.12` or `py -3.12` is not found | Install Python 3.12, or use the corresponding 3.11 command. |
| pip rejects the Python version | Check `python --version` and recreate the environment with Python 3.11 or 3.12. |
| `No module named datawizard` | Activate `.venv` and run `python -m pip install -r requirements.txt` from the project root. |
| `requirements.txt` cannot be found | Change into the folder containing that file before installing. |
| No datasets are listed | Run `download`, check your working directory, and confirm `DATA_DIR` or `--data-dir`. |
| Dataset download fails | Check your Internet connection and access to the download host. |
| Missing API configuration | Set both `OPENAI_API_KEY` and `OPENAI_MODEL`; local commands remain usable. |
| Authentication or model-access error | Verify your API credentials and the selected model's availability. |
| `RateLimitError` | Check provider quota and rate limits before retrying. |

See the [validation record](docs/validation.md) for completed checks and the remaining live-provider validation.

## Documentation

- [Usage and configuration](docs/usage.md)
- [Architecture and implementation](docs/architecture.md)
- [Validation record](docs/validation.md)

The application runs as an installable Python package with a CLI and an optional Gradio browser interface.

## Dependency compatibility

The project uses LangChain 0.3 with `create_openai_tools_agent` and `AgentExecutor`. A migration to another major version requires adapting the agent module.
