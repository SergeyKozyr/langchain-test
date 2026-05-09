# langchain-test

Small async LangChain/LangGraph project for classifying job or service descriptions with a local Ollama chat model.

The app reads a job description from stdin, runs it through a LangGraph workflow, and returns:

- work type: `project` or `permanent`
- category: one of the configured categories
- search type: `looking_for_work` or `looking_for_performer`
- confidence scores for each classification

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for dependency management
- Ollama running locally
- An Ollama model that supports structured output, default: `qwen2.5:latest`

## Setup

Install dependencies:

```bash
uv sync
```

Pull the default model:

```bash
ollama pull qwen2.5
```

Start Ollama if it is not already running:

```bash
ollama serve
```

## Usage

Run the CLI:

```bash
uv run python -m src.main
```

Enter a job or service description when prompted:

```text
Job description: Looking for a UX/UI designer to redesign a mobile banking app.
```

Example result shape:

```text
job_type='project' category='ux/ui-designer' search_type='looking_for_performer' confidence_scores={'job_type_confidence': 0.9, 'category_confidence': 0.95, 'search_type_confidence': 0.9}
```

## Configuration

Settings are defined in `src/config.py` and can be overridden with environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_NAME` | `qwen2.5:latest` | Ollama model name passed to `ChatOllama`. |
| `MODEL_URL` | `http://localhost:11434/api` | Configured model API URL. |
| `HTTP_TIMEOUT` | `15` | Configured timeout value. Currently defined but not used by the agent. |

Example:

```bash
MODEL_NAME=llama3.1:latest uv run python -m src.main
```

## Current Categories

The CLI currently classifies descriptions into these hardcoded categories:

- `web-developer`
- `ux/ui-designer`
- `3d-artist`
- `project-manager`

Edit the `categories` list in `src/main.py` to change them.

## Project Structure

```text
src/
  agent.py      LangGraph workflow and classification logic
  config.py     Pydantic settings
  enums.py      Search and job type enums
  main.py       CLI entry point
  schemas.py    TypedDict and Pydantic result schemas
```

## Notes

- The workflow runs four sequential nodes: job type classification, category classification, search type classification, and confidence calculation.
- If the model returns a category outside the configured list, the agent tries a simple closest-category fallback and otherwise returns the first configured category.
