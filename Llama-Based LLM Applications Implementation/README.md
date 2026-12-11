# Lab Work 8 – Projects 14 & 15 (Llama-Based LLM Applications)

This repository contains two Streamlit applications implemented in one file (`app.py`):

- **Project 14: Intelligent Data Query System (Text-to-SQL)**  
  Natural language → Llama-based SQL generation → SQL validation → SQLite execution → structured table output.

- **Project 15: Autonomous AI Agent System**  
  A LangChain agent powered by a Llama model that performs multi-step reasoning and uses tools (calculator, file reader, schema lookup, SQL execution, CSV profiling).

## Llama Model Requirement (Grading Note)
The system uses a **local Llama-family model** via **Ollama** (example: `llama3.1`).  
This demonstrates using an open Llama model **without any API key**.

## Quick Start
1. Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set your Groq API key:

```bash
ollama run llama3.1
```

4. Run the app:

```bash
streamlit run app.py
```

## Files
- `app.py`: Full implementation for both projects.
- `sample_business.db`: SQLite sample database.
- `knowledge.txt`: Sample text file used by the agent file reader tool.
- `requirements.txt`: Python dependencies.
- `USER_GUIDE.md`: Detailed usage guide (recommended for submission).

