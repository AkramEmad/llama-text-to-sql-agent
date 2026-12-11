# Lab Work 8 Projects 14 & 15 User Guide

## Project Scope
- Project 14: Intelligent Data Query System using Llama for Text-to-SQL.
- Project 15: Autonomous AI Agent using Llama with multi-tool reasoning.
- Interface: Streamlit web app.

## Requirements
- Python 3.10+
- Ollama installed and running locally
- A local Llama model pulled in Ollama (example: `llama3.1`)

## Llama Requirement (Important for grading)
This project **uses a Llama-based model** for inference:
- The system runs **Llama (Llama 3.x)** locally using **Ollama** as the inference backend.
- This demonstrates using an **open Llama-family model** without relying on OpenAI APIs or API keys.

## Setup
1. Open terminal in project folder.
2. Create virtual environment:
   - `python3 -m venv .venv`
   - `source .venv/bin/activate`
3. Install dependencies:
   - `pip install -r requirements.txt`
4. Install Ollama and pull a model:
   - Install Ollama from `https://ollama.com`
   - Pull/run the model once: `ollama run llama3.1`

## Run
- Start Streamlit:
  - `streamlit run app.py`
- Open the shown local URL in browser.
- In the sidebar, confirm:
  - `Ollama Base URL` (default: `http://localhost:11434`)
  - `Ollama Model` (default: `llama3.1`)

## How to Use
### Project 14 Text-to-SQL
1. Go to `Project 14: Text-to-SQL` tab.
2. Enter a natural language database question.
3. Click `Generate and Execute SQL`.
4. Review generated SQL and returned table.

Ambiguity handling:
- If the model returns `needs_clarification=true`, the UI will show a **Clarification needed** section.
- Enter a short clarification and click **Generate SQL using clarification** to regenerate and execute a safer query.

Example prompts:
- `Show total quantity sold for each product`
- `List customers in Cairo with number of orders`
- `What is the average product price by category`

### Project 15 Autonomous Agent
1. Go to `Project 15: Autonomous Agent` tab.
2. Enter a multi-step task.
3. Click `Run Agent`.
4. Review structured response in session history.

Example prompts:
- `Read knowledge.txt and summarize the escalation policy`
- `Calculate monthly saving 135.5 multiplied by 12 and explain result`
- `Inspect schema and tell me which table stores product prices`

## Files
- `app.py`: Full implementation for both applications.
- `sample_business.db`: Auto-generated sample SQLite database.
- `knowledge.txt`: Auto-generated text file used by file reader tool.
- `requirements.txt`: Python dependencies.

## Notes
- SQL execution is restricted to `SELECT` queries.
- The app validates SQL before execution.
- File reader tool is restricted to project directory paths.
- Model output is parsed as strict JSON; the app sanitizes common LLM JSON formatting issues (e.g., raw newlines inside strings).
