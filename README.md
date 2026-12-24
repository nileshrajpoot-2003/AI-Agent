---
title: GAIA Benchmark AI Agent
emoji: 🕵🏻‍♂️
colorFrom: indigo
colorTo: indigo
sdk: gradio
sdk_version: 5.25.2
app_file: app.py
pinned: false
hf_oauth: true
hf_oauth_expiration_minutes: 480
---

# 🕵️ GAIA Benchmark AI Agent

A tool-using AI agent that reasons, searches, reads files and even "sees" images
and "hears" audio to answer hard, multi-step questions from the **GAIA benchmark**.
Built as the final project of the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course).

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-ReAct%20agent-1C3C3C)
![Gemini](https://img.shields.io/badge/Gemini-multimodal-4285F4?logo=google&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)

## ✨ What it can do

| Capability | How |
| --- | --- |
| 🔎 **Search the live web** | DuckDuckGo tool returning titles, snippets and URLs |
| 📚 **Verify facts** | Wikipedia tool that reads the top matching articles |
| 📎 **Read attached files** | CSV, Excel, PDF, Python and text files per task |
| 🖼️ **Understand media** | Images (PNG/JPG/WebP) and audio (MP3/WAV) sent straight to Gemini |
| 🎯 **Exact-match answers** | Prompt forces a bare final answer, as the grader requires |
| 🛡️ **Never crashes mid-run** | Every tool catches errors and returns a readable message |

## 🏆 Results

| Benchmark | Score | Date |
| --- | --- | --- |
| Hugging Face Agents Course, final challenge (GAIA subset) | **35%** | 24 Dec 2026 |

The course certificate requires 30% or higher. The score is recorded in the public
[`agents-course/unit4-students-scores`](https://huggingface.co/datasets/agents-course/unit4-students-scores)
dataset under the username `nilesh-2003`.

## 🧠 How it works

```mermaid
flowchart LR
    Q[GAIA question + task_id] --> A[LangGraph ReAct agent<br/>Gemini]
    A -->|needs facts| W[web_search]
    A -->|needs background| K[wikipedia_search]
    A -->|has attachment| F[fetch_task_file]
    M[Image / audio attachment] --> A
    W --> A
    K --> A
    F --> A
    A --> R[Exact final answer]
    R --> S[Scoring API]
```

The agent is built with LangGraph's `create_react_agent`. It thinks, picks a tool,
reads the result and repeats until it can give one short answer. Images and audio
are attached directly to the prompt, so the model works on them natively.

## 🚀 Run it locally

```bash
git clone https://github.com/nileshrajpoot-2003/AI-Agent.git
cd AI-Agent
pip install -r requirements.txt

cp .env.example .env        # then add your GEMINI_API_KEY
export GEMINI_API_KEY=your_key   # Windows PowerShell: $env:GEMINI_API_KEY="your_key"
python app.py
```

Open the Gradio link, sign in with Hugging Face (or set `HF_USERNAME`), and click
**Run Evaluation & Submit All**.

### Configuration

| Variable | Required | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | ✅ | Google AI Studio key for the model |
| `GEMINI_MODEL` | optional | Override the default Gemini model |
| `HF_USERNAME` | optional | Used for submission when not logged in |

On a Hugging Face Space, add `GEMINI_API_KEY` under **Settings → Secrets**.

## 🗂️ Project structure

```
AI-Agent/
├── app.py            # agent, tools and Gradio app
├── requirements.txt  # dependencies
├── .env.example      # environment variable template
└── README.md
```

## ⚠️ Notes

- A 4-second pause between questions respects Gemini free-tier rate limits.
- Web search depends on DuckDuckGo, so it can occasionally return nothing. The
  agent then falls back to Wikipedia or answers directly.
- The final challenge requires **30% or higher** on the GAIA subset for the
  course certificate.

## 🛠️ Built with

Python · LangGraph · LangChain · Google Gemini · Gradio · Pandas · PyPDF · DuckDuckGo Search

## 👤 Author

**Nilesh Singh Rajpoot** · [GitHub](https://github.com/nileshrajpoot-2003)
