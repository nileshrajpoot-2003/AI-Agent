import os
import re
import time
import base64
import gradio as gr
import requests
import pandas as pd
from pypdf import PdfReader
from ddgs import DDGS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

# --- Constants ---
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
HF_USERNAME = os.environ.get("HF_USERNAME", "nilesh-2003")
AGENT_CODE_URL = os.environ.get(
    "AGENT_CODE_URL",
    f"https://huggingface.co/spaces/{HF_USERNAME}/Final_Assignment_Template/tree/main",
)
SPACE_ID = os.environ.get("SPACE_ID", "")

HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "HFAgentsCourseBot/1.0"})


def _parse_filename(content_disposition: str, fallback: str) -> str:
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', content_disposition or "")
    if match:
        return os.path.basename(match.group(1).strip())
    return fallback


# --- Crash-Proof Tools for the Agent ---
@tool
def web_search(query: str) -> str:
    """Searches the web using DuckDuckGo and returns top text snippets safely."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No search results found."
        formatted = [
            f"Title: {r.get('title')}\nSnippet: {r.get('body')}\nURL: {r.get('href')}"
            for r in results
        ]
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Web search temporarily unavailable ({e}). Try using wikipedia_search or answering directly."


@tool
def wikipedia_search(query: str) -> str:
    """Searches English Wikipedia and returns the top matching page summary and content."""
    try:
        search_url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": 3,
        }
        resp = HTTP.get(search_url, params=params, timeout=10).json()
        hits = resp.get("query", {}).get("search", [])
        if not hits:
            return "No Wikipedia articles found."

        output = []
        for hit in hits[:2]:
            title = hit["title"]
            page_params = {
                "action": "query",
                "prop": "extracts",
                "explaintext": True,
                "titles": title,
                "format": "json",
            }
            page_resp = HTTP.get(search_url, params=page_params, timeout=10).json()
            pages = page_resp.get("query", {}).get("pages", {})
            for page_data in pages.values():
                extract = (page_data.get("extract") or "")[:4000]
                output.append(f"=== {title} ===\n{extract}")
        return "\n\n".join(output)
    except Exception as e:
        return f"Wikipedia search error: {e}"


@tool
def fetch_task_file(task_id: str) -> str:
    """Downloads and reads attached file content (CSV, Excel, PDF, Python, or text) for a given task_id."""
    url = f"{DEFAULT_API_URL}/files/{task_id}"
    try:
        resp = HTTP.get(url, timeout=20)
        if resp.status_code != 200:
            return f"No attached file found for task_id {task_id} (status {resp.status_code})."

        filename = _parse_filename(resp.headers.get("content-disposition", ""), f"{task_id}.bin")
        os.makedirs("downloaded_files", exist_ok=True)
        filepath = os.path.join("downloaded_files", filename)

        with open(filepath, "wb") as f:
            f.write(resp.content)

        ext = os.path.splitext(filename)[1].lower()
        if ext in [".xlsx", ".xls"]:
            df = pd.read_excel(filepath)
            return f"Excel file '{filename}' content:\n{df.to_string()}"
        if ext == ".csv":
            df = pd.read_csv(filepath)
            return f"CSV file '{filename}' content:\n{df.to_string()}"
        if ext == ".pdf":
            reader = PdfReader(filepath)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            return f"PDF file '{filename}' content:\n{text[:8000]}"
        if ext in [".png", ".jpg", ".jpeg", ".webp", ".mp3", ".wav"]:
            return f"Media file '{filename}' downloaded at '{filepath}'. It has been attached directly to your prompt if supported."
        return f"File '{filename}' content:\n{resp.text[:8000]}"
    except Exception as e:
        return f"Error reading file for task {task_id}: {e}"


def get_media_attachment(task_id: str):
    """Checks if the task has an image or audio file and returns a multimodal content block for Gemini."""
    url = f"{DEFAULT_API_URL}/files/{task_id}"
    try:
        resp = HTTP.get(url, timeout=15)
        if resp.status_code != 200:
            return None
        filename = _parse_filename(resp.headers.get("content-disposition", ""), "").lower()
        b64_data = base64.b64encode(resp.content).decode("utf-8")

        if filename.endswith(".png"):
            return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_data}"}}
        if filename.endswith((".jpg", ".jpeg")):
            return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_data}"}}
        if filename.endswith(".webp"):
            return {"type": "image_url", "image_url": {"url": f"data:image/webp;base64,{b64_data}"}}
        if filename.endswith(".mp3"):
            return {"type": "media", "mime_type": "audio/mp3", "data": b64_data}
        if filename.endswith(".wav"):
            return {"type": "media", "mime_type": "audio/wav", "data": b64_data}
    except Exception:
        pass
    return None


# --- Basic Agent Definition ---
class BasicAgent:
    def __init__(self):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set!")

        model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0,
            google_api_key=api_key,
        )
        tools = [web_search, wikipedia_search, fetch_task_file]
        system_prompt = (
            "You are a precise AI assistant solving benchmark evaluation questions. "
            "If a question mentions an attached spreadsheet, Python file, CSV, or PDF, call `fetch_task_file` using the provided `task_id`. "
            "Use `wikipedia_search` or `web_search` to verify facts, dates, or historical details. "
            "CRITICAL OUTPUT RULE: Your final response is graded by exact string match. "
            "Respond with ONLY the exact final answer—no 'FINAL ANSWER:', no explanations, no full sentences, and no trailing punctuation."
        )
        self.agent = create_react_agent(llm, tools, prompt=system_prompt)
        print(f"BasicAgent initialized with {model_name} + Multimodal & Crash-Proof Tools.")

    def __call__(self, question: str, task_id: str = "") -> str:
        print(f"Agent received question (first 50 chars): {question[:50]}...")
        text_prompt = f"Task ID: {task_id}\nQuestion: {question}" if task_id else question

        content_blocks = [{"type": "text", "text": text_prompt}]
        if task_id:
            media_block = get_media_attachment(task_id)
            if media_block:
                print(f"Attached multimodal file for task {task_id}")
                content_blocks.append(media_block)

        result = self.agent.invoke({"messages": [HumanMessage(content=content_blocks)]})
        raw_content = result["messages"][-1].content

        if isinstance(raw_content, list):
            answer = "".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in raw_content
            ).strip()
        else:
            answer = str(raw_content).strip()

        print(f"Agent returning answer: {answer}")
        return answer


def run_and_submit_all(profile: gr.OAuthProfile | None = None):
    """Fetches all Unit 4 questions, runs BasicAgent, and submits answers to the scoring API."""
    if profile is not None:
        username = profile.username
    else:
        username = HF_USERNAME

    username = (username or "").strip()
    if not username:
        return "Please log in to Hugging Face or set HF_USERNAME before submitting.", None

    agent_code = AGENT_CODE_URL
    print(f"Running evaluation for user: {username}")

    questions_url = f"{DEFAULT_API_URL}/questions"
    submit_url = f"{DEFAULT_API_URL}/submit"

    try:
        agent = BasicAgent()
    except Exception as e:
        return f"Error initializing agent: {e}", None

    try:
        response = HTTP.get(questions_url, timeout=20)
        response.raise_for_status()
        questions_data = response.json()
        print(f"Fetched {len(questions_data)} questions.")
    except Exception as e:
        return f"Error fetching questions: {e}", None

    results_log = []
    answers_payload = []

    for idx, item in enumerate(questions_data, start=1):
        task_id = item.get("task_id")
        question_text = item.get("question")
        if not task_id or question_text is None:
            continue

        print(f"\n--- Question {idx}/{len(questions_data)} ({task_id}) ---")
        try:
            submitted_answer = agent(question_text, task_id=task_id)
            answers_payload.append({"task_id": task_id, "submitted_answer": submitted_answer})
            results_log.append(
                {
                    "Task ID": task_id,
                    "Question": question_text,
                    "Submitted Answer": submitted_answer,
                }
            )
        except Exception as e:
            err_msg = f"AGENT ERROR: {e}"
            print(f"Error running agent on task {task_id}: {e}")
            answers_payload.append({"task_id": task_id, "submitted_answer": err_msg})
            results_log.append(
                {
                    "Task ID": task_id,
                    "Question": question_text,
                    "Submitted Answer": err_msg,
                }
            )

        # Pause to respect Gemini free-tier RPM limits
        time.sleep(4)

    results_df = pd.DataFrame(results_log)
    if not answers_payload:
        return "Agent did not produce any answers to submit.", results_df

    submission_data = {
        "username": username,
        "agent_code": agent_code,
        "answers": answers_payload,
    }

    try:
        response = HTTP.post(submit_url, json=submission_data, timeout=90)
        response.raise_for_status()
        result_data = response.json()

        score = result_data.get("score", "N/A")
        correct = result_data.get("correct_count", "N/A")
        total = result_data.get("total_attempted", len(answers_payload))
        status_msg = result_data.get("message", "")

        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username', username)}\n"
            f"Score: {score} ({correct}/{total} correct)\n"
            f"Message: {status_msg}"
        )
        return final_status, results_df
    except requests.HTTPError as e:
        body = e.response.text if e.response is not None else ""
        return f"Submission HTTP error: {e}\nResponse: {body}", results_df
    except Exception as e:
        return f"Error submitting answers: {e}", results_df


# --- Gradio Interface ---
with gr.Blocks(title="Agents Course Unit 4 Final Assignment") as demo:
    gr.Markdown("# Agents Course - Unit 4 Final Assignment Evaluation")
    gr.Markdown(
        "Log in with Hugging Face (or run with `HF_USERNAME` set locally) to evaluate "
        "`BasicAgent` on the Unit 4 benchmark and submit results."
    )

    with gr.Row():
        gr.LoginButton()
        run_btn = gr.Button("Run Evaluation & Submit All", variant="primary")

    status_output = gr.Textbox(label="Submission Status", lines=6)
    results_table = gr.Dataframe(
        headers=["Task ID", "Question", "Submitted Answer"],
        wrap=True,
    )

    run_btn.click(
        fn=run_and_submit_all,
        outputs=[status_output, results_table],
    )

if __name__ == "__main__":
    print("\n" + "-" * 40 + " App Starting " + "-" * 40)
    if SPACE_ID:
        print(f"--> Running on Hugging Face Space: {SPACE_ID}")
    else:
        print("--> Running locally. Set GEMINI_API_KEY and HF_USERNAME before running.")
    print(f"--> Agent code URL: {AGENT_CODE_URL}")
    demo.launch(debug=False, share=False)