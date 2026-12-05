import os
import threading
import time

import streamlit as st
from langgraph.errors import GraphRecursionError
import requests

try:
    API_URL = os.environ.get("API_URL") or st.secrets.get("API_URL")
except Exception:
    API_URL = os.environ.get("API_URL")

st.set_page_config(page_title="Research Paper Agent", page_icon="📄")

# On Streamlit Cloud the keys come from Secrets; locally, llm.py reads .env.
try:
    for _k in ("GEMINI_API_KEY", "GEMINI_MODEL", "LLM_PROVIDER"):
        if _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

SESSION_LIMIT = 8   # questions per browser session
DAILY_CAP = 60      # questions per day for the whole app; tune after counting LLM calls


@st.cache_resource(show_spinner="Loading the pipeline (the first load is slow)...")
def load_pipeline():
    import graph
    import tools

    return graph, tools


@st.cache_resource
def shared():
    return {"lock": threading.Lock(), "day": None, "count": 0}


def daily_used() -> int:
    s = shared()
    today = time.strftime("%Y-%m-%d", time.gmtime())
    if s["day"] != today:
        s["day"], s["count"] = today, 0
    return s["count"]


graph, tools = load_pipeline()


def unique_sources(sources):
    seen, out = set(), []
    for s in sources:
        key = (s.get("source"), s.get("page"), s.get("heading"))
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            page = f"p.{s['page']}" if s.get("page") is not None else ""
            st.markdown(f"- **{s.get('source')}** {page} - {s.get('heading') or ''}")


def run_question(q: str):
    s = shared()
    with s["lock"]:
        daily_used()
        s["count"] += 1
        if API_URL:
            try:
                r = requests.post(f"{API_URL}/ask", json={"question": q}, timeout=300)
            except requests.RequestException:
                return "Cannot reach the API server. Is api.py running?", [], ""
            if r.status_code != 200:
                detail = r.json().get("detail", "") if r.headers.get("content-type", "").startswith("application/json") else ""
                if "429" in detail or "RESOURCE_EXHAUSTED" in detail or "quota" in detail.lower():
                    return "The free model quota is used up for now. Please try again later.", [], ""
                return f"The API returned an error ({r.status_code}). {detail[:200]}", [], ""
            data = r.json()
            sources = unique_sources(data.get("sources", []))
            return data.get("answer") or "No answer was produced.", sources, f"route: {data.get('route')} | {data.get('seconds')}s"
        t = time.time()
        try:
            state = graph.ask(q)
        except GraphRecursionError:
            return "The agent hit its step limit without finishing. Try rephrasing.", [], ""
        except Exception as e:
            text = str(e)
            if "429" in text or "RESOURCE_EXHAUSTED" in text or "quota" in text.lower():
                return "The free model quota is used up for now. Please try again later.", [], ""
            return f"Something went wrong ({type(e).__name__}). Please try again.", [], ""
    answer = state.get("answer", "") or "No answer was produced."
    return answer, unique_sources(state.get("sources", [])), f"route: {state.get('route')} | {round(time.time() - t, 1)}s"


# ---------- UI ----------
st.title("📄 Research Paper Agent")
st.caption(
    "Ask questions about the indexed paper. Answers cite page and section. "
    "Demo on a free-tier model: questions are sent to Google's Gemini API, and usage is limited."
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "asked" not in st.session_state:
    st.session_state.asked = 0

with st.sidebar:
    st.header("About")
    try:
        names = requests.get(f"{API_URL}/health", timeout=5).json().get("papers", []) if API_URL else graph.list_sources()
        st.write("Papers loaded: " + ", ".join(map(str, names)))
    except Exception:
        pass
    except Exception:
        pass
    st.write(f"Questions left this session: {max(0, SESSION_LIMIT - st.session_state.asked)}")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources", []))
            if m.get("meta"):
                st.caption(m["meta"])

question = st.chat_input("Ask about the paper", max_chars=1000)
if question:
    q = question.strip()
    if len(q) < 3:
        st.warning("Please type a longer question.")
    elif st.session_state.asked >= SESSION_LIMIT:
        st.info("You've reached the question limit for this demo session.")
    elif daily_used() >= DAILY_CAP:
        st.info("The demo's daily quota is used up. Please try again tomorrow.")
    else:
        st.session_state.asked += 1
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources, meta = run_question(q)
            st.markdown(answer)
            show_sources(sources)
            if meta:
                st.caption(meta)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources, "meta": meta}
        )

@st.cache_resource(show_spinner="Loading the pipeline...")
def load_pipeline():
    if API_URL:                      # UI only; the heavy work happens in the API process
        return None, None
    import graph
    import tools
    tools._get_reranker()
    return graph, tools

graph, tools = load_pipeline()