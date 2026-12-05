import os
from dotenv import load_dotenv

load_dotenv()

def get_llm(temperature: float = 0.0, max_output_tokens: int = 1024):
    provider = os.getenv("LLM_PROVIDER", "gemini")
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            max_retries=2,
        )
    # keep your old local setup as the other option
    from langchain_ollama import ChatOllama
    return ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"), temperature=temperature)
def text_of(message) -> str:
    """Return plain text from a chat model reply (string or list of content blocks)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
        return "".join(parts)
    return str(content)
