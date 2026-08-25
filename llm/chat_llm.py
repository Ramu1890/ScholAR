import os
from openai import OpenAI


# ============================================================
# GROQ CONFIGURATION
# ============================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY environment variable is not set."
    )


client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)


# Working Groq model used by the project
DEFAULT_MODEL = "openai/gpt-oss-120b"


# ============================================================
# GENERAL CHAT INTERFACE
# ============================================================

def chat(messages, model=None, stop=None):
    """
    Main chat interface used by OpenResearcher.

    Older configuration files may still contain local model names
    such as qwen2.5:1.5b. Those names are ignored here because
    the project now uses the Groq API.
    """

    return chat_groq_api_stream(
        messages=messages,
        model=DEFAULT_MODEL,
        stop=stop,
    )


# ============================================================
# GROQ STREAMING
# ============================================================

def chat_groq_api_stream(
    messages,
    model=DEFAULT_MODEL,
    stop=None,
):
    """
    Stream a response from Groq using the OpenAI-compatible API.
    """

    # Prevent obsolete local Ollama model names from being sent
    # to Groq.
    if not model or model.startswith("qwen2.5:"):
        model = DEFAULT_MODEL

    print(
        "Groq model:",
        model,
        flush=True,
    )

    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        stop=stop,
        temperature=0.2,
    )

    for chunk in completion:

        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        if delta is None:
            continue

        content = delta.content

        if content is None:
            continue

        yield content


# ============================================================
# BACKWARD COMPATIBILITY
# ============================================================

def chat_openai_api_stream(
    messages,
    model=DEFAULT_MODEL,
    stop=None,
):
    """
    Backward-compatible wrapper.

    Some existing OpenResearcher tools still import
    chat_openai_api_stream. They are redirected to Groq so
    the existing tools do not need to be rewritten.
    """

    return chat_groq_api_stream(
        messages=messages,
        model=DEFAULT_MODEL,
        stop=stop,
    )