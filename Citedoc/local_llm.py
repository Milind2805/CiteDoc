# local_llm.py
# Offline mode: answer with a model running on this computer (Ollama) instead of Gemini.
# Turned on for the whole program with RAG_OFFLINE=1, so a document can never be sent to
# Gemini halfway through a session.
#
#   python local_llm.py          # check that Ollama is running and the model is installed
import base64
import json
import os
import re
import urllib.error
import urllib.request
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()

OFFLINE = os.environ.get("RAG_OFFLINE", "0").strip().lower() in ("1", "true", "yes", "on")
LOCAL_MODEL = os.environ.get("RAG_LOCAL_MODEL", "qwen3.5:4b")     # reads text and images
URL = os.environ.get("RAG_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
TIMEOUT = int(os.environ.get("RAG_LOCAL_TIMEOUT", "1800"))        # seconds; a CPU can be slow
MAX_REPLY = 2500                                                  # tokens; stops endless loops
NAME = LOCAL_MODEL if OFFLINE else "Gemini"                       # shown in messages

# no proxies: a request to this computer must not pass through another one
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LocalModelError(RuntimeError):
    pass


def check_private(model):
    """Refuse settings that would send documents to another computer."""
    if urlparse(URL).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise LocalModelError(f"offline mode only talks to this computer, but RAG_OLLAMA_URL is {URL}")
    if model.lower().endswith("cloud"):
        raise LocalModelError(f"{model} runs on Ollama's servers, not on this computer")


def request(path, body=None, timeout=TIMEOUT):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    try:
        with _opener.open(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")
        try:
            msg = json.loads(msg)["error"]
        except (ValueError, KeyError, TypeError):
            pass
        raise LocalModelError(f"Ollama error {e.code}: {str(msg)[:200]}") from None
    except TimeoutError:
        raise LocalModelError(f"{LOCAL_MODEL} took longer than {timeout} s") from None
    except OSError:
        raise LocalModelError("Ollama is not running. Open the Ollama app (or run: ollama serve) "
                              "and try again.") from None


def check(model=None):
    """Raise LocalModelError, saying what to do, unless the model is ready on this computer."""
    model = model or LOCAL_MODEL
    check_private(model)
    installed = {m["name"]: m for m in request("/api/tags", timeout=10).get("models", [])}
    found = installed.get(model) or installed.get(model + ":latest")
    if not found:
        raise LocalModelError(f"{model} is not installed. Run: ollama pull {model}")
    if found.get("remote_host") or found.get("remote_model"):
        raise LocalModelError(f"{model} runs on Ollama's servers, not on this computer")


def context_size(prompt, image=None):
    """Tokens to reserve. Ollama silently drops the start of a prompt that does not fit."""
    ascii_chars = sum(c.isascii() for c in prompt)
    need = ascii_chars / 3 + (len(prompt) - ascii_chars) * 1.5 + MAX_REPLY
    size = 16384 if image else 8192    # few different sizes: changing it reloads the model
    while size < need and size < 32768:
        size *= 2
    return size


def generate(prompt, as_json=False, image=None, model=None):
    """One reply from the local model. image: optional JPEG bytes."""
    model = model or LOCAL_MODEL
    check_private(model)
    message = {"role": "user", "content": prompt}
    if image:
        message["images"] = [base64.b64encode(image).decode()]
    body = {"model": model, "messages": [message], "stream": False, "think": False,
            "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": context_size(prompt, image), "num_predict": MAX_REPLY}}
    if as_json:
        body["format"] = "json"
    reply = request("/api/chat", body)
    text = reply.get("message", {}).get("content") or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not text:
        raise LocalModelError(f"empty reply from {model}")
    if as_json:                        # some models wrap the JSON in a code fence
        text = text[text.find("{"):text.rfind("}") + 1] or text
    elif reply.get("done_reason") == "length":
        text += "\n\n[The model's reply was cut off here.]"
    return text


if __name__ == "__main__":
    try:
        check()
        print(f"{LOCAL_MODEL} is ready.")
    except LocalModelError as e:
        print(e)
        raise SystemExit(1)
