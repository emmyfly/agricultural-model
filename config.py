"""Central configuration. Every setting can be overridden with an environment variable."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _path(name, default):
    return os.path.expanduser(os.environ.get(name, default))


LLM_URL = os.environ.get("AGRILM_LLM_URL", "http://localhost:8080/v1/chat/completions")
LLM_TIMEOUT = float(os.environ.get("AGRILM_LLM_TIMEOUT", "120"))
MAX_TOKENS = int(os.environ.get("AGRILM_MAX_TOKENS", "400"))
TEMPERATURE = float(os.environ.get("AGRILM_TEMPERATURE", "0.4"))
# Number of previous user/assistant exchanges kept in the prompt (fits a 2048-4096 token context).
MAX_HISTORY_TURNS = int(os.environ.get("AGRILM_MAX_HISTORY_TURNS", "4"))

WHISPER_CLI = _path("AGRILM_WHISPER_CLI", "~/whisper.cpp/build/bin/whisper-cli")
WHISPER_MODEL = _path("AGRILM_WHISPER_MODEL", "~/whisper.cpp/models/ggml-base.bin")
WHISPER_THREADS = os.environ.get("AGRILM_WHISPER_THREADS", "4")

MODEL_DIR = _path("AGRILM_MODEL_DIR", os.path.join(BASE_DIR, "models"))
KNOWLEDGE_DIR = _path("AGRILM_KNOWLEDGE_DIR", os.path.join(BASE_DIR, "knowledge"))
SYSTEM_PROMPT_PATH = os.path.join(BASE_DIR, "system_prompt.txt")

# Bind to localhost by default; set AGRILM_HOST=0.0.0.0 to expose on the LAN deliberately.
HOST = os.environ.get("AGRILM_HOST", "127.0.0.1")
PORT = int(os.environ.get("AGRILM_PORT", "5001"))
MAX_UPLOAD_MB = int(os.environ.get("AGRILM_MAX_UPLOAD_MB", "10"))


def load_system_prompt():
    with open(SYSTEM_PROMPT_PATH, encoding="utf-8") as f:
        return f.read().strip()
