"""AgriLM web UI: chat, voice transcription and plant disease diagnosis."""
import logging
import os
import subprocess
import tempfile
import threading
import uuid
from collections import OrderedDict

from flask import Flask, jsonify, request, send_from_directory

import config
import image_classifier
import llm
from preprocessor import preprocess
from rag import get_context

log = logging.getLogger("agrilm")
SYSTEM = config.load_system_prompt()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024


class SessionStore:
    """Conversation history kept on the server, so clients cannot rewrite the system prompt."""

    def __init__(self, max_sessions=500):
        self._data = OrderedDict()
        self._lock = threading.Lock()
        self.max_sessions = max_sessions

    def get(self, session_id):
        with self._lock:
            history = self._data.get(session_id, [])
            return list(history)

    def append(self, session_id, *messages):
        keep = config.MAX_HISTORY_TURNS * 2
        with self._lock:
            history = self._data.pop(session_id, [])
            history.extend(messages)
            self._data[session_id] = history[-keep:] if keep > 0 else []
            while len(self._data) > self.max_sessions:
                self._data.popitem(last=False)

    def clear(self, session_id):
        with self._lock:
            self._data.pop(session_id, None)


sessions = SessionStore()


def error(message, status):
    return jsonify({"error": message}), status


def session_id_from(value):
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError):
        return str(uuid.uuid4())


def enrich(question, context_query=None):
    context = get_context(context_query or question)
    return f"{context}\n\n{question}" if context else question


@app.get("/")
def index():
    return send_from_directory(config.BASE_DIR, "index.html")


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "classifier": image_classifier.is_available(),
        "whisper": os.path.exists(config.WHISPER_CLI) and os.path.exists(config.WHISPER_MODEL),
    })


@app.post("/ask")
def ask():
    body = request.get_json(silent=True) or {}
    question = preprocess(str(body.get("question", "")).strip())
    if not question:
        return error("Please type a question.", 400)
    sid = session_id_from(body.get("session_id"))
    history = sessions.get(sid)
    try:
        answer = llm.chat(llm.build_messages(SYSTEM, history, enrich(question)))
    except llm.LLMError as e:
        log.error("%s", e)
        return error("The AI model is not responding. Make sure llama-server is running.", 503)
    # Store the plain question, not the retrieved reference text, to save context space.
    sessions.append(sid, {"role": "user", "content": question}, {"role": "assistant", "content": answer})
    return jsonify({"answer": answer, "session_id": sid})


@app.post("/reset")
def reset():
    body = request.get_json(silent=True) or {}
    sessions.clear(session_id_from(body.get("session_id")))
    return jsonify({"ok": True})


@app.post("/transcribe")
def transcribe():
    audio = request.files.get("audio")
    if audio is None:
        return error("No audio received.", 400)
    if not (os.path.exists(config.WHISPER_CLI) and os.path.exists(config.WHISPER_MODEL)):
        return error("Voice input is not set up on this server (whisper.cpp not found).", 503)

    with tempfile.TemporaryDirectory(prefix="agrilm-") as tmp:
        src, wav = os.path.join(tmp, "input.webm"), os.path.join(tmp, "input.wav")
        audio.save(src)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ar", "16000", "-ac", "1", wav],
                capture_output=True, timeout=30, check=True,
            )
            result = subprocess.run(
                [config.WHISPER_CLI, "-m", config.WHISPER_MODEL, "-f", wav,
                 "--no-timestamps", "-t", config.WHISPER_THREADS, "-l", "auto"],
                capture_output=True, text=True, timeout=60, check=True,
            )
        except FileNotFoundError:
            return error("ffmpeg is not installed on this server.", 503)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            log.error("Transcription failed: %s", e)
            return error("Could not transcribe the audio. Try again or type your question.", 500)

    text = " ".join(result.stdout.replace("[BLANK_AUDIO]", "").split())
    if not text:
        return error("No speech detected. Please speak closer to the microphone.", 422)
    return jsonify({"text": text})


@app.post("/classify")
def classify():
    image = request.files.get("image")
    if image is None:
        return error("No image received.", 400)
    try:
        label, confidence = image_classifier.classify_image(image.stream)
    except image_classifier.ClassifierUnavailable as e:
        log.error("%s", e)
        return error("Disease detection is not set up on this server (model files missing).", 503)
    except ValueError as e:
        return error(str(e), 400)

    name = image_classifier.pretty_label(label)
    diagnosis = f"Plant disease identified by image model: {name} (confidence: {confidence:.0%})"
    if confidence < 0.6:
        diagnosis += ". Confidence is low, so tell the farmer this is uncertain and how to confirm it."
    question = preprocess(request.form.get("question", "").strip())
    prompt = f"{diagnosis}\n\nFarmer asks: {question}" if question else \
        f"{diagnosis}\nPlease advise the farmer on treatment and prevention."

    sid = session_id_from(request.form.get("session_id"))
    history = sessions.get(sid)
    try:
        answer = llm.chat(llm.build_messages(SYSTEM, history, enrich(prompt, context_query=label)))
    except llm.LLMError as e:
        log.error("%s", e)
        return error("The AI model is not responding. Make sure llama-server is running.", 503)
    sessions.append(sid, {"role": "user", "content": prompt}, {"role": "assistant", "content": answer})
    return jsonify({"diagnosis": name, "confidence": f"{confidence:.0%}", "answer": answer, "session_id": sid})


@app.errorhandler(413)
def too_large(_):
    return error(f"File too large (limit {config.MAX_UPLOAD_MB} MB).", 413)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not image_classifier.is_available():
        log.warning("Classifier model not found in %s: image diagnosis disabled.", config.MODEL_DIR)
    print(f"AgriLM Web UI running at http://{config.HOST}:{config.PORT}")
    print(f"Expecting llama-server at {config.LLM_URL}")
    app.run(host=config.HOST, port=config.PORT, threaded=True)
