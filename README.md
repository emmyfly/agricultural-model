# AgriLM: Nigerian Agricultural Advisor

AgriLM is an offline farming assistant for Nigerian farmers. It answers questions about crops, soil, fertilizer, pests, irrigation, storage, livestock and markets using a small local language model and a Nigerian knowledge base. It also accepts voice questions and diagnoses plant diseases from leaf photos.

Everything runs on an ordinary CPU laptop. No internet connection is needed once the models are downloaded.

## Features

- **Chat advisor**: a local LLM (Qwen2.5 1.5B/3B through llama.cpp) answers using reference text retrieved from `knowledge/`.
- **Nigerian language handling**: Pidgin phrases are normalised and local crop names (ugu, egusi, agbado, rogo, shinkafa, ata rodo...) are annotated with their English names. The model answers in the farmer's language.
- **Voice input**: speech is transcribed locally with whisper.cpp.
- **Plant disease diagnosis**: an ONNX image classifier trained on PlantVillage identifies the disease, then the advisor gives treatment and prevention steps.

## How it works

```
question ──► preprocessor (Pidgin + local names) ──► BM25 search over knowledge/ ──┐
                                                                                  ├──► llama-server ──► answer
leaf photo ──► ONNX classifier ──► disease label ──► BM25 search ────────────────┘
voice ──► ffmpeg ──► whisper.cpp ──► text ──► (as a question)
```

Conversation history is kept on the server (last `AGRILM_MAX_HISTORY_TURNS` exchanges per session) so it always fits the model's context.

## Project structure

```
web_app.py           Flask web server: /ask, /transcribe, /classify, /reset, /health
index.html           Browser UI
agrilm.py            Terminal chat
config.py            All settings (overridable with environment variables)
llm.py               Client for the llama-server chat API
rag.py               BM25 retrieval over knowledge/
preprocessor.py      Pidgin and local crop name normalisation
image_classifier.py  ONNX plant disease classifier
benchmark.py         Speed and answer-quality benchmark for the served model
notebooks/           Training notebook for the plant disease classifier
system_prompt.txt    Advisor instructions
knowledge/           Knowledge base (plain text, blank line between sections)
tests/               pytest suite (no models needed)
start.sh             Starts llama-server
```

## Setup

Requires Python 3.10+, and `ffmpeg` for voice input.

```bash
git clone https://github.com/emmyfly/agricultural-model.git
cd agricultural-model
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 1. Language model

Build [llama.cpp](https://github.com/ggml-org/llama.cpp) and download a GGUF model, e.g. `qwen2.5-1.5b-instruct-q4_k_m.gguf` from Hugging Face. Then:

```bash
LLAMA_SERVER=~/llama.cpp/build/bin/llama-server \
LLM_MODEL=~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
./start.sh
```

### 2. Plant disease model (optional)

Put `plant_disease_model.onnx` and `plant_disease_classes.json` (a JSON list of class names in output order) in `models/`. Without them the app still runs; image diagnosis is disabled.

To train these files yourself, open [`notebooks/train_plant_disease_classifier.ipynb`](notebooks/train_plant_disease_classifier.ipynb) in Google Colab with a T4 GPU and run all cells (about 30-40 minutes). It downloads PlantVillage, fine-tunes MobileNetV2, reports accuracy on a held-out test set, and exports the two files plus `metrics.json`.

### 3. Voice input (optional)

Build [whisper.cpp](https://github.com/ggml-org/whisper.cpp) and download `ggml-base.bin` (multilingual). Point AgriLM at it with `AGRILM_WHISPER_CLI` and `AGRILM_WHISPER_MODEL`.

### 4. Run

```bash
python web_app.py        # web UI at http://127.0.0.1:5001
python agrilm.py         # or the terminal version
```

Check what is available at `http://127.0.0.1:5001/health`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `AGRILM_LLM_URL` | `http://localhost:8080/v1/chat/completions` | llama-server endpoint |
| `AGRILM_MAX_TOKENS` | `400` | Maximum answer length |
| `AGRILM_TEMPERATURE` | `0.4` | Sampling temperature |
| `AGRILM_MAX_HISTORY_TURNS` | `4` | Past exchanges kept per conversation |
| `AGRILM_MODEL_DIR` | `./models` | Classifier model folder |
| `AGRILM_WHISPER_CLI` | `~/whisper.cpp/build/bin/whisper-cli` | whisper.cpp binary |
| `AGRILM_WHISPER_MODEL` | `~/whisper.cpp/models/ggml-base.bin` | whisper model |
| `AGRILM_HOST` / `AGRILM_PORT` | `127.0.0.1` / `5001` | Web server address. Use `0.0.0.0` to allow phones on the same Wi-Fi |
| `AGRILM_MAX_UPLOAD_MB` | `10` | Upload size limit |

## Tests and benchmark

```bash
pip install -r requirements-dev.txt
python -m pytest
python benchmark.py --label "Qwen2.5-1.5B Q4_K_M" --rag --out results.json
```

## Extending the knowledge base

Add a `.txt` file to `knowledge/`. Separate topics with a blank line and start each with a clear heading (e.g. `COWPEA APHIDS: ...`), since headings carry most of the search weight. Restart the app to reload.

## Limitations

- Market prices in `knowledge/market_prices.txt` are estimates and go out of date quickly.
- The classifier is trained on PlantVillage lab photos; accuracy on real field photos is lower. Low-confidence results are flagged to the farmer.
- Small models can still make mistakes. Advice on chemicals and dosages should be confirmed with an extension officer (ADP) before use.
- The built-in Flask server is meant for a single machine or small local network, not public internet hosting.
