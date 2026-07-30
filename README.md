# voice_conversation.py

Hungarian STT / TTS conversation engine built on MLX and LangGraph.

## Requirements

- Mac with Apple Silicon (M-series)
- Python 3.10+ with: `mlx-audio`, `mlx`, `langgraph`, `sounddevice`, `scipy`, `numpy`
- `ffmpeg` (for MP3 output, optional but recommended)
- Microphone (for voice input; falls back to text if unavailable)

## Quick Start

```bash
python3 voice_conversation.py
```

On first run it downloads two HuggingFace models:

| Model | Size |
|---|---|
| TTS: `mlx-community/fish-audio-s2-pro-8bit` | ~2 GB |
| STT: `CogniSoftOrg/canary-1b-v2-mlx-bf16` | ~1.7 GB |

## Run Your Own Conversation

```python
from voice_conversation import *

questions = [
    {"text": "Mondja be a nevét!"},
    {"text": lambda s: f"Köszönöm, {s['last_stt_text']}. Mi a címe?"},
    {"text": "Viszontlátásra!", "record": False},
]
app = build_conversation(questions)
result = run_conversation(app, conv_id="my-demo-01")
export_conversation(result, ".voice_records/my-demo-01/chat.json")
```

## Question Config Fields

| Field | Type | Description |
|---|---|---|
| `text` | `str` or `callable(state) -> str` | Agent line to speak |
| `validator` | `callable(str) -> (bool, str)` | Validates the STT result; return `(True, "")` or `(False, "msg")` |
| `record` | `bool` (default `True`) | Set `False` for final goodbyes where no user response is expected |

## State Fields (available in lambdas)

- `state["last_stt_text"]` — text of the most recent user utterance
- `state["last_validation"]` — last validation result dict
- `state["turns"]` — full conversation history
- `state["turn_id"]` — current turn number
- `state["conversation_id"]` — unique conversation id

## Validators (custom code slot)

Write any function with signature `(text: str) -> tuple[bool, str]` and pass it as
`"validator"` in a question config.

Included example — validates 11-digit Hungarian tax numbers:

```python
hungarian_tax_number_validator("70285424318")  # -> (True, "")
```

## Output Files

```
.voice_records/<conv_id>/
    <conv_id>_<turn>.mp3           TTS audio (agent)
    <conv_id>_<turn>_input.wav     STT audio (user, when mic used)
    conversation.json              Full transcript with voice file paths
```

JSON format:

```json
{
  "conversation_id": "abc123",
  "messages": [
    {"role": "agent", "content": "...", "tts_path": ".../0000.mp3"},
    {"role": "user",  "content": "...", "stt_path": ".../0000_input.wav",
     "validation": {"valid": true, "error": ""}}
  ]
}
```

## Models

Change at the top of `voice_conversation.py`:

```python
TTS_MODEL = "mlx-community/fish-audio-s2-pro-8bit"
STT_MODEL = "CogniSoftOrg/canary-1b-v2-mlx-bf16"
```

Set either to any MLX-compatible model on HuggingFace.
