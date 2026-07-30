"""
Hungarian voice conversation engine using MLX (Apple Silicon) and LangGraph.

Flow per turn:
  1. Agent text is synthesised to speech via TTS model → saved as MP3 + played aloud
  2. Microphone records the user's spoken answer
  3. STT model transcribes the recording → plain text
  4. Optional validator checks the transcription
  5. Everything is stored in a LangGraph state and exported as JSON

Models (downloaded from HuggingFace on first use):
  TTS: mlx-community/fish-audio-s2-pro-8bit
  STT: CogniSoftOrg/canary-1b-v2-mlx-bf16

Requirements:
  Mac with Apple Silicon, Python 3.10+, mlx-audio, mlx, langgraph,
  sounddevice, scipy, numpy, ffmpeg (for MP3), microphone.
"""

import os
import json
import uuid
import re
import time
from pathlib import Path
from typing import TypedDict, Optional, Callable, Any

import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav

from langgraph.graph import StateGraph, END
from mlx_audio.tts.generate import generate_audio, load_model as load_tts_model
from mlx_audio.stt.generate import generate_transcription, load_model as load_stt_model


# ──────────────────────────────────────────────────────────────────────
# Configuration – tweak these before running
# ──────────────────────────────────────────────────────────────────────

VOICE_DIR = ".voice_records"          # all audio & JSON exports land here
TTS_MODEL = "mlx-community/fish-audio-s2-pro-8bit"
STT_MODEL = "CogniSoftOrg/canary-1b-v2-mlx-bf16"
SAMPLE_RATE = 44100                   # microphone recording sample rate
RECORD_TIMEOUT = 15.0                 # seconds to wait for user speech

# Type alias for any validation function you plug in.
# It receives the STT transcript and returns (is_valid, error_message).
ValidatorFn = Callable[[str], tuple[bool, str]]


# ──────────────────────────────────────────────────────────────────────
# State type definitions  (LangGraph uses TypedDict for the state)
# ──────────────────────────────────────────────────────────────────────

class Turn(TypedDict):
    """One exchange: either an agent utterance or a user response."""
    role: str                         # "agent" | "user"
    text: str                         # what was said / transcribed
    tts_path: Optional[str]           # path to the TTS-generated MP3 (agent only)
    stt_path: Optional[str]           # path to the user's recorded WAV (user only)
    validation: Optional[dict]        # {"valid": bool, "error": str} after validator runs


class State(TypedDict):
    """Full conversation state – rebuilt every LangGraph tick."""
    conversation_id: str              # unique id for this conversation
    turns: list[Turn]                 # every turn so far, in order
    turn_id: int                      # 0‑based counter, incremented after each turn
    last_stt_text: str                # the *last* transcribed user text (handy in lambdas)
    last_stt_path: str                # path to the *last* user recording WAV
    last_validation: Optional[dict]   # validation result of the *last* turn
    completed: bool                   # unused flag, reserved


# ──────────────────────────────────────────────────────────────────────
# Model singletons  (loaded once, reused across all turns)
# ──────────────────────────────────────────────────────────────────────

_tts_model = None
_stt_model = None


def _load_tts():
    """Lazy‑load the TTS model – downloads from HF on first call."""
    global _tts_model
    if _tts_model is None:
        print("[TTS] Loading model...")
        _tts_model = load_tts_model(TTS_MODEL)
    return _tts_model


def _load_stt():
    """Lazy‑load the STT model – downloads from HF on first call."""
    global _stt_model
    if _stt_model is None:
        print("[STT] Loading model...")
        _stt_model = load_stt_model(STT_MODEL)
    return _stt_model


# ──────────────────────────────────────────────────────────────────────
# Microphone helpers
# ──────────────────────────────────────────────────────────────────────

def check_mic() -> bool:
    """Return True when at least one input device (microphone) is available."""
    devices = sd.query_devices()
    return any(d["max_input_channels"] > 0 for d in devices)


def record_audio(duration: float = RECORD_TIMEOUT) -> Optional[np.ndarray]:
    """
    Record from the default microphone.

    Returns a float32 numpy array of shape (samples, 1), or None when no
    microphone is found (caller then falls back to keyboard input).
    """
    if not check_mic():
        return None
    print(f"\n[REC] Recording for {duration}s... (speak now)")
    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    print("[REC] Done")
    return audio


def save_wav(audio: np.ndarray, path: str):
    """Write a float32 numpy array to a 16‑bit WAV file, creating parent dirs."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wav.write(path, SAMPLE_RATE, np.int16(audio * 32767))


# ──────────────────────────────────────────────────────────────────────
# TTS  (text → speech)
# ──────────────────────────────────────────────────────────────────────

def text_to_speech(text: str, conv_dir: str, prefix: str) -> str:
    """
    Generate MP3 audio from *text* using the loaded TTS model.

    Parameters
    ----------
    conv_dir : str
        Directory where the MP3 will be saved (inside VOICE_DIR/<conv_id>/).
    prefix : str
        File name stem, typically "<conv_id>_<turn>".

    Returns
    -------
    str  – absolute path to the generated MP3.
    """
    model = _load_tts()
    mp3_path = os.path.join(conv_dir, f"{prefix}.mp3")
    generate_audio(
        text=text,
        model=model,
        output_path=conv_dir,
        file_prefix=prefix,
        audio_format="mp3",
        lang_code="hu_HU",       # Hungarian – change for other languages
        play=True,               # play through speakers
        join_audio=True,         # one file per turn, even with multiple segments
        verbose=False,
    )
    return mp3_path


# ──────────────────────────────────────────────────────────────────────
# STT  (speech → text)
# ──────────────────────────────────────────────────────────────────────

def speech_to_text(audio_path: str) -> str:
    """
    Transcribe a WAV file using the loaded STT model.

    Returns the cleaned‑up transcription string.
    """
    model = _load_stt()
    result = generate_transcription(
        model=model,
        audio=audio_path,
        format="txt",
        verbose=False,
        language="hu",           # Hungarian – change for other languages
    )
    if isinstance(result, str):
        return result.strip()
    return getattr(result, "text", str(result)).strip()


# ──────────────────────────────────────────────────────────────────────
# JSON export
# ──────────────────────────────────────────────────────────────────────

def export_conversation(state: State, output_path: str):
    """
    Serialise the entire conversation to a JSON file.

    The format mimics an OpenAI chat transcript with extra fields
    for voice file paths and validation results.

    Returns the export dict.
    """
    conv_id = state["conversation_id"]
    messages = []
    for turn in state["turns"]:
        msg: dict[str, Any] = {
            "role": turn["role"],
            "content": turn["text"],
        }
        if turn.get("tts_path"):
            msg["tts_path"] = turn["tts_path"]
        if turn.get("stt_path"):
            msg["stt_path"] = turn["stt_path"]
        if turn.get("validation"):
            msg["validation"] = turn["validation"]
        messages.append(msg)

    export = {
        "conversation_id": conv_id,
        "messages": messages,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(export, f, ensure_ascii=False, indent=2)
    print(f"[EXPORT] Saved to {output_path}")
    return export


# ──────────────────────────────────────────────────────────────────────
# Built‑in validator examples
# ──────────────────────────────────────────────────────────────────────

def hungarian_tax_number_validator(text: str) -> tuple[bool, str]:
    """
    Validate an 11‑digit Hungarian tax number (adószám).

    Checksum: the 9th digit is (digit_1×1 + digit_2×2 + … + digit_8×8) % 11.
    If checksum = 10 the number is invalid.
    """
    digits = re.sub(r"\D", "", text)
    if len(digits) != 11:
        return (
            False,
            f"Adószámnak 11 számjegyűnek kell lennie, jelenleg {len(digits)} számjegy",
        )
    first_8 = digits[:8]
    total = sum(int(d) * (i + 1) for i, d in enumerate(first_8))
    expected = total % 11
    if expected == 10:
        return False, "Érvénytelen adószám (checksum 10)"
    if int(digits[8]) != expected:
        return (
            False,
            f"Adószám ellenőrző összeg nem egyezik (várt: {expected}, kapott: {digits[8]})",
        )
    return True, ""


# ──────────────────────────────────────────────────────────────────────
# LangGraph node factory
# ──────────────────────────────────────────────────────────────────────

def make_question_node(
    text_or_func: str | Callable[[State], str],
    validator: Optional[ValidatorFn] = None,
    record: bool = True,
):
    """
    Create a LangGraph node that performs one full QA turn.

    The node does (in order):
      1. Resolve the agent text (callable receives the current state).
      2. TTS – synthesise speech, save MP3, play aloud.
      3. Record – capture microphone audio (or fall back to keyboard).
      4. STT – transcribe the recording.
      5. Validate – run *validator* on the transcription (if provided).
      6. Append the agent turn and (when *record* is True) the user turn to state.

    Parameters
    ----------
    text_or_func : str | callable
        The text the agent should speak. When a callable, it is invoked with
        the current *State* so you can reference previous turns, e.g.::

            lambda s: f"Ön ezt mondta: {s['last_stt_text']}"

    validator : callable or None
        Called with the STT result: ``validator(stt_text) -> (bool, str)``.
        The result is stored in the user turn's *validation* field.

    record : bool
        When False the node skips recording/transcription (useful for
        goodbye messages).

    Returns
    -------
    callable
        A LangGraph node function with signature ``(State) -> dict``.
    """

    def node(state: State) -> dict:
        conv_id = state["conversation_id"]
        turn_id = state["turn_id"]
        conv_dir = os.path.join(VOICE_DIR, conv_id)
        os.makedirs(conv_dir, exist_ok=True)

        # 1. Resolve text (support both static strings and dynamic lambdas)
        text = text_or_func(state) if callable(text_or_func) else text_or_func
        prefix = f"{conv_id}_{turn_id:04d}"

        print(f"\n--- Turn {turn_id} ---")
        print(f"[AGENT] {text}")

        # 2. Text → speech (plays through speakers, saves MP3)
        tts_path = text_to_speech(text, conv_dir, prefix)

        # 3‑5. Optional record → STT → validate
        stt_text = ""
        stt_path = None
        validation = None

        if record:
            stt_wav = os.path.join(conv_dir, f"{prefix}_input.wav")
            audio = record_audio()
            if audio is not None:
                save_wav(audio, stt_wav)
                print("[STT] Transcribing...")
                stt_text = speech_to_text(stt_wav)
                stt_path = stt_wav
            else:
                # No microphone – let the user type instead
                stt_text = input("[INPUT] No mic detected. Type your response: ")

            print(f"[USER] {stt_text}")

            # 5. Run the optional validator
            if validator and stt_text:
                valid, error = validator(stt_text)
                validation = {"valid": valid, "error": error}
                tag = "VALID" if valid else f"INVALID: {error}"
                print(f"[VALIDATION] {tag}")

        # 6. Append turn(s) to the conversation history
        turns = list(state.get("turns", []))
        turns.append(
            Turn(role="agent", text=text, tts_path=tts_path, stt_path=None, validation=None)
        )
        if record:
            turns.append(
                Turn(role="user", text=stt_text, tts_path=None, stt_path=stt_path, validation=validation)
            )

        return {
            "turns": turns,
            "turn_id": turn_id + 1,
            "last_stt_text": stt_text,
            "last_stt_path": stt_path or "",
            "last_validation": validation,
        }

    return node


# ──────────────────────────────────────────────────────────────────────
# Graph builder
# ──────────────────────────────────────────────────────────────────────

def build_conversation(questions: list[dict]) -> StateGraph:
    """
    Build and compile a linear LangGraph from a list of question configs.

    Each config dict supports the same keys as ``make_question_node``:

    .. code-block:: python

        [
            {"text": "…", "validator": fn, "record": True},
            {"text": "…", "record": False},
        ]

    Nodes are chained sequentially; the final node routes to END.
    """
    graph = StateGraph(State)

    for i, q in enumerate(questions):
        node_name = f"question_{i}"
        node_fn = make_question_node(
            text_or_func=q.get("text", ""),
            validator=q.get("validator"),
            record=q.get("record", True),
        )
        graph.add_node(node_name, node_fn)

    # Wire nodes in order: question_0 → question_1 → … → END
    for i in range(len(questions) - 1):
        graph.add_edge(f"question_{i}", f"question_{i + 1}")
    graph.add_edge(f"question_{len(questions) - 1}", END)

    graph.set_entry_point("question_0")
    return graph.compile()


# ──────────────────────────────────────────────────────────────────────
# Conversation runner
# ──────────────────────────────────────────────────────────────────────

def run_conversation(
    app,
    conv_id: Optional[str] = None,
) -> State:
    """
    Initialise the state and invoke the compiled LangGraph app.

    Parameters
    ----------
    app : compiled StateGraph
        Return value of ``build_conversation(...)``.
    conv_id : str or None
        Explicit conversation id; a random hex string is used when ``None``.

    Returns
    -------
    State – final state after all question nodes have run.
    """
    initial = State(
        conversation_id=conv_id or uuid.uuid4().hex[:12],
        turns=[],
        turn_id=0,
        last_stt_text="",
        last_stt_path="",
        last_validation=None,
        completed=False,
    )
    return app.invoke(initial)


# ──────────────────────────────────────────────────────────────────────
# Example / demo (runs when the file is executed directly)
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Define the conversation flow as a list of question configs.
    # Each entry becomes one LangGraph node.
    #
    # - static string:      fixed agent text every time
    # - lambda:             dynamic text that can reference prior turns
    # - validator:          runs on the STT transcription
    # - record: False       final turn – no recording, just speech

    questions = [
        {
            "text": "Köszönjük, hogy velünk tesztelsz! "
                    "Kérlek mondd be a beszélgetés azonosítóját!",
        },
        {
            "text": lambda s: (
                f"A következő azonosítót értettem: {s['last_stt_text']}. "
                f"Kérem mondja be a cég tizenegy jegyű adószámát, "
                f"számjegyenként egyesével!"
            ),
            "validator": hungarian_tax_number_validator,
        },
        {
            "text": lambda s: (
                f"A következő adószámot értettem: {s['last_stt_text']}. "
                f"Ez így helyes?"
            ),
        },
        {
            "text": "Viszontlátásra!",
            "record": False,
        },
    ]

    app = build_conversation(questions)
    result = run_conversation(app)

    export_path = os.path.join(
        VOICE_DIR, result["conversation_id"], "conversation.json"
    )
    export_conversation(result, export_path)
