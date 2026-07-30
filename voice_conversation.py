import os, json, uuid, re, time
from pathlib import Path
from typing import TypedDict, Optional, Callable, Any
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
from langgraph.graph import StateGraph, END
from mlx_audio.tts.generate import generate_audio, load_model as load_tts_model
from mlx_audio.stt.generate import generate_transcription, load_model as load_stt_model


VOICE_DIR = ".voice_records"
TTS_MODEL = "mlx-community/fish-audio-s2-pro-8bit"
STT_MODEL = "CogniSoftOrg/canary-1b-v2-mlx-bf16"
SAMPLE_RATE = 44100
RECORD_TIMEOUT = 15.0


ValidatorFn = Callable[[str], tuple[bool, str]]


class Turn(TypedDict):
    role: str
    text: str
    tts_path: Optional[str]
    stt_path: Optional[str]
    validation: Optional[dict]


class State(TypedDict):
    conversation_id: str
    turns: list[Turn]
    turn_id: int
    last_stt_text: str
    last_stt_path: str
    last_validation: Optional[dict]
    completed: bool


_tts_model = None
_stt_model = None


def _load_tts():
    global _tts_model
    if _tts_model is None:
        print("[TTS] Loading model...")
        _tts_model = load_tts_model(TTS_MODEL)
    return _tts_model


def _load_stt():
    global _stt_model
    if _stt_model is None:
        print("[STT] Loading model...")
        _stt_model = load_stt_model(STT_MODEL)
    return _stt_model


def check_mic() -> bool:
    devices = sd.query_devices()
    return any(d["max_input_channels"] > 0 for d in devices)


def record_audio(duration: float = RECORD_TIMEOUT) -> Optional[np.ndarray]:
    if not check_mic():
        return None
    print(f"\n[REC] Recording for {duration}s... (speak now)")
    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    print("[REC] Done")
    return audio


def save_wav(audio: np.ndarray, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wav.write(path, SAMPLE_RATE, np.int16(audio * 32767))


def text_to_speech(text: str, conv_dir: str, prefix: str) -> str:
    model = _load_tts()
    mp3_path = os.path.join(conv_dir, f"{prefix}.mp3")
    generate_audio(
        text=text,
        model=model,
        output_path=conv_dir,
        file_prefix=prefix,
        audio_format="mp3",
        lang_code="hu_HU",
        play=True,
        join_audio=True,
        verbose=False,
    )
    return mp3_path


def speech_to_text(audio_path: str) -> str:
    model = _load_stt()
    result = generate_transcription(
        model=model,
        audio=audio_path,
        format="txt",
        verbose=False,
        language="hu",
    )
    if isinstance(result, str):
        return result.strip()
    return getattr(result, "text", str(result)).strip()


def export_conversation(state: State, output_path: str):
    conv_id = state["conversation_id"]
    messages = []
    for turn in state["turns"]:
        msg = {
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


def hungarian_tax_number_validator(text: str) -> tuple[bool, str]:
    digits = re.sub(r"\D", "", text)
    if len(digits) != 11:
        return False, f"Adószámnak 11 számjegyűnek kell lennie, jelenleg {len(digits)} számjegy"
    first_8 = digits[:8]
    total = sum(int(d) * (i + 1) for i, d in enumerate(first_8))
    expected = total % 11
    if expected == 10:
        return False, "Érvénytelen adószám (checksum 10)"
    if int(digits[8]) != expected:
        return False, f"Adószám ellenőrző összeg nem egyezik (várt: {expected}, kapott: {digits[8]})"
    return True, ""


def make_question_node(
    text_or_func: str | Callable[[State], str],
    validator: Optional[ValidatorFn] = None,
    record: bool = True,
):
    def node(state: State) -> dict:
        conv_id = state["conversation_id"]
        turn_id = state["turn_id"]
        conv_dir = os.path.join(VOICE_DIR, conv_id)
        os.makedirs(conv_dir, exist_ok=True)

        text = text_or_func(state) if callable(text_or_func) else text_or_func
        prefix = f"{conv_id}_{turn_id:04d}"

        print(f"\n--- Turn {turn_id} ---")
        print(f"[AGENT] {text}")

        tts_path = text_to_speech(text, conv_dir, prefix)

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
                stt_text = input("[INPUT] No mic detected. Type your response: ")

            print(f"[USER] {stt_text}")

            if validator and stt_text:
                valid, error = validator(stt_text)
                validation = {"valid": valid, "error": error}
                tag = "VALID" if valid else f"INVALID: {error}"
                print(f"[VALIDATION] {tag}")

        turns = list(state.get("turns", []))
        turns.append(Turn(role="agent", text=text, tts_path=tts_path, stt_path=None, validation=None))
        if record:
            turns.append(Turn(role="user", text=stt_text, tts_path=None, stt_path=stt_path, validation=validation))

        return {
            "turns": turns,
            "turn_id": turn_id + 1,
            "last_stt_text": stt_text,
            "last_stt_path": stt_path or "",
            "last_validation": validation,
        }

    return node


def build_conversation(questions: list[dict]) -> StateGraph:
    graph = StateGraph(State)
    for i, q in enumerate(questions):
        node_name = f"question_{i}"
        node_fn = make_question_node(
            text_or_func=q.get("text", ""),
            validator=q.get("validator"),
            record=q.get("record", True),
        )
        graph.add_node(node_name, node_fn)
    for i in range(len(questions) - 1):
        graph.add_edge(f"question_{i}", f"question_{i+1}")
    graph.add_edge(f"question_{len(questions) - 1}", END)
    graph.set_entry_point("question_0")
    return graph.compile()


def run_conversation(
    app,
    conv_id: Optional[str] = None,
) -> State:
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


if __name__ == "__main__":
    questions = [
        {"text": "Köszönjük, hogy velünk tesztelsz! Kérlek mondd be a beszélgetés azonosítóját!"},
        {
            "text": lambda s: f"A következő azonosítót értettem: {s['last_stt_text']}. Kérem mondja be a cég tizenegy jegyű adószámát, számjegyenként egyesével!",
            "validator": hungarian_tax_number_validator,
        },
        {
            "text": lambda s: f"A következő adószámot értettem: {s['last_stt_text']}. Ez így helyes?",
        },
        {"text": "Viszontlátásra!", "record": False},
    ]
    app = build_conversation(questions)
    result = run_conversation(app)
    export_path = os.path.join(VOICE_DIR, result["conversation_id"], "conversation.json")
    export_conversation(result, export_path)
