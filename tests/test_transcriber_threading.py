"""Thread-affinity regression tests for transcribers."""

import sys
import threading
import types

import numpy as np

import audio.transcriber as transcriber_mod


def test_qwen3_mlx_load_and_transcribe_share_executor_thread(monkeypatch):
    calls = {}
    fake_mlx = types.ModuleType("mlx_qwen3_asr")

    class FakeModel:
        def __init__(self):
            self.thread_id = threading.get_ident()

    def load_model(model_id):
        calls["model_id"] = model_id
        calls["load_thread"] = threading.get_ident()
        return FakeModel(), {}

    def transcribe(audio, model, language, verbose):
        calls["transcribe_thread"] = threading.get_ident()
        if threading.get_ident() != model.thread_id:
            raise RuntimeError("There is no Stream(gpu, 1) in current thread")
        return types.SimpleNamespace(text="thread pinned transcript")

    fake_mlx.load_model = load_model
    fake_mlx.transcribe = transcribe
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr", fake_mlx)
    monkeypatch.setattr(
        transcriber_mod,
        "CURRENT_PLATFORM",
        transcriber_mod.Platform.MACOS,
    )

    transcriber = transcriber_mod.Qwen3Transcriber(model="fake-model", language="en")
    try:
        transcriber.load()

        out = {}

        def work():
            try:
                audio = np.full(16000, 0.02, dtype=np.float32)
                out["result"] = transcriber.transcribe(audio)
            except Exception as exc:
                out["error"] = exc

        worker = threading.Thread(target=work)
        worker.start()
        worker.join(timeout=5)

        assert not worker.is_alive()
        assert "error" not in out
        assert out["result"]["text"] == "thread pinned transcript"
        assert calls["model_id"] == "fake-model"
        assert calls["load_thread"] == calls["transcribe_thread"]
        assert calls["load_thread"] != threading.get_ident()
    finally:
        transcriber._mlx_executor.shutdown(wait=True)
