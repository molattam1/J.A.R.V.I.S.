"""Wake-word provider interface and openWakeWord implementation."""

from typing import Protocol


class WakeDetector(Protocol):
    def detects(self, pcm: bytes) -> bool: ...

    def reset(self) -> None: ...


class OpenWakeWord:
    def __init__(self, model: str, threshold: float) -> None:
        if not model:
            raise ValueError("Set voice.wake.model to an openWakeWord model name or ONNX path")
        try:
            import numpy as np
            from openwakeword.model import Model
        except ImportError as exc:
            raise RuntimeError("Install the wake extra to use openWakeWord") from exc
        self.np = np
        self.threshold = threshold
        try:
            self.model = Model(wakeword_models=[model], inference_framework="onnx")
        except (ValueError, FileNotFoundError) as exc:
            raise RuntimeError(
                "Could not load the wake model. Download openWakeWord assets or check voice.wake.model"
            ) from exc

    def detects(self, pcm: bytes) -> bool:
        predictions = self.model.predict(self.np.frombuffer(pcm, dtype="<i2"))
        return max(predictions.values(), default=0.0) >= self.threshold

    def reset(self) -> None:
        self.model.reset()
