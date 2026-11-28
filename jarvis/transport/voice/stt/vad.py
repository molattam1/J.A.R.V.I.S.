"""Interchangeable voice activity detectors on 16 kHz PCM blocks."""

from typing import Protocol

from ..utils.normalizer import SAMPLE_RATE, VAD_FRAMES


class VoiceDetector(Protocol):
    def active(self, pcm: bytes) -> bool: ...

    def reset(self) -> None: ...


class EnergyVAD:
    def __init__(self, threshold: float):
        import numpy as np

        self.np = np
        self.threshold = threshold

    def active(self, pcm: bytes) -> bool:
        samples = self.np.frombuffer(pcm, dtype="<i2").astype(self.np.float32)
        return float(self.np.sqrt(self.np.mean(samples * samples))) >= self.threshold * 32768

    def reset(self) -> None:
        pass


class SileroVAD:
    """Run a Silero streaming ONNX model using its recurrent state."""

    def __init__(self, model: str, threshold: float):
        if not model:
            raise ValueError("Set voice.vad.model to a Silero streaming ONNX file")
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Install the vad extra to use Silero VAD") from exc
        self.np = np
        self.threshold = threshold
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model, sess_options=options, providers=["CPUExecutionProvider"]
        )
        if {item.name for item in self.session.get_inputs()} != {"input", "state", "sr"}:
            raise ValueError("The Silero model must accept input, state and sr (streaming ONNX)")
        self.input = np.zeros((1, VAD_FRAMES + 64), dtype=np.float32)
        self.rate = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def active(self, pcm: bytes) -> bool:
        self.input[:, 64:] = self.np.frombuffer(pcm, dtype="<i2") / 32768.0
        probability, self.state = self.session.run(
            None, {"input": self.input, "state": self.state, "sr": self.rate}
        )
        self.input[:, :64] = self.input[:, -64:]
        return float(probability.item()) >= self.threshold

    def reset(self) -> None:
        self.input.fill(0)
        self.state = self.np.zeros((2, 1, 128), dtype=self.np.float32)
