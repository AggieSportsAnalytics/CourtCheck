"""PlayerTracker asks YOLO for FP16 only on the GPU. On a CPU, half precision
falls back to PyTorch's slow single-threaded convolution kernels: a 15-second
clip took minutes per frame in the local end-to-end run (2026-12-24)."""

from types import SimpleNamespace

import numpy as np
import pytest

from backend.models import player_tracker


class FakeYOLO:
    instances = []

    def __init__(self, path):
        self.calls = []
        FakeYOLO.instances.append(self)

    def to(self, device):
        self.device = device
        return self

    def _result(self, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(names={0: "person"}, boxes=None, keypoints=None)]

    def track(self, frame, **kwargs):
        return self._result(**kwargs)

    def predict(self, frame, **kwargs):
        return self._result(**kwargs)


@pytest.mark.parametrize("device,half", [("cpu", False), ("cuda", True)])
def test_fp16_only_on_the_gpu(monkeypatch, device, half):
    FakeYOLO.instances = []
    monkeypatch.setattr(player_tracker, "YOLO", FakeYOLO)
    tracker = player_tracker.PlayerTracker(model_path="yolov8m-pose.pt", device=device, imgsz=640)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    tracker.detect_frame(frame)
    calls = [call for model in FakeYOLO.instances for call in model.calls]
    assert calls and all(call["half"] is half for call in calls)
