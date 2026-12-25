"""Stroke and rally bookkeeping in run_pipeline, end to end on scripted detections.

The models, the video capture and the video writer are fakes, so the real
orchestration in run_pipeline runs without footage, weights, network or files.
"""
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

N_FRAMES = 240  # 8 s at 30 fps
FPS = 30.0
FRAME_SHAPE = (360, 640, 3)  # the minimap overlay needs at least 350 rows
NEAR_BOX = [250.0, 100.0, 350.0, 340.0]
# Court-reference coordinates (an identity homography maps pixels straight onto
# the reference): y=2000 is the near half, y=1000 the far half (net at y=1748).
NEAR_HALF, FAR_HALF = (800.0, 2000.0), (800.0, 1000.0)
BALL = [FAR_HALF if 61 <= i <= 120 else NEAR_HALF for i in range(N_FRAMES)]
BOUNCES = {50, 170}
SWING_PEAKS = [30, 90, 150]  # near player; at frame 90 the ball is across the net
LABELS = ["Forehand", "Backhand", "Serve/Overhead"]


class FakeCapture:
    def __init__(self, *args, **kwargs):
        self.pos = 0

    def isOpened(self):
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FRAME_COUNT: N_FRAMES,
            cv2.CAP_PROP_FPS: FPS,
            cv2.CAP_PROP_FRAME_WIDTH: FRAME_SHAPE[1],
            cv2.CAP_PROP_FRAME_HEIGHT: FRAME_SHAPE[0],
        }.get(prop, 0)

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.pos = int(value)
        return True

    def read(self):
        if self.pos >= N_FRAMES:
            return False, None
        self.pos += 1
        return True, np.zeros(FRAME_SHAPE, dtype=np.uint8)

    def release(self):
        pass


class FakeWriter:
    def __init__(self, *args, **kwargs):
        pass

    def write(self, frame):
        pass

    def release(self):
        pass


class FakeBallDetector:
    roi_backfill_count = 0

    def __init__(self, *args, **kwargs):
        self.calls = 0

    def infer_single(self, frame):
        self.calls += 1
        return BALL[self.calls - 1]

    def infer_with_far_roi(self, frame, H_frame):
        return self.infer_single(frame)


class FakePlayerTracker:
    def __init__(self, *args, **kwargs):
        pass

    def detect_frame(self, frame):
        return {1: list(NEAR_BOX)}, {1: np.zeros((17, 3), dtype=np.float32)}

    def detect_frame_with_far_roi(self, frame, H_frame):
        return self.detect_frame(frame)

    def choose_and_filter_players(self, H_ref, player_detections, pose_keypoints_per_frame, **kwargs):
        return player_detections, pose_keypoints_per_frame


class FakeBounceDetector:
    def __init__(self, *args, **kwargs):
        self.model = object()

    def predict(self, x, y, smooth=True):
        return set(BOUNCES)


class FakeStrokeClassifier:
    def __init__(self, *args, **kwargs):
        self.labels = iter(LABELS)

    def predict(self, pose_sequence):
        return None, next(self.labels)


class FakeSwingDetector:
    def __init__(self, *args, **kwargs):
        pass

    def detect(self, pose_keypoints_per_frame, ball_track, player_detections, **kwargs):
        return [
            {"peak_frame": p, "window_start": p - 15, "window_end": p + 30, "track_id": 1, "wrist_velocity": 30.0}
            for p in SWING_PEAKS
        ]


@pytest.fixture
def run_scripted(monkeypatch):
    """Return a function that runs run_pipeline in local mode on the scripted
    detections, with or without a court homography."""
    import backend.models as models
    import backend.pipeline.run as pipeline
    from backend.pipeline.config import PipelineConfig

    fakes = {
        "BallDetector": FakeBallDetector,
        "PlayerTracker": FakePlayerTracker,
        "BounceDetector": FakeBounceDetector,
        "PoseStrokeClassifier": FakeStrokeClassifier,
        "ActionRecognition": Mock(),
        "TrajectoryRectifier": Mock(),
    }
    for name, fake in fakes.items():
        monkeypatch.setitem(vars(models), name, fake)
    storage = ModuleType("backend.pipeline.storage")
    for name in ("upload_processed_video", "upload_heatmap_png", "get_supabase", "upload_results_parallel"):
        setattr(storage, name, Mock())
    storage.make_streamable_mp4 = lambda path, **kwargs: path
    storage.ProcessedVideoUploadError = RuntimeError
    storage.PROCESSED_VIDEO_UPLOAD_ERROR = "Upload failed"
    monkeypatch.setitem(sys.modules, "backend.pipeline.storage", storage)
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(pipeline.cv2, "VideoWriter", FakeWriter)
    monkeypatch.setattr(pipeline, "CourtLineDetector", lambda **kwargs: object())
    monkeypatch.setattr(pipeline, "SwingDetector", FakeSwingDetector)
    reports = []
    monkeypatch.setattr(pipeline, "generate_scouting_report", lambda **kwargs: reports.append(kwargs) or "report")

    def run(calibrated: bool):
        H_ref = np.eye(3) if calibrated else None
        monkeypatch.setattr(pipeline, "_detect_court_once", lambda frames, detector, estimator: (H_ref, None))
        config = PipelineConfig(device="cpu", camera_auto_identify=False, generate_heatmaps=False,
                                enable_inpaint_net=False)
        result = pipeline.run_pipeline("clip.mp4", "scripted-match", local_mode=True, config=config)
        return SimpleNamespace(result=result, report_inputs=reports[-1])

    return run


def _stroke_counts(stats: dict) -> tuple:
    return stats["forehand_count"], stats["backhand_count"], stats["serve_count"]


def test_uncalibrated_run_counts_its_swings(run_scripted):
    # Without a court homography no swing can be gated, so every classified
    # swing counts; the totals must not silently drop to zero.
    run = run_scripted(calibrated=False)
    assert _stroke_counts(run.report_inputs["stats"]) == (1, 1, 1)
    assert run.report_inputs["rally_summary"]["avg_length"] == 3


def test_calibrated_run_counts_only_gated_swings(run_scripted):
    # The frame-90 swing fires while the ball is on the far half: it is not a
    # stroke, so it is neither counted nor part of a rally.
    run = run_scripted(calibrated=True)
    assert _stroke_counts(run.report_inputs["stats"]) == (1, 0, 1)
    rallies = run.result["events"]["rallies"]
    assert [shot["frame"] for rally in rallies for shot in rally["shots"]] == [30, 150]


def test_rally_count_is_the_rally_summary_total(run_scripted):
    # One rally (no 4 s gap between events). rally_count is stored next to
    # rally_summary and both reach the scouting report, so they must agree.
    run = run_scripted(calibrated=True)
    total = run.result["events"]["rally_summary"]["total"]
    assert total == 1
    assert run.result["meta"]["rally_count"] == total
    assert run.report_inputs["stats"]["rally_count"] == total
