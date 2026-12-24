"""An upload that is not a decodable video must fail its run with a message the
coach can act on, before any model loads. Before 2026-12-24 such a file ran
through every stage on 0 frames, the encoder failed, the original bytes were
uploaded as the processed video, and the recording was marked done with
all-zero statistics (found by the local end-to-end suite)."""

from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import backend.models as models
import backend.pipeline.storage as storage
from backend.pipeline import run as pipeline


@pytest.fixture
def not_a_video(tmp_path):
    path = tmp_path / "corrupt clip.mp4"
    path.write_text("this is not a video file\n")
    return str(path)


def test_unreadable_upload_stops_before_any_model_loads(monkeypatch, not_a_video):
    for name in ("BallDetector", "PlayerTracker", "BounceDetector", "PoseStrokeClassifier",
                 "TrajectoryRectifier", "ActionRecognition"):
        monkeypatch.setattr(models, name, Mock(side_effect=AssertionError(f"{name} was loaded")))
    with pytest.raises(pipeline.UnreadableVideoError):
        pipeline.run_pipeline(not_a_video, "match-1", local_mode=True)


def test_unreadable_upload_fails_the_attempt_with_an_actionable_message(monkeypatch, not_a_video):
    attempt = Mock()
    monkeypatch.setattr(pipeline, "ProcessingAttempt", Mock(return_value=attempt))
    monkeypatch.setattr(storage, "get_supabase", Mock())
    with pytest.raises(pipeline.UnreadableVideoError):
        pipeline.run_pipeline(not_a_video, "match-1", attempt_id="attempt-1")
    attempt.fail.assert_called_once_with(pipeline.UNREADABLE_VIDEO_ERROR)


def test_a_decodable_video_passes_the_check(tmp_path):
    path = str(tmp_path / "tiny.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48))
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    pipeline._require_readable_video(path)
