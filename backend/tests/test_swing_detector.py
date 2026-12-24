"""Wrist-velocity swing trigger (backend/vision/swing_detector.py) on synthetic poses.

The pipeline runs pose detection every `player_detection_interval` frames and
carries each pose forward in between, and uploads arrive at 30 or 60 fps. The
trigger must mean the same wrist speed in every case.
"""
import numpy as np

from backend.vision.swing_detector import SwingDetector

TRACK = 1
BOX = [0.0, 0.0, 200.0, 400.0]


def _pose(wrist_x: float) -> np.ndarray:
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[9, :2] = (wrist_x, 200.0)
    kps[10, :2] = (wrist_x, 220.0)
    kps[:, 2] = 0.9
    return kps


def _track(wrist_x: list[float], every: int = 1) -> list[dict]:
    """Per-frame poses observed every `every` frames and carried forward between
    observations, the way run_pipeline fills frames YOLO skipped."""
    frames, last = [], None
    for i, x in enumerate(wrist_x):
        if i % every == 0:
            last = _pose(x)
        frames.append({TRACK: last})
    return frames


def _wrist_path(speeds_px_per_s: list[float], fps: float) -> list[float]:
    """Wrist x per frame for a sequence of per-frame speeds given in px/s."""
    xs, x = [], 100.0
    for speed in speeds_px_per_s:
        x += speed / fps
        xs.append(x)
    return xs


def _detect(poses: list[dict], fps: float, **kwargs) -> list[dict]:
    n = len(poses)
    return SwingDetector(**kwargs).detect(
        pose_keypoints_per_frame=poses,
        ball_track=[None] * n,  # no ball seen: the proximity check never filters
        player_detections=[{TRACK: BOX}] * n,
        fps=fps,
    )


def _profile(seconds: float, fps: float, idle: float, bursts: list[tuple[float, float, float]]) -> list[float]:
    """Per-frame wrist speed (px/s): `idle` everywhere, `speed` during each (start_s, dur_s, speed) burst."""
    speeds = [idle] * int(round(seconds * fps))
    for start, dur, speed in bursts:
        for i in range(int(round(start * fps)), int(round((start + dur) * fps))):
            speeds[i] = speed
    return speeds


def test_carried_forward_pose_does_not_add_up_to_a_swing():
    # A ready-position shuffle at 180 px/s (6 px/frame at 30 fps) is below the
    # 15 px/frame trigger. Seen only every 3rd frame, each observation moves the
    # wrist 18 px at once; that jump must not be read as an 18 px/frame swing.
    poses = _track(_wrist_path(_profile(4.0, 30.0, idle=180.0, bursts=[]), 30.0), every=3)
    assert _detect(poses, fps=30.0) == []


def test_real_swing_is_still_found_with_sparse_pose():
    speeds = _profile(4.0, 30.0, idle=0.0, bursts=[(2.0, 0.2, 900.0)])  # 30 px/frame for 6 frames
    events = _detect(_track(_wrist_path(speeds, 30.0), every=3), fps=30.0)
    assert len(events) == 1
    assert abs(events[0]["peak_frame"] - 60) <= 3


def test_trigger_means_the_same_speed_at_60_fps():
    # 600 px/s is 20 px/frame at 30 fps but only 10 px/frame at 60 fps.
    for fps in (30.0, 60.0):
        speeds = _profile(4.0, fps, idle=0.0, bursts=[(2.0, 0.2, 600.0)])
        events = _detect(_track(_wrist_path(speeds, fps)), fps=fps)
        assert len(events) == 1, fps
        assert abs(events[0]["peak_frame"] / fps - 2.0) <= 0.1, fps


def test_one_stroke_is_one_event_at_30_and_60_fps():
    # Backswing and forward swing 0.4 s apart are one stroke; two strokes by the
    # same player 1.5 s apart are two.
    bursts = [(1.0, 0.1, 900.0), (1.4, 0.1, 900.0), (2.9, 0.1, 900.0)]
    for fps in (30.0, 60.0):
        events = _detect(_track(_wrist_path(_profile(4.0, fps, 0.0, bursts), fps), every=3), fps=fps,
                         min_gap_seconds=0.8)
        assert [round(e["peak_frame"] / fps, 1) for e in events] == [1.0, 2.9], fps
