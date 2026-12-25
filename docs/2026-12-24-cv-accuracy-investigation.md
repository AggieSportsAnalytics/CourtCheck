# CV accuracy investigation: stroke, rally and court outputs

Date: 2026-12-24. Branch: `fix/cv-stroke-detection`. Scope: why recording `482cfee0` reported 132
strokes, how accurate the current pipeline is on real uploads, and whether the errors reach the
database and the scouting report.

## Summary

- **132 strokes on `482cfee0` were wrist-speed noise counted as swings.** The swing detector fired as
  often as it was allowed to (every 15 frames, 0.25 s at 60 fps) on one player. It read pose that is
  detected every 3rd frame as if it were per frame, so its trigger sat at a third of the intended wrist
  speed. Low-confidence wrists in this camera framing made it fire almost constantly. In July nothing
  gated the swings, and a wrong court homography zeroed the bounces and shots. The rally count came from
  a different signal than the rally summary.
- On 38 hand-labelled contacts in 3 recordings, the current pipeline counted **118 strokes for 38 real
  ones**: 47 duplicates of real strokes and 33 swings with no stroke. After the fixes it counts **49**:
  35 real, 6 duplicates, 8 false; 3 contacts missed.
- Errors reach the database and the scouting report unchanged. 21 of 27 completed recordings store a
  `rally_count` different from `rally_summary.total`. The stored reports quote the inflated numbers, for
  example "You executed a total of 132 strokes".
- Four defects fixed, each with regression tests: swing-speed units, a zero stroke tally without a
  court, the rally count, and court-frame selection. The backend suite passes: 185 passed, 7 skipped.
- Not fixed: court detection that is consistent but wrong, no calibration for the new UC Davis camera
  angle, an undetected far player, and bounces at racket contacts. These need calibration work or
  labelled data, not threshold edits.

## Method

- **Production, read only.** Match rows came from PostgREST and objects from Storage with the service
  key. The raw video of `482cfee0` is deleted, so its processed (overlaid) video stood in for it. For 5
  recordings the raw upload still exists: `084bb9e2`, `2e7ac6d9`, `d1f99de9`, `cf32a0c6`, `b1a5e4e8`.
  Downloads stayed outside the repository and were deleted afterwards.
- **Local runs.** An instrumented harness, kept outside the repository, called the real
  `run_pipeline(local_mode=True)`:
  - YOLO ran on Apple MPS and everything else on CPU.
  - The harness stubbed out the scouting call and recorded its inputs.
  - It cached detector outputs (TrackNet, YOLO pose, court keypoints), so every code version was
    compared on identical detections.
  - The July code (`bafcb7d0`, the latest backend commit when `482cfee0` was processed on 2026-07-09)
    and the pre-fix integration code (`df48f98d`) were exported outside the repository and run the
    same way.
  - Local stroke totals match the stored production values within 16% (table below). The likely
    causes are fp16 on the A10G versus fp32 locally, and tracker nondeterminism.
- **Manual stroke labels (verified by eye).** I rendered filmstrips centred on the near player (every
  3rd frame, 2-frame strips around uncertain moments) and marked every racket-ball contact of the near
  player. Contact frames are accurate to about ±3 frames.
  - `084bb9e2`: 6 forehands.
  - `d1f99de9`: 26 contacts: 11 serves/overheads, 9 forehands, 4 backhands (one uncertain),
    2 volleys.
  - `cf32a0c6`: 6 contacts; stroke types not labelled.

  An event counts as a hit when a contact falls between 0.5 s before and 1.0 s after its peak (the
  stroke classifier's window at 30 fps). Matching is greedy and one to one. Further events whose window
  holds an already-matched contact are duplicates; the rest are false.
- **Bounces (rough).** For each detected bounce I viewed ball-centred crops from 4 frames before to 4
  frames after it: the first 28 bounces of `d1f99de9` and all 10 of `084bb9e2`.

## Recordings examined

| id | Source and framing | Video | Use |
|---|---|---|---|
| `482cfee0` | Outdoor hard court, camera at court level right behind the near player, square crop | 720×720, 59.94 fps, 45.8 s | Root cause (processed video only) |
| `b0610d3a` | Indoor court, wide elevated view | 832×480, 60 fps, 45.8 s | Twin comparison (processed video only) |
| `084bb9e2` | Coaching video with camera cuts | 1280×792, 30 fps, 30 s | Labelled |
| `d1f99de9` | ATP broadcast with cuts; the near-end player changes at changeovers | 1280×720, 30 fps, 50 s | Labelled |
| `cf32a0c6` | Indoor practice, fixed camera | 1280×720, 60 fps, 35 s | Labelled; also resampled to 30 fps |
| `2e7ac6d9` | Uploaded clip | 1280×792, 30 fps, 30 s | Counts only |
| `b1a5e4e8` | Broadcast highlights; opens on a 7-frame close-up | 1920×1080, 59.94 fps, 17 s | Counts, court |
| new camera | 15 s of the 2026-12-18 UC Davis footage (local file, t = 2095–2110 s, filename hint Court2) | 1920×1080, 30 fps | Stale calibration |

`b0610d3a` is **not** the same footage as `482cfee0`; only the duration matches (verified from both
processed videos). Its lower stroke count (59) reflects a better camera view, not a code difference.

## What produced 132 strokes (`482cfee0`)

Verified from the stored row, the processed video and a rerun of the July code on that video:

1. **All 132 strokes belong to one player.** The stored `rallies` holds a single rally of 132 shots,
   all with `player: 1`. That is 2.9 strokes per second for 45.8 s.
2. **The detector ran at its rate limit.** The July code on the processed video gives 140 swings
   (FH 24 / BH 37 / Serve 79) from one track id. The median spacing between consecutive swings is 15
   frames, and 70% are exactly 15 frames apart, the minimum gap the detector allowed.
3. **Why the trigger was always on.** Present since `2a42aa1f` (2026-03-15):
   - Pose runs every 3rd frame and is carried forward in between. `_compute_wrist_velocities` put each
     3-frame wrist jump on a single frame, so the 15 px/frame trigger fired at 5 px/frame, and every
     pose frame was a local maximum.
   - The trigger and the minimum gap were counted in frames, so at 60 fps the gap was 0.25 s.
     Backswing, contact and follow-through each became a swing.
   - In this framing the wrists are often cut off or blurred. Median wrist keypoint confidence was 0.52,
     with 46% of frames below 0.5; the other clips sit at 0.88 to 0.91 with 2 to 6% below 0.5. The
     near-player track was assembled from several YOLO ids by the spatial fallback: 1,607 of 2,746
     frames, plus 104 hold frames.
4. **Nothing filtered the swings.** The ball-side gate arrived on 2026-09-09 (`6dd7097d`), so in July
   every swing was classified and counted. Most were labelled Serve/Overhead (57 stored). Today's gate
   would not have helped either: it passes all 144 swings because it relies on the court homography.
5. **The court was wrong.** The processed video draws the detected court in the sky. All 10 startup
   frames fit the court poorly (5.0–5.9 px mean keypoint error). Through that homography all 17
   detected bounces fell outside the plausibility box, so `bounce_count` = `shot_count` = 0.
   `position_summary` read "100% 10+ ft behind", and the coverage grid has 4 populated cells.
6. **Two rally counts.** `rally_count` = 3 counted direction reversals of the ball. The rally state
   machine merged 132 swing events, never 4 s apart, into one 45-second rally: `total` 1,
   `avg_length` 132.
7. **The coach saw all of it.** The stored scouting report says "a 46-second rally, which consisted of
   a single exchange", "10+ feet behind the baseline for 100% of the time" and "You executed a total
   of 132 strokes".

On the same video, the pre-fix code reports 144 strokes, with `rally_count` 2 against `total` 1. With
the fixes it reports 45 (9/9/27) and 1 = 1. **45 is not manually verified and is probably still high**:
the wrists are unreliable in this framing and the court is still wrong.

## Measured accuracy

### Strokes on the labelled clips (near player)

Columns are current pipeline → fixed. A duplicate is an extra event on a real stroke; a false event has
no stroke in its window.

| Clip | Real contacts | Counted | Hit | Missed | Duplicates | False | Type correct on hits |
|---|---|---|---|---|---|---|---|
| `084bb9e2` (30 fps) | 6 | 35 → 12 | 6 → 6 | 0 → 0 | 10 → 2 | 19 → 4 | 5/6 → 5/6 |
| `d1f99de9` (30 fps) | 26 | 54 → 29 | 26 → 24 | 0 → 2 | 23 → 3 | 5 → 2 | 22/23 → 20/22 |
| `cf32a0c6` (60 fps) | 6 | 29 → 8 | 6 → 5 | 0 → 1 | 14 → 1 | 9 → 2 | not labelled |
| **Total** | **38** | **118 → 49** | **38 → 35** | **0 → 3** | **47 → 6** | **33 → 8** | |

Precision went from 32% to 71%, recall from 100% to 92%. The 3 misses are a volley and a serve on
`d1f99de9`, and a stroke on `cf32a0c6` whose measured wrist speed stays under the trigger once speed
is measured per frame. The same `cf32a0c6` footage resampled to 30 fps gave 19 strokes before the fix
and 5 after (8 at 60 fps): the old detector depended on the frame rate, and the fixed one varies less.

### All recordings

Columns: strokes (FH/BH/S) · bounces (= `shot_count`) · `rally_count` vs `rally_summary.total`.

| Clip | Stored in production | Current pipeline (local) | Fixed (local) |
|---|---|---|---|
| `084bb9e2` | 35 (27/7/1) · 7 · 1 vs 1 | 35 (29/4/2) · 9 · 2 vs 1 | 12 (10/2/0) · 9 · 1 vs 1 |
| `d1f99de9` | 53 (23/13/17) · 41 · 6 vs 1 | 54 (22/16/16) · 34 · 6 vs 1 | 29 (10/10/9) · 34 · 1 vs 1 |
| `cf32a0c6` | 25 (13/10/2) · 8 · 2 vs 1 | 29 (12/15/2) · 6 · 3 vs 1 | 8 (4/3/1) · 6 · 2 vs 2 |
| `2e7ac6d9` | 36 (20/8/8) · 3 · 3 vs 1 | 34 (19/7/8) · 3 · 3 vs 1 | 14 (6/5/3) · 3 · 2 vs 2 |
| `b1a5e4e8` | 17 (8/8/1) · 5 · 2 vs 2 | 19 (11/6/2) · 8 · 2 vs 1 | 5 (3/1/1) · 16 · 1 vs 1 |
| `482cfee0` | 132 (34/41/57) · 0 · 3 vs 1 | 144 (20/42/82) · 0 · 2 vs 1 | 45 (9/9/27) · 0 · 1 vs 1 |
| new camera, Court2 calibration | n/a | 14 (5/5/4) · 4 · 1 vs 1 | 6 (2/2/2) · 4 · 1 vs 1 |
| new camera, court detection | n/a | 15 (6/5/4) · 2 · 1 vs 1 | 7 (2/4/1) · 2 · 1 vs 1 |

For `482cfee0` the local columns run on the processed video. The July code there gives 140
(24/37/79) · 0 · 3 vs 1, close to the stored row.

### Bounces (rough; most far-court balls are only 3–5 px)

- **`d1f99de9`, first 28 detected bounces.**
  - The plausibility gate rejected 6, all at the far player's racket contacts: correct rejections.
  - Of the 22 kept, 11 look like real bounces, 4 are wrong and 7 could not be judged.
  - The 4 wrong ones: 3 sit on the near player's racket contacts (frames 527, 631, 750) and 1 is the
    ball crossing the net.
- **`084bb9e2`, all 10 detected bounces.**
  - The gate rejected 1, during a camera cut.
  - 1 kept bounce (frame 349) is the near player's forehand at frame 340.
  - The far-court bounces could not be confirmed at this resolution.
- **Not measured.** Missed bounces were not counted. Bounce precision is roughly 50–80%. Racket
  contacts are the main confusion, and the CatBoost model is not given the player's position.

## Other problems found

1. **Duplicate and false swings** (fixed, `7a5654c7`). See the root cause above. Before the fix, one
   stroke could yield up to 5 events (`d1f99de9` frames 1077–1137).
2. **A run without a court homography stored 0 strokes** (fixed, `6c967bff`). `6dd7097d` moved the
   stroke tally into the calibrated branch of the swing gate. Without a homography, the swings were
   kept and drawn into rallies, but forehand/backhand/serve were stored as 0. This bug is latent: no
   production row shows it, because the keypoint model always returns 14 points and so almost always
   yields a homography, even a wrong one.
3. **`rally_count` disagreed with `rally_summary.total`** (fixed, `ad3f88e2`).
   - **Cause:** the two values came from different signals (ball reversals versus the rally state
     machine).
   - **Extent:** 21 of 27 completed recordings disagree.
   - **Where it shows:** the dashboard sums `rally_count`, the recording page shows
     `rally_summary.total`, and the scouting report uses `total` with `rally_count` as a fallback.
4. **Rallies included swings that failed the ball gate** (fixed, `ad3f88e2`). Rally shot totals then
   exceeded the stroke counts: in 8 of 27 completed recordings, rallies hold more near-player shots than
   counted strokes (`d1f99de9`: 72 against 53).
5. **Court detection kept the first startup frame** (fixed, `16d4a347`). `_detect_court_once`
   preferred the frame with the most keypoints, but the model always returns 14, so frame 0 always won.
   - `b1a5e4e8` opens on a close-up. Its court was read from the close-up and drawn in the stands for
     the whole video (keypoint fit 12.0 px); frame 7 fits the court to 0.3 px.
   - The frame-7 court matches the broadcast view (checked by overlay). With it, the far player is
     tracked in 784/1006 frames instead of none, and positions read 53% inside the baseline instead
     of 100% "10+ ft behind".
   - (The commit message quotes 16.8 px versus 0.4 px. That is the same comparison measured on the 10
     non-basis keypoints only.)
6. **Courts that are consistent but wrong** (not fixed). Wrong courts were seen in `482cfee0`
   (5.0 px), `2e7ac6d9` (7.4 px) and the new camera (1.7 px), all checked by overlay. The new
   camera's detected court fits its own keypoints well but is squeezed into the near half: its far
   baseline lies on the real net. A fit-error threshold therefore cannot catch all of them. Every
   court-space output from such a run is wrong: bounce validity and in/out, shot map, position
   summary, errors, and the ball-side swing gate.
7. **Camera identification never matched.** Every clip examined returned `too_low` (best background
   correlation 0.27–0.65, needed 0.75), so every run used startup court detection.
   - For the new UC Davis angle, the filename hint loads the `uc_davis_court2` calibration. Overlaid on
     the new footage, it sits shifted right, and its near baseline falls well inside the real court.
   - Swapping that stale calibration for startup detection changes court-space outputs (4 vs 2 valid
     bounces; position 94% "5–10 ft" vs 54% "10+ ft") but barely changes strokes (14 vs 15 swings).
     Neither court is right. An A10G run of the same 15 s with the Court2 calibration gave 15 swings
     (FH 3 / BH 4 / Serve 7), 4 bounces, and `rally_count` 2 against `total` 1. Locally: 14 swings
     (5/5/4), and 6 (2/2/2) with the fixes.
   - **Stale calibration corrupts bounces, in/out, positions and the swing gate, but it is not why
     strokes outnumber shots.** That was the swing detector.
8. **The far player is rarely found.** Without a calibration there is no far-court detection pass, and
   4 of the 6 recordings found no far player at all. The far player's "shots" come only from
   ball-direction reversals: 0–5 per clip.
9. **The near player's identity is stitched together.** The spatial fallback supplies 26–75% of
   near-player frames (482cfee0: 1,607/2,746; 2e7ac6d9: 671/900). In broadcast footage the "near
   player" changes person at changeovers, so the statistics mix two players.
10. **`shot_count` is the number of valid bounces** by construction: `build_shots` emits one record per
    bounce. The UI and the scouting input call it "shots", so the gap between strokes and shots is partly
    a naming effect. For example, `2e7ac6d9` reports "3 shots" for 30 s of rallying.
11. **The ball-reversal detector counts frames, not seconds** (`detect_shot_frames`,
    `min_change_frames=25`), so at 60 fps it needs half the time. After `ad3f88e2` it only feeds
    heatmaps and far-player contacts. Not changed.
12. **Rallies in edited footage.** Highlight reels with cuts have events less than 4 s apart across
    points, so `d1f99de9` stays a single rally, before and after the fixes.
13. **The stroke classifier's window is counted in frames** (`WINDOW_BEFORE` = 15, `WINDOW_AFTER` = 30,
    resampled to 45 poses). At 60 fps the classifier sees 0.75 s of motion instead of 1.5 s. Stroke
    types at 60 fps were not labelled, so the effect is unmeasured. Not changed: the classifier's
    training clips used the same frame windows, and their frame rate is not recorded.

## Fixes

| Commit | Change | Tests |
|---|---|---|
| `7a5654c7` | `fix(swing)`: spread wrist motion between pose observations over the frames between them; rescale wrist speed to 30 fps (the `swing_velocity_threshold` unit); keep one player's swings at least `swing_min_gap_seconds` = 0.8 s apart (new in `config.py`, replaces the 15-frame gap) | `test_swing_detector.py` (4 new) |
| `6c967bff` | `fix(pipeline)`: tally strokes after either branch of the swing gate, so a run without a court still counts its swings | `test_pipeline_strokes.py::test_uncalibrated_run_counts_its_swings` |
| `ad3f88e2` | `fix(rallies)`: `rally_count` = `len(rallies)` (removes `calculate_rally_count`); the rally event stream skips swings with `contact_ok=False` | `test_pipeline_strokes.py` (2 new), `test_rallies.py` (1 new) |
| `16d4a347` | `fix(court)`: break keypoint-count ties in `_detect_court_once` by court fit error, and log it (`[Court] startup keypoints fit the court to N px`) | `test_pipeline_perf.py` (1 new) |

The `test_pipeline_strokes.py` tests run the real `run_pipeline` orchestration on scripted
detections: fake models, capture and writer, no footage or weights. Every new test fails on the
pre-fix code.

The threshold values were not tuned. An offline sweep on the 38 labelled contacts:

| Setting | F1 |
|---|---|
| Trigger 15 px/frame, gap 0.8 s (chosen) | 0.80 |
| Trigger 18 px/frame | 0.83 |
| Gap 1.0 s | 0.84 |
| Trigger 10 px/frame | 0.75 |
| Gap 0.5 s | 0.71 |

That is too little data to justify retuning, so the trigger value is unchanged; only its units and the
gap are fixed. The court-frame fix leaves the stroke metrics of the three labelled clips unchanged (one
type label flipped).

**Tests:** `python -m pytest backend/tests -q` gives 185 passed, 7 skipped. The baseline was 176 passed,
7 skipped; the 7 skips need a local clip that is not in git.

## What was verified and what was inferred

- **Checked by eye in rendered frames:**
  - stroke contacts and types in `084bb9e2` and `d1f99de9`, and contacts in `cf32a0c6`;
  - court overlays: correct for `084bb9e2`, `d1f99de9`, `cf32a0c6` and `b1a5e4e8` (frame 7); wrong
    for `482cfee0`, `2e7ac6d9`, `b1a5e4e8` (frame 0) and the new camera (both the Court2 calibration
    and startup detection);
  - `482cfee0` and `b0610d3a` are different footage;
  - the bounce judgements above.
- **Measured, not judged by eye:** every count, swing spacing, keypoint confidence, court fit error,
  and the consistency statistics over production rows.
- **Inferred:**
  - that the July production run followed the same path as the local rerun (production logs were not
    available, and the rerun used the processed video);
  - that the 45 strokes the fixed code reports for `482cfee0` are still too many;
  - the causes of the remaining false events (wrist jitter, track id switches);
  - the bounce precision range.

## Limitations

- 38 labelled contacts in 3 clips, one annotator, labelled from filmstrips. Far-player strokes,
  in/out calls and missed bounces were not labelled. `cf32a0c6` stroke types were not labelled.
  `482cfee0` and the new-camera clip were not labelled.
- Runs were local (MPS/CPU), not on the A10G. Production stroke totals differ by up to 16%.
- `482cfee0` was reproduced on its processed video, overlays included, because the raw upload is gone.
- Production rows were not reprocessed or edited. Stored values keep the old inconsistencies until a
  recording is reprocessed.

## Recommended next steps

1. **Build a labelled evaluation set.** About 10 clips covering each camera type: the UC Davis fixed
   cameras including the new angle, phone footage and broadcast. Label contacts with stroke types and
   label bounces. Report precision and recall from `backend/eval/run_eval.py`, and tune
   `swing_velocity_threshold` and `swing_min_gap_seconds` only against that set.
2. **Calibrate the new UC Davis angle and fix camera fallback.**
   - Add a calibration and a fingerprint for the new angle (`backend.tools.calibrate_court`).
   - Stop loading a calibration from the filename hint when the fingerprint correlation is low and no
     keypoint cross-check agrees (`run.py` / `camera_identify.py`). At minimum, record the decision.
3. **Flag uncertain court geometry.** For example: no calibration, a high fit error, or positions that
   read "100% 10+ ft behind". Pass the flag to the scouting report so it omits or hedges court-space
   claims.
4. **Strengthen the swing trigger.** Use wrist keypoint confidence. Normalise speed by body height.
   Require the ball to be seen near the player; today a swing passes when no ball is seen at all.
5. **Give the bounce model player context.** Bounces at racket contacts could be suppressed with the
   player's position, or the CatBoost model retrained with racket-contact negatives.

## Changes needed in files this workstream does not own

- **`supabase/` (optional backfill).** `rally_count` disagrees in 21 completed rows. A migration could
  run `UPDATE matches SET rally_count = (rally_summary->>'total')::int WHERE status = 'done' AND
  rally_summary ? 'total' AND rally_count IS DISTINCT FROM (rally_summary->>'total')::int;`. Rally shot
  lists and stroke counts are only corrected by reprocessing (raw videos still exist for 13 recent
  recordings).
- **`backend/pipeline/scouting.py`.** Add a data-quality line to the report input: court source and fit
  error, and whether the far player was tracked. Tell the model to avoid positioning and placement
  claims when the court is uncertain.
- **`frontend/`.** No change needed for new runs; the dashboard's "Total rallies" (sum of
  `rally_count`) now matches the recording page.
