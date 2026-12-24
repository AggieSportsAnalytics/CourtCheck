"""The scouting-report prompt as it was before the 2026-12-23 model migration.

Verbatim copy of the prompt construction from the retired
backend.pipeline.run.generate_scouting_report (gpt-4o-mini via Chat Completions,
max_tokens=500, temperature=0.3, free-text output). Evaluation-only: it lets the
comparison re-run the old model on identical data while that model is still
served. Not imported by application code.
"""

LEGACY_MODEL = "gpt-4o-mini"
LEGACY_MAX_TOKENS = 500
LEGACY_TEMPERATURE = 0.3


def legacy_prompt(
    stats: dict,
    fps: float,
    num_frames: int,
    position_summary: "dict | None" = None,
    net_approach_summary: "dict | None" = None,
    error_summary: "dict | None" = None,
    rally_summary: "dict | None" = None,
    shots: "list | None" = None,
) -> str:
    duration_sec = round(num_frames / fps) if fps else 0
    duration_str = f"{duration_sec // 60}m {duration_sec % 60}s"

    handedness = stats.get("handedness", "right")

    fh = stats.get("forehand_count", 0)
    bh = stats.get("backhand_count", 0)
    srv = stats.get("serve_count", 0)
    total_strokes = fh + bh + srv

    # Per-stroke error rate + far-court placement, derived from P1 shots[].
    per_oob = {"forehand": 0, "backhand": 0, "serve": 0, "unknown": 0}
    per_total = {"forehand": 0, "backhand": 0, "serve": 0, "unknown": 0}
    far_left = far_right = 0
    if shots:
        for s in shots:
            if s.get("player") != 1:
                continue
            key = s.get("stroke", "unknown")
            per_total[key] = per_total.get(key, 0) + 1
            if not s.get("in", True):
                per_oob[key] = per_oob.get(key, 0) + 1
            if s.get("court_y", 99) < 39 and s.get("in"):
                if s.get("court_x", 13.5) < 13.5:
                    far_left += 1
                else:
                    far_right += 1

    # Accuracy is the analyzed player's OWN shots only (P1), not the
    # match's combined in/out bounce count.
    p1_total = sum(per_total.values())
    p1_oob = sum(per_oob.values())
    p1_in = p1_total - p1_oob
    p1_acc = f"{round(p1_in / p1_total * 100)}%" if p1_total > 0 else "N/A"

    def err_rate(key: str) -> str:
        t = per_total.get(key, 0)
        return f"{round(per_oob.get(key, 0) / t * 100)}%" if t else "N/A"

    rs = rally_summary or {}
    rs_total = rs.get("total", 0) or 0
    total_rallies = rs_total if rs_total > 0 else stats.get("rally_count", 0)
    avg_length = rs.get("avg_length", "N/A") if rs_total > 0 else "N/A"
    p1_win_rate = rs.get("p1_win_rate", "N/A") if rs_total > 0 else "N/A"
    win_rate_str = f"{p1_win_rate}%" if p1_win_rate != "N/A" else "N/A"
    end_reasons = rs.get("end_reasons", {}) if rs_total > 0 else {}

    ps = position_summary or {}
    na = net_approach_summary or {}
    es = error_summary or {}

    prompt = (
        "You are an assistant coach on a college tennis team writing notes "
        "for the head coach after watching one recording of one player.\n"
        "The player is the one closer to the camera (near side, P1).\n"
        f"Player handedness: {handedness}.\n\n"
        "Write under 220 words. Address the player as 'you'.\n"
        "Voice: a coach talking courtside, not an analyst writing a report. "
        "Plain words. Short sentences mixed with a few longer ones.\n"
        "Rules:\n"
        "- Use ONLY the numbers provided. Never invent a statistic. Cite each "
        "number at most once; do not restate it in another section.\n"
        "- Call it a recording, never a match. A 2-minute clip is not a match.\n"
        "- If a stat is N/A, or the sample is under 5 rallies or under 10 shots, "
        "say the sample is small instead of drawing a conclusion from it.\n"
        "- No praise words and no evaluation adverbs: never write remarkable, "
        "impressive, excellent, strong, solid, showcasing, demonstrating, "
        "notably, effectively, consistently, significantly.\n"
        "- No consulting verbs: never write leverage, capitalize, enhance, "
        "optimize, focus on, consider, aim to, strive.\n"
        "- No 'this suggests' or 'this indicates'. State the observation, then "
        "the drill or the adjustment.\n"
        "- No em dashes. No bullet points. No bold.\n"
        "- Do NOT mention AI, models, cameras, or homography.\n"
        "- Each section is one to three sentences. Section 6 is ONE imperative "
        "sentence under 15 words a coach could say between points.\n\n"
        "Structure your response EXACTLY with these six section headings:\n"
        "1) Match Snapshot\n"
        "2) Positioning Tendencies\n"
        "3) Error Patterns\n"
        "4) Strengths\n"
        "5) Areas to Improve\n"
        "6) One-Line Coaching Adjustment\n\n"
        "=== MATCH DATA ===\n"
        f"Duration: {duration_str}\n"
        f"Total rallies: {total_rallies} | Avg rally length: {avg_length} "
        f"shots | P1 rally win rate: {win_rate_str}\n"
        f"Rally end reasons: {end_reasons}\n\n"
        f"Strokes (near player): Forehand {fh}, Backhand {bh}, Serve {srv} "
        f"(total {total_strokes})\n"
        f"Your shot accuracy (P1 shots only): {p1_acc} "
        f"({p1_in} of {p1_total} of your shots landed in)\n"
        f"Error breakdown — total P1 errors: {es.get('total', 0)} "
        f"(long: {es.get('long', 0)}, wide: {es.get('wide', 0)}, "
        f"net: {es.get('net_err', 0)}, "
        f"missed returns: {es.get('missed_return', 0)})\n"
        f"Error rate by stroke: forehand {err_rate('forehand')}, "
        f"backhand {err_rate('backhand')}, serve {err_rate('serve')}\n"
        f"Far-court placement (P1 in-bounds shots): left {far_left}, "
        f"right {far_right}\n\n"
        "=== POSITIONING (near player, % of frames) ===\n"
        f"Inside baseline: {ps.get('inside_pct', 'N/A')}% | "
        f"On baseline: {ps.get('on_pct', 'N/A')}% | "
        f"5-10 ft behind: {ps.get('behind_5_10_pct', 'N/A')}% | "
        f"10+ ft behind: {ps.get('behind_10_plus_pct', 'N/A')}%\n\n"
        "=== NET GAME ===\n"
        f"Net approaches: {na.get('approaches', 0)} | "
        f"Win rate on approaches: {na.get('win_pct', 0)}%\n"
    )
    return prompt
