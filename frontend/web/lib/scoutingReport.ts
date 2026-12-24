import type { ScoutingSections } from '../components/recordings/ScoutingReport';

/**
 * Convert a stored `scouting_report` into the 6-section format. Reports
 * written since the 2026-12-23 model migration are rendered by
 * backend/pipeline/scouting.py from validated structured output, always as
 * "1) Match Snapshot\n<text>\n\n2) ..." with all six headings; older GPT-4o-mini
 * reports are free text, which the heuristics below still handle. If the blob is
 * empty (generation failed or never ran), return null — the page renders an
 * honest empty state instead of fabricated placeholder prose.
 */
export function parseScoutingReport(raw: string | null): ScoutingSections | null {
  if (!raw || !raw.trim()) {
    return null;
  }

  // If the backend returns a structured object stringified as JSON, prefer
  // that. Otherwise fall back to a numbered-section parse.
  try {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === 'object') {
      return {
        matchSnapshot: parsed.matchSnapshot ?? parsed.match_snapshot ?? '',
        positioningTendencies:
          parsed.positioningTendencies ?? parsed.positioning_tendencies ?? '',
        errorPatterns: parsed.errorPatterns ?? parsed.error_patterns ?? '',
        strengths: parsed.strengths ?? '',
        areasToImprove: parsed.areasToImprove ?? parsed.areas_to_improve ?? '',
        oneLineAdjustment:
          parsed.oneLineAdjustment ?? parsed.one_line_adjustment ?? '',
      };
    }
  } catch {
    // not JSON — fall through to numbered-section parse
  }

  // GPT output looks like `1) Match Snapshot\n<body>\n\n2) Positioning ...`.
  // Split on lines that begin with a numbered or markdown-bold header so the
  // section heading is stripped before the body lands in the UI rail.
  // Blocks are assigned to sections by MATCHING THE HEADER TEXT, not by
  // position — the prompt tells the model to omit N/A sections, so a purely
  // positional map shifts every later section under the wrong heading.
  const SECTIONS: (keyof ScoutingSections)[] = [
    'matchSnapshot',
    'positioningTendencies',
    'errorPatterns',
    'strengths',
    'areasToImprove',
    'oneLineAdjustment',
  ];
  const HEADER_KEYWORDS: [RegExp, keyof ScoutingSections][] = [
    [/snapshot/i, 'matchSnapshot'],
    [/position/i, 'positioningTendencies'],
    [/error/i, 'errorPatterns'],
    [/strength/i, 'strengths'],
    [/improve/i, 'areasToImprove'],
    [/adjustment|coaching/i, 'oneLineAdjustment'],
  ];
  // Header text may not contain sentence punctuation — a short prose line
  // ("Kaia held serve well.") must not register as a header.
  const headerRe = /^\s*(?:\*\*|#+\s*)?(?:\d+[\.\)]\s*|[-•]\s*)?([A-Z][^\n*:.,;!?]+?)(?:\*\*)?\s*:?\s*$/;
  const blocks: { header: string; body: string }[] = [];
  let currentHeader = '';
  let current = '';
  for (const rawLine of raw.split('\n')) {
    const line = rawLine.trimEnd();
    const m = line.trim().length < 60 ? line.match(headerRe) : null;
    if (m) {
      if (current.trim()) blocks.push({ header: currentHeader, body: current.trim() });
      currentHeader = m[1] ?? '';
      current = '';
    } else {
      current += (current ? '\n' : '') + line;
    }
  }
  if (current.trim()) blocks.push({ header: currentHeader, body: current.trim() });

  const out: ScoutingSections = {
    matchSnapshot: '',
    positioningTendencies: '',
    errorPatterns: '',
    strengths: '',
    areasToImprove: '',
    oneLineAdjustment: '',
  };

  // Pass 1: label-match blocks to sections via header keywords.
  const unmatched: string[] = [];
  for (const b of blocks) {
    const hit = HEADER_KEYWORDS.find(([re]) => re.test(b.header));
    if (hit && !out[hit[1]]) {
      out[hit[1]] = b.body;
    } else {
      unmatched.push(b.body);
    }
  }

  // Pass 2: unlabeled leftovers (or flat prose with no headers at all) fill
  // the remaining empty sections in order — the old positional behavior.
  const leftovers =
    blocks.length >= 2
      ? unmatched
      : raw
          .split(/\n\s*\n/)
          .map((p) => p.replace(/^[#*\s]+/, '').trim())
          .filter(Boolean);
  let li = 0;
  for (const k of SECTIONS) {
    if (!out[k] && li < leftovers.length) {
      out[k] = leftovers[li++];
    }
  }
  if (!out.oneLineAdjustment && leftovers.length > 0) {
    out.oneLineAdjustment = leftovers[leftovers.length - 1];
  }
  return out;
}
