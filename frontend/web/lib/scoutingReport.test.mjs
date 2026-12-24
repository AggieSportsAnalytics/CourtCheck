// Run with `npm test` (node --test). Checks the recording page's report parser
// against reports in both stored formats.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseScoutingReport } from './scoutingReport.ts';

// Written by backend/tests/test_scouting_report.py's renderer — the format every
// report generated since the 2026-12-23 model migration is stored in.
const fixture = JSON.parse(
  readFileSync(new URL('../../../backend/tests/fixtures/scouting_report_rendered.json', import.meta.url), 'utf8'),
);

test('reports rendered by the backend parse into all six sections', () => {
  const s = fixture.sections;
  assert.deepEqual(parseScoutingReport(fixture.rendered), {
    matchSnapshot: s.match_snapshot,
    positioningTendencies: s.positioning_tendencies,
    errorPatterns: s.error_patterns,
    strengths: s.strengths,
    areasToImprove: s.areas_to_improve,
    oneLineAdjustment: s.one_line_adjustment,
  });
});

test('older free-text GPT-4o-mini reports still parse by heading, not position', () => {
  const legacy = [
    'Here is the report:',
    '',
    '**1) Match Snapshot**',
    'You played 12 rallies.',
    '',
    '**3) Error Patterns**',
    'Backhands went long.',
    '',
    '**6) One-Line Coaching Adjustment**',
    'Take the backhand early.',
  ].join('\n');
  const parsed = parseScoutingReport(legacy);
  assert.equal(parsed.matchSnapshot, 'You played 12 rallies.');
  assert.equal(parsed.errorPatterns, 'Backhands went long.');
  assert.equal(parsed.oneLineAdjustment, 'Take the backhand early.');
});

test('a missing report renders the empty state', () => {
  assert.equal(parseScoutingReport(null), null);
  assert.equal(parseScoutingReport('   '), null);
});
