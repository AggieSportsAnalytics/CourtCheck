// Run with `npm test` (node --test). Summary columns default to '{}' until a
// run writes them, and the recording page must treat that as "no data".
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { summaryOrNull } from './summaries.ts';

test('the column default {} means the summary was never computed', () => {
  assert.equal(summaryOrNull({}), null);
});

test('missing or non-object values are treated as absent', () => {
  for (const value of [null, undefined, '', 'text', 0, 3, true, [], [{ total: 1 }]]) {
    assert.equal(summaryOrNull(value), null, `value ${JSON.stringify(value)}`);
  }
});

test('a computed summary is returned unchanged', () => {
  const errors = { total: 0, long: 0, wide: 0, net_err: 0, missed_return: 0, events: [] };
  assert.equal(summaryOrNull(errors), errors);
});
