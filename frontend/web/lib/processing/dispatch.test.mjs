// Run with `npm test` (node --test). How /api/trigger-process reacts to the
// Modal webhook's answer.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { dispatchProcessing } from './dispatch.ts';

const JOB = { match_id: 'm-1', file_key: 'm-1/clip.mp4', attempt_id: 'a-1' };
const quiet = { info() {}, warn() {}, error() {} };

function run(fetchImpl, extra = {}) {
  let failed = 0;
  const calls = [];
  const outcome = dispatchProcessing(JOB, {
    url: 'https://modal.test/process',
    secret: 'shh',
    failAttempt: async () => { failed += 1; },
    fetchImpl: async (url, init) => { calls.push({ url, init }); return fetchImpl(url, init); },
    log: quiet,
    ...extra,
  });
  return outcome.then((result) => ({ result, failed, calls }));
}

test('a queued job (202) leaves the attempt alone and sends the claimed attempt', async () => {
  const { result, failed, calls } = await run(async () => Response.json({ call_id: 'fc-1' }, { status: 202 }));
  assert.equal(result, 'queued');
  assert.equal(failed, 0);
  assert.deepEqual(JSON.parse(calls[0].init.body), JOB);
  assert.equal(calls[0].init.headers.Authorization, 'Bearer shh');
});

test('an error status fails the attempt immediately', async () => {
  for (const status of [400, 401, 503]) {
    const { result, failed } = await run(async () => new Response('nope', { status }));
    assert.equal(result, 'failed');
    assert.equal(failed, 1);
  }
});

test('a request that cannot be sent fails the attempt', async () => {
  const { result, failed } = await run(async () => { throw new TypeError('fetch failed'); });
  assert.equal(result, 'failed');
  assert.equal(failed, 1);
});

test('missing configuration fails the attempt without calling out', async () => {
  const { result, failed, calls } = await run(async () => new Response(null, { status: 202 }), { url: undefined });
  assert.equal(result, 'failed');
  assert.equal(failed, 1);
  assert.equal(calls.length, 0);
});

test('no answer before the timeout is left to the worker or the reaper', async () => {
  const hang = (url, init) => new Promise((resolve, reject) => {
    init.signal.addEventListener('abort', () => reject(init.signal.reason));
  });
  const { result, failed } = await run(hang, { timeoutMs: 20 });
  assert.equal(result, 'unknown');
  assert.equal(failed, 0);
});
