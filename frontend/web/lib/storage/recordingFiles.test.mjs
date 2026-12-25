// Run with `npm test` (node --test). Deleting a recording must remove every
// file it owns, including the per-run result folders, and nothing else.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { removeRecordingFiles } from './recordingFiles.ts';

const REC = '11111111-1111-4111-8111-111111111111';
const OTHER = '22222222-2222-4222-8222-222222222222';

function fakeClient(objects, { failList } = {}) {
  const store = Object.fromEntries(Object.entries(objects).map(([b, keys]) => [b, new Set(keys)]));
  const calls = { list: 0 };
  const client = {
    storage: {
      from(bucket) {
        const keys = store[bucket] ?? new Set();
        return {
          async list(folder, { limit, offset }) {
            calls.list += 1;
            if (failList === bucket) return { data: null, error: new Error('storage down') };
            const prefix = `${folder}/`;
            const names = [...new Set([...keys].filter((k) => k.startsWith(prefix))
              .map((k) => k.slice(prefix.length).split('/')[0]))].sort();
            const page = names.slice(offset, offset + limit).map((name) => ({
              name,
              id: [...keys].some((k) => k.startsWith(`${prefix}${name}/`)) ? null : `id-${name}`,
            }));
            return { data: page, error: null };
          },
          async remove(paths) {
            paths.forEach((p) => keys.delete(p));
            return { data: paths, error: null };
          },
        };
      },
    },
  };
  return { client, store, calls };
}

test('removes the upload, legacy results, and every run folder of the recording', async () => {
  const runFiles = Array.from({ length: 150 }, (_, i) => `${REC}/runs/attempt-${i}/processed.mp4`);
  const { client, store } = fakeClient({
    'raw-videos': [`${REC}/match.mp4`, `${OTHER}/match.mp4`],
    results: [`${REC}/processed.mp4`, `${REC}/bounce_heatmap.png`, `${REC}/runs/a/player_heatmap.png`,
      ...runFiles, `${OTHER}/runs/a/processed.mp4`],
  });
  await removeRecordingFiles(client, [REC]);
  assert.deepEqual([...store['raw-videos']], [`${OTHER}/match.mp4`]);
  assert.deepEqual([...store.results], [`${OTHER}/runs/a/processed.mp4`]);
});

test('a listing error in one bucket is logged and the other bucket is still cleaned', async () => {
  const { client, store } = fakeClient(
    { 'raw-videos': [`${REC}/match.mp4`], results: [`${REC}/runs/a/processed.mp4`] },
    { failList: 'raw-videos' },
  );
  const errors = [];
  const original = console.error;
  console.error = (...args) => errors.push(args);
  try {
    await removeRecordingFiles(client, [REC]);
  } finally {
    console.error = original;
  }
  assert.equal(store.results.size, 0);
  assert.equal(errors.length, 1);
});

test('never lists or deletes anything for a value that is not a recording id', async () => {
  const { client, store, calls } = fakeClient({ results: [`${REC}/processed.mp4`] });
  const original = console.error;
  console.error = () => {};
  try {
    await removeRecordingFiles(client, ['', '..', `${REC}/..`]);
  } finally {
    console.error = original;
  }
  assert.equal(calls.list, 0);
  assert.equal(store.results.size, 1);
});
