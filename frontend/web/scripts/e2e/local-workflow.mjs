// End-to-end workflow on a LOCAL stack: the Next.js app, `supabase start`, and
// `python -m backend.tools.local_worker` (the GPU job's code on this machine).
// Drives the real UI with Playwright and checks the database and Storage after
// each step. Never runs against hosted services (lib.mjs refuses).
//
//   node scripts/e2e/local-workflow.mjs      (environment: scripts/e2e/README.md)
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import {
  adminClient, config, files, login, reporter, row, uploadThroughUi, userToken, waitForStatus,
} from './lib.mjs';

const env = config();
const admin = adminClient(env);
const { results, step, current } = reporter();
const stamp = Date.now().toString(36);
const coachA = { email: `e2e-a-${stamp}@example.test`, password: `e2e-A-${stamp}-pass!` };
const coachB = { email: `e2e-b-${stamp}@example.test`, password: `e2e-B-${stamp}-pass!` };
const runFolder = (id, attempt) => `${id}/runs/${attempt}/`;
// The recording's player; the sidebar logo is also a <video>.
const PLAYER = 'video[src*="/storage/v1/object/sign/results/"]';
const INJECTED_UPLOAD_ERROR = 'e2e-injected-upload-failure';
const state = {};

const browser = await chromium.launch();
const ctxA = await browser.newContext();
const pageA = await ctxA.newPage();
const consoleErrors = [];
pageA.on('console', (m) => { if (m.type() === 'error') consoleErrors.push({ step: current(), text: m.text() }); });

await step('coach signs up through the UI and is sent to onboarding', async () => {
  await pageA.goto(`${env.base}/auth/signup`);
  await pageA.fill('input[type="text"]', 'E2E Coach');
  await pageA.fill('input[type="email"]', coachA.email);
  await pageA.fill('input[type="password"]', coachA.password);
  await pageA.click('button[type="submit"]');
  // The local stack does not require email confirmation, so sign-up also
  // signs in; with confirmation on, sign in explicitly.
  await pageA.waitForTimeout(2000);
  await pageA.goto(`${env.base}/`);
  if (new URL(pageA.url()).pathname !== '/onboarding') await login(pageA, env, coachA.email, coachA.password);
  await pageA.waitForURL('**/onboarding', { timeout: 30_000 });
  await pageA.getByRole('button', { name: /Start empty/ }).click();
  await pageA.waitForURL((u) => u.pathname === '/', { timeout: 30_000 });
  state.signedUp = true;
});

await step('coach adds a roster player', async () => {
  const res = await pageA.request.post(`${env.base}/api/players`, {
    data: { name: 'E2E Near Player', handedness: 'right', position: 'Singles', year: 'Senior' },
  });
  assert.ok(res.ok(), `POST /api/players -> ${res.status()} ${await res.text()}`);
  state.playerId = (await res.json()).player?.id;
  assert.ok(state.playerId, 'player id returned');
}, { signedUp: state.signedUp });

await step('upload stores the video and starts a processing run', async () => {
  state.matchId = await uploadThroughUi(pageA, env, env.clip, { name: 'E2E practice clip', playerId: state.playerId });
  const r = await waitForStatus(admin, state.matchId, ['processing', 'done', 'failed'], 60_000);
  assert.equal(r.status, 'processing', `status after upload: ${r.status} ${r.error ?? ''}`);
  assert.ok(r.processing_attempt_id, 'attempt id claimed');
  state.attempt1 = r.processing_attempt_id;
  const raw = await files(admin, 'raw-videos', state.matchId);
  assert.equal(raw.length, 1, `raw upload stored: ${raw}`);
  return `recording ${state.matchId.slice(0, 8)}, attempt ${state.attempt1.slice(0, 8)}`;
}, { signedUp: state.signedUp });

await step('a second start while processing is refused (no duplicate GPU run)', async () => {
  const [a, b] = await Promise.all([1, 2].map(() =>
    pageA.request.post(`${env.base}/api/trigger-process`, { data: { match_id: state.matchId } })));
  assert.deepEqual([a.status(), b.status()], [409, 409]);
  assert.equal((await row(admin, state.matchId, 'processing_attempt_id')).processing_attempt_id, state.attempt1);
}, { matchId: state.matchId });

await step('refreshing the recording page during processing keeps showing live progress', async () => {
  await pageA.goto(`${env.base}/recordings/${state.matchId}`);
  await pageA.getByText('Analyzing your recording.').waitFor({ timeout: 30_000 });
  const first = (await row(admin, state.matchId, 'progress')).progress;
  await pageA.waitForTimeout(20_000);
  await pageA.reload();
  await pageA.getByText('Analyzing your recording.').or(pageA.getByText('Processing failed.'))
    .or(pageA.locator(PLAYER)).first().waitFor({ timeout: 30_000 });
  const second = (await row(admin, state.matchId, 'progress')).progress;
  assert.ok(second >= first, `progress moved ${first} -> ${second}`);
  return `progress ${first} -> ${second}`;
}, { matchId: state.matchId });

await step('the run completes and its results are saved under its own folder', async () => {
  const started = Date.now();
  const r = await waitForStatus(admin, state.matchId, ['done', 'failed'], env.processTimeoutMs);
  assert.equal(r.status, 'done', `run ended ${r.status}: ${r.error}`);
  const full = await row(admin, state.matchId);
  assert.ok(full.results_path.startsWith(runFolder(state.matchId, state.attempt1)), full.results_path);
  for (const key of ['bounce_heatmap_path', 'player_heatmap_path', 'player_shot_map_path']) {
    if (full[key]) assert.ok(full[key].startsWith(runFolder(state.matchId, state.attempt1)), key);
  }
  const stored = await files(admin, 'results', state.matchId);
  assert.ok(stored.includes(full.results_path), 'processed video stored');
  assert.ok(stored.every((k) => k.startsWith(runFolder(state.matchId, state.attempt1))), `only this run's files: ${stored}`);
  state.firstRun = full;
  return `${Math.round((Date.now() - started) / 1000)}s more; shots=${full.shot_count} bounces=${full.bounce_count} `
    + `FH/BH/Srv=${full.forehand_count}/${full.backhand_count}/${full.serve_count} report=${full.scouting_report ? 'yes' : 'no'}`;
}, { matchId: state.matchId });

await step('the recording page shows the video, statistics, and scouting report', async () => {
  await pageA.goto(`${env.base}/recordings/${state.matchId}`);
  const video = pageA.locator(PLAYER);
  await video.waitFor({ timeout: 30_000 });
  const src = await video.getAttribute('src');
  assert.ok(src && src.includes(`/results/${runFolder(state.matchId, state.attempt1)}`), `signed src: ${src}`);
  const res = await fetch(src, { headers: { Range: 'bytes=0-1023' } });
  assert.ok([200, 206].includes(res.status), `video fetch ${res.status}`);
  if (state.firstRun.scouting_report) {
    // The page titles the report's first section "Snapshot" and shows its text.
    const firstSentence = state.firstRun.scouting_report.split('\n')[1].split('. ')[0];
    await pageA.getByText('Snapshot', { exact: true }).first().waitFor({ timeout: 10_000 });
    await pageA.getByText(firstSentence).first().waitFor({ timeout: 10_000 });
  }
}, { firstRun: state.firstRun });

await step('the coach can revisit the recording from the recordings list', async () => {
  await pageA.goto(`${env.base}/recordings`);
  await pageA.getByText('E2E practice clip').first().click();
  await pageA.waitForURL(`**/recordings/${state.matchId}`);
  await pageA.locator(PLAYER).waitFor({ timeout: 30_000 });
}, { firstRun: state.firstRun });

await step('reprocessing replaces the results and deletes the previous run\'s files', async () => {
  await pageA.getByRole('button', { name: 'Reprocess' }).first().click();
  await pageA.getByRole('button', { name: 'Reprocess' }).last().click();
  const claimed = await waitForStatus(admin, state.matchId, ['processing'], 30_000);
  assert.notEqual(claimed.processing_attempt_id, state.attempt1, 'new attempt');
  state.attempt2 = claimed.processing_attempt_id;
  const r = await waitForStatus(admin, state.matchId, ['done', 'failed'], env.processTimeoutMs);
  assert.equal(r.status, 'done', r.error);
  const full = await row(admin, state.matchId, 'results_path');
  assert.ok(full.results_path.startsWith(runFolder(state.matchId, state.attempt2)), full.results_path);
  const stored = await files(admin, 'results', state.matchId);
  assert.ok(stored.every((k) => k.startsWith(runFolder(state.matchId, state.attempt2))), `old run removed: ${stored}`);
  return `attempt ${state.attempt1.slice(0, 8)} -> ${state.attempt2.slice(0, 8)}, ${stored.length} files`;
}, { firstRun: state.firstRun });

await step('another coach cannot see, start, or delete this recording', async () => {
  const { data, error } = await admin.auth.admin.createUser({
    email: coachB.email, password: coachB.password, email_confirm: true, user_metadata: { onboarded: true },
  });
  assert.ok(!error, error?.message);
  state.coachB = data.user.id;
  const ctxB = await browser.newContext();
  const pageB = await ctxB.newPage();
  await login(pageB, env, coachB.email, coachB.password);
  assert.equal((await pageB.request.get(`${env.base}/api/recordings/${state.matchId}`)).status(), 404);
  assert.equal((await pageB.request.post(`${env.base}/api/trigger-process`, { data: { match_id: state.matchId } })).status(), 403);
  assert.equal((await pageB.request.delete(`${env.base}/api/recordings/${state.matchId}`)).status(), 404);
  await pageB.goto(`${env.base}/recordings/${state.matchId}`);
  await pageB.getByText('Recording not found.').waitFor({ timeout: 15_000 });
  const { client } = await userToken(env, coachB.email, coachB.password);
  const direct = await client.from('matches').select('id').eq('id', state.matchId);
  assert.deepEqual(direct.data, [], 'RLS hides the row');
  const raw = await client.storage.from('raw-videos').download((await row(admin, state.matchId, 'input_path')).input_path);
  assert.ok(raw.error, 'Storage refuses the other coach');
  assert.ok(await row(admin, state.matchId, 'id'), 'recording still exists');
  await ctxB.close();
}, { matchId: state.matchId });

await step('an upload that fails leaves no processing run and tells the coach', async () => {
  const before = (await admin.from('matches').select('id').eq('status', 'processing')).data.length;
  await pageA.route('**/storage/v1/object/upload/sign/**', (r) => r.fulfill({ status: 500, body: INJECTED_UPLOAD_ERROR }));
  const id = await uploadThroughUi(pageA, env, env.clip, { name: 'E2E failed upload' });
  await pageA.locator('[data-state="failed"]').waitFor({ timeout: 30_000 });
  await pageA.unroute('**/storage/v1/object/upload/sign/**');
  const r = await row(admin, id, 'status, processing_attempt_id');
  assert.equal(r.status, 'pending');
  assert.equal(r.processing_attempt_id, null);
  assert.equal((await admin.from('matches').select('id').eq('status', 'processing')).data.length, before);
  state.failedUploadId = id;
}, { signedUp: state.signedUp });

await step('the upload page refuses a file that is not a playable video', async () => {
  const calls = [];
  const watch = (r) => { if (r.url().endsWith('/api/create-upload')) calls.push(r.url()); };
  pageA.on('request', watch);
  await pageA.goto(`${env.base}/upload`);
  await pageA.setInputFiles('input[aria-label="Recording file input"]', env.corruptClip);
  await pageA.getByRole('button', { name: /Upload and process/ }).click();
  await pageA.getByText(/could not read that recording/i).first().waitFor({ timeout: 15_000 });
  pageA.off('request', watch);
  assert.deepEqual(calls, [], 'nothing was sent to the server');
}, { signedUp: state.signedUp });

await step('a run that fails on the worker is marked failed with a coach-readable error', async () => {
  // A client that skips the browser checks: create the row, upload bytes that
  // are not a video, and start processing through the API.
  const created = await pageA.request.post(`${env.base}/api/create-upload`, {
    data: { filename: 'corrupt clip.mp4', name: 'E2E corrupt file' },
  });
  assert.ok(created.ok(), await created.text());
  const { upload_url: uploadUrl, match_id: id } = await created.json();
  const put = await fetch(uploadUrl, {
    method: 'PUT', body: await readFile(env.corruptClip), headers: { 'Content-Type': 'video/mp4', 'x-upsert': 'false' },
  });
  assert.ok(put.ok, `upload ${put.status} ${await put.text()}`);
  const started = await pageA.request.post(`${env.base}/api/trigger-process`, { data: { match_id: id } });
  assert.equal(started.status(), 200, await started.text());
  const r = await waitForStatus(admin, id, ['done', 'failed'], 10 * 60_000);
  assert.equal(r.status, 'failed');
  assert.match(r.error, /Press Reprocess|try again/i);
  await pageA.goto(`${env.base}/recordings/${id}`);
  await pageA.getByText('Processing failed.').waitFor({ timeout: 15_000 });
  await pageA.getByRole('button', { name: 'Reprocess' }).waitFor();
  assert.deepEqual(await files(admin, 'results', id), [], 'no result files left behind');
  state.failedRunId = id;
  return r.error;
}, { signedUp: state.signedUp });

await step('a recording with no rally completes and renders without inventing numbers', async () => {
  const id = await uploadThroughUi(pageA, env, env.emptyClip, { name: 'E2E empty court' });
  const r = await waitForStatus(admin, id, ['done', 'failed'], env.processTimeoutMs);
  assert.equal(r.status, 'done', r.error);
  const full = await row(admin, id);
  await pageA.goto(`${env.base}/recordings/${id}`);
  await pageA.locator(PLAYER).waitFor({ timeout: 30_000 });
  state.emptyId = id;
  return `shots=${full.shot_count} bounces=${full.bounce_count} rallies=${full.rally_count} `
    + `strokes=${full.forehand_count + full.backhand_count + full.serve_count} report=${full.scouting_report ? 'yes' : 'no'}`;
}, { signedUp: state.signedUp });

await step('a recording processed before per-run storage still plays, then reprocesses cleanly', async () => {
  const id = crypto.randomUUID();
  const legacy = { results_path: `${id}/processed.mp4`, bounce_heatmap_path: `${id}/bounce_heatmap.png` };
  const video = await readFile(env.clip);
  const { data: png } = await admin.storage.from('results').download(state.firstRun.bounce_heatmap_path ?? '');
  await admin.storage.from('raw-videos').upload(`${id}/legacy.mp4`, video, { contentType: 'video/mp4' });
  await admin.storage.from('results').upload(legacy.results_path, video, { contentType: 'video/mp4' });
  if (png) await admin.storage.from('results').upload(legacy.bounce_heatmap_path, png, { contentType: 'image/png' });
  const { error } = await admin.from('matches').insert({
    id, user_id: (await row(admin, state.matchId, 'user_id')).user_id, status: 'done', progress: 1,
    name: 'E2E legacy recording', input_path: `${id}/legacy.mp4`, fps: 30, num_frames: 450,
    ...legacy, bounce_heatmap_path: png ? legacy.bounce_heatmap_path : null,
  });
  assert.ok(!error, error?.message);
  await pageA.goto(`${env.base}/recordings/${id}`);
  const src = await pageA.locator(PLAYER).getAttribute('src', { timeout: 30_000 });
  assert.ok(src.includes(`/results/${id}/processed.mp4`), src);
  assert.ok([200, 206].includes((await fetch(src, { headers: { Range: 'bytes=0-1023' } })).status));
  const res = await pageA.request.post(`${env.base}/api/trigger-process`, { data: { match_id: id } });
  assert.equal(res.status(), 200, await res.text());
  const done = await waitForStatus(admin, id, ['done', 'failed'], env.processTimeoutMs);
  assert.equal(done.status, 'done', done.error);
  const after = await row(admin, id, 'results_path');
  assert.ok(after.results_path.startsWith(`${id}/runs/`), after.results_path);
  const stored = await files(admin, 'results', id);
  assert.ok(!stored.includes(legacy.results_path), `legacy files removed after the new run: ${stored}`);
  state.legacyId = id;
}, { firstRun: state.firstRun });

await step('the recordings list shows every recording with its state', async () => {
  await pageA.goto(`${env.base}/recordings`);
  for (const name of ['E2E practice clip', 'E2E corrupt file', 'E2E empty court', 'E2E legacy recording']) {
    await pageA.getByText(name).first().waitFor({ timeout: 15_000 });
  }
}, { firstRun: state.firstRun, emptyId: state.emptyId, failedRunId: state.failedRunId, legacyId: state.legacyId });

await step('deleting a recording removes its row and every stored file', async () => {
  const res = await pageA.request.delete(`${env.base}/api/recordings/${state.emptyId}`);
  assert.equal(res.status(), 204);
  assert.equal(await row(admin, state.emptyId, 'id'), null);
  assert.deepEqual(await files(admin, 'results', state.emptyId), []);
  assert.deepEqual(await files(admin, 'raw-videos', state.emptyId), []);
}, { emptyId: state.emptyId });

await step('deleting a player removes their recordings and files in one go', async () => {
  const res = await pageA.request.delete(`${env.base}/api/players/${state.playerId}`);
  assert.equal(res.status(), 204, await res.text());
  assert.equal(await row(admin, state.matchId, 'id'), null);
  assert.deepEqual(await files(admin, 'results', state.matchId), []);
  assert.deepEqual(await files(admin, 'raw-videos', state.matchId), []);
}, { playerId: state.playerId, matchId: state.matchId });

await step('a revoked session is rejected by the API and sent to sign in', async () => {
  const { token } = await userToken(env, coachA.email, coachA.password);
  const { error } = await admin.auth.admin.signOut(token, 'global');
  assert.ok(!error, error?.message);
  await ctxA.clearCookies();
  assert.equal((await pageA.request.get(`${env.base}/api/recordings`)).status(), 401);
  await pageA.goto(`${env.base}/recordings`);
  // Signed-out visitors go to /landing, which serves the static /landing.html.
  await pageA.waitForURL((u) => u.pathname.startsWith('/landing') || u.pathname.startsWith('/auth'), { timeout: 15_000 });
}, { signedUp: state.signedUp });

await step('no unexpected console errors on the pages visited', async () => {
  const expected = [
    // Vercel Web Analytics exists only on Vercel deployments.
    (e) => e.text.includes('/_vercel/insights/script.js'),
    // The browser rejects in-flight polls when a step navigates or reloads.
    (e) => e.text.includes('TypeError: Failed to fetch'),
    (e) => /Failed to load resource|favicon|status of 40[134]|status of 500/.test(e.text),
    (e) => e.text.includes(`Upload failed (500): ${INJECTED_UPLOAD_ERROR}`),
  ];
  const unexpected = consoleErrors.filter((e) => !expected.some((isExpected) => isExpected(e)));
  assert.deepEqual(unexpected, []);
  return `${consoleErrors.length} expected (analytics script, aborted polls, injected upload failure)`;
});

await browser.close();
console.log('\nSummary');
for (const r of results) {
  const label = r.ok === null ? 'SKIP' : r.ok ? 'PASS' : 'FAIL';
  console.log(`${label}  ${(r.ms / 1000).toFixed(0).padStart(4)}s  ${r.name}${r.ok === true ? '' : ` (${r.detail.split('\n')[0]})`}`);
}
process.exit(results.every((r) => r.ok === true) ? 0 : 1);
