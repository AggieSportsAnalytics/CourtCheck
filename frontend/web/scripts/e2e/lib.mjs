// Shared helpers for the local end-to-end workflow (scripts/e2e/local-workflow.mjs).
import { createClient } from '@supabase/supabase-js';

const LOCAL = new Set(['127.0.0.1', 'localhost']);

export function config() {
  const env = {
    base: process.env.E2E_BASE ?? 'http://localhost:3000',
    api: process.env.E2E_SUPABASE_URL ?? 'http://127.0.0.1:54321',
    anon: process.env.E2E_SUPABASE_ANON_KEY,
    service: process.env.E2E_SUPABASE_SERVICE_ROLE_KEY,
    clip: process.env.E2E_CLIP,
    emptyClip: process.env.E2E_EMPTY_CLIP,
    corruptClip: process.env.E2E_CORRUPT_CLIP,
    processTimeoutMs: Number(process.env.E2E_PROCESS_TIMEOUT_MS ?? 25 * 60_000),
  };
  for (const [name, url] of [['E2E_BASE', env.base], ['E2E_SUPABASE_URL', env.api]]) {
    if (!LOCAL.has(new URL(url).hostname)) {
      throw new Error(`${name} must be a local address; this suite never runs against hosted services.`);
    }
  }
  for (const key of ['anon', 'service', 'clip', 'emptyClip', 'corruptClip']) {
    if (!env[key]) throw new Error(`Missing ${key} (see scripts/e2e/README.md).`);
  }
  return env;
}

export function adminClient(env) {
  return createClient(env.api, env.service, { auth: { persistSession: false, autoRefreshToken: false } });
}

export async function userToken(env, email, password) {
  const client = createClient(env.api, env.anon, { auth: { persistSession: false, autoRefreshToken: false } });
  const { data, error } = await client.auth.signInWithPassword({ email, password });
  if (error) throw error;
  return { client, token: data.session.access_token, userId: data.user.id };
}

export async function row(admin, id, columns = '*') {
  const { data, error } = await admin.from('matches').select(columns).eq('id', id).maybeSingle();
  if (error) throw error;
  return data;
}

export async function waitForStatus(admin, id, statuses, timeoutMs, onTick) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const r = await row(admin, id, 'status, progress, processing_stage, error, processing_attempt_id');
    if (onTick) onTick(r);
    if (r && statuses.includes(r.status)) return r;
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${statuses} (last: ${JSON.stringify(r)})`);
    await new Promise((resolve) => setTimeout(resolve, 3000));
  }
}

export async function files(admin, bucket, folder, depth = 3) {
  const out = [];
  const { data, error } = await admin.storage.from(bucket).list(folder, { limit: 1000 });
  if (error) throw error;
  for (const entry of data ?? []) {
    const key = `${folder}/${entry.name}`;
    if (entry.id) out.push(key);
    else if (depth > 1) out.push(...(await files(admin, bucket, key, depth - 1)));
  }
  return out;
}

export async function login(page, env, email, password) {
  await page.goto(`${env.base}/auth/login`);
  await page.fill('input[type="email"]', email);
  await page.fill('input[type="password"]', password);
  await page.click('button[type="submit"]');
  await page.waitForURL((url) => !url.pathname.startsWith('/auth'), { timeout: 30_000 });
}

export async function uploadThroughUi(page, env, filePath, { name, playerId } = {}) {
  await page.goto(`${env.base}/upload`);
  await page.setInputFiles('input[aria-label="Recording file input"]', filePath);
  if (playerId) await page.selectOption('#player', playerId);
  if (name) await page.fill('input[placeholder^="e.g."]', name);
  const created = page.waitForResponse((r) => r.url().endsWith('/api/create-upload'));
  await page.getByRole('button', { name: /Upload and process/ }).click();
  const body = await (await created).json();
  return body.match_id;
}

export function reporter() {
  const results = [];
  let current = null;
  return {
    results,
    // Name of the step in progress, so events can be attributed to it.
    current: () => current,
    // `needs` names earlier results this step depends on; when one is missing
    // the step is reported as skipped instead of failing for an unrelated reason.
    async step(name, fn, needs = {}) {
      const missing = Object.entries(needs).filter(([, value]) => !value).map(([key]) => key);
      if (missing.length) {
        results.push({ name, ok: null, detail: `needs ${missing.join(', ')}`, ms: 0 });
        console.log(`SKIP ${name} - needs ${missing.join(', ')}`);
        return;
      }
      const started = Date.now();
      current = name;
      try {
        const detail = await fn();
        results.push({ name, ok: true, detail: detail ?? '', ms: Date.now() - started });
        console.log(`PASS ${name}${detail ? ` - ${detail}` : ''}`);
      } catch (err) {
        results.push({ name, ok: false, detail: err?.message ?? String(err), ms: Date.now() - started });
        console.log(`FAIL ${name} - ${err?.stack ?? err}`);
      } finally {
        current = null;
      }
    },
  };
}
