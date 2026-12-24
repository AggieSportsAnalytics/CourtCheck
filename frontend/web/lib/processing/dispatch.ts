// Queue a claimed processing attempt on the Modal webhook (backend/app.py,
// process_video). The webhook answers 202 once the GPU job is queued.
//
//   queued   202 (or another 2xx)
//   failed   an error status, or the request could not be sent: the job was not
//            queued, so the attempt is failed at once and the coach can press
//            Reprocess instead of waiting for the stale-run reaper
//   unknown  no answer before the timeout: the job may be running (a webhook
//            deployed before 2026-12-24 answers only when the run ends), so the
//            attempt is left alone; its worker either reports progress or the
//            reaper fails it after 20 minutes of silence

export const DISPATCH_TIMEOUT_MS = 25_000;

export type DispatchJob = { match_id: string; file_key: string; attempt_id: string };
export type DispatchOutcome = 'queued' | 'failed' | 'unknown';

type Logger = Pick<Console, 'info' | 'warn' | 'error'>;

export async function dispatchProcessing(
  job: DispatchJob,
  options: {
    url: string | undefined;
    secret: string | undefined;
    failAttempt: () => Promise<void>;
    fetchImpl?: typeof fetch;
    timeoutMs?: number;
    log?: Logger;
  },
): Promise<DispatchOutcome> {
  const { url, secret, failAttempt, fetchImpl = fetch, timeoutMs = DISPATCH_TIMEOUT_MS, log = console } = options;
  const ids = { match_id: job.match_id, attempt_id: job.attempt_id };
  try {
    if (!url || !secret) throw new Error('MODAL_FUNCTION_URL or MODAL_WEBHOOK_SECRET is not set');
    const res = await fetchImpl(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${secret}` },
      body: JSON.stringify(job),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!res.ok) throw new Error(`webhook answered ${res.status}`);
    const body = (await res.json().catch(() => null)) as { call_id?: string } | null;
    log.info('Processing queued', { ...ids, status: res.status, call_id: body?.call_id ?? null });
    return 'queued';
  } catch (err) {
    if (err instanceof Error && err.name === 'TimeoutError') {
      log.warn('Processing dispatch unconfirmed after timeout; leaving the attempt to its worker or the reaper', ids);
      return 'unknown';
    }
    log.error('Processing dispatch failed', { ...ids, error: err instanceof Error ? err.message : String(err) });
    await failAttempt();
    return 'failed';
  }
}
