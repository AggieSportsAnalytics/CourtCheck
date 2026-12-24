// app/api/trigger-process/route.ts
//
// Two entry paths:
//   1. First-time processing — called by useVideoUpload after the signed-upload
//      PUT lands. Body includes match_id; input_path supplies the storage key.
//   2. Reprocess — called from the recording detail page Reprocess button. Body
//      includes match_id; the server derives the key from match.input_path and
//      verifies the raw video still exists in storage before kicking off.
//      Useful after a pipeline algorithm change (e.g. bounce SoT refactor) when
//      a coach wants to rerun without re-uploading the source.

import { createServerClient } from '@supabase/ssr';
import { cookies } from 'next/headers';
import { after } from 'next/server';
import { supabaseAdmin } from '@/lib/supabase/server';
import { checkRateLimit, clientIp, rateLimitResponse } from '@/lib/ratelimit';

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const START_FAILED = 'We could not start processing. Press Reprocess to try again.';

export async function POST(req: Request) {
  try {
    // Check authentication
    const cookieStore = await cookies();
    const supabase = createServerClient(
      process.env.NEXT_PUBLIC_SUPABASE_URL!,
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!,
      {
        cookies: {
          getAll() {
            return cookieStore.getAll();
          },
          setAll(cookiesToSet) {
            cookiesToSet.forEach(({ name, value, options }) =>
              cookieStore.set(name, value, options)
            );
          },
        },
      }
    );

    const { data: { user } } = await supabase.auth.getUser();

    if (!user) {
      return Response.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const body = await req.json().catch(() => ({}));
    const { match_id } = body;
    if (typeof match_id !== 'string' || !UUID_RE.test(match_id)) {
      return Response.json({ error: 'Missing match_id' }, { status: 400 });
    }

    // Fetch ownership + input_path. Never trust a client-supplied storage key.
    const { data: match, error: matchError } = await supabaseAdmin
      .from('matches')
      .select('user_id, input_path, status')
      .eq('id', match_id)
      .single();

    if (matchError || !match || match.user_id !== user.id) {
      return Response.json({ error: 'Forbidden' }, { status: 403 });
    }

    const file_key = match.input_path;
    if (!file_key) {
      return Response.json(
        { error: 'The original upload is no longer available. Upload the recording again to reprocess.' },
        { status: 409 },
      );
    }

    if (match.status === 'processing') {
      return Response.json(
        { error: 'Already processing. Wait for the current run to finish.' },
        { status: 409 },
      );
    }

    // Verify the raw video still exists in storage. Raws are swept after a
    // retention window, so a reprocess on a long-finished match will hit this —
    // give the user a clear error rather than a silent Modal failure later.
    if (match.status === 'done' || match.status === 'failed') {
      const lastSlash = (file_key as string).lastIndexOf('/');
      const dir = lastSlash > 0 ? (file_key as string).slice(0, lastSlash) : '';
      const name = lastSlash >= 0 ? (file_key as string).slice(lastSlash + 1) : (file_key as string);
      const { data: listing, error: listErr } = await supabaseAdmin.storage
        .from('raw-videos')
        .list(dir, { search: name, limit: 1 });
      const exists = !listErr && Array.isArray(listing) && listing.some((f) => f.name === name);
      if (!exists) {
        return Response.json(
          { error: 'The original upload is no longer available. Upload the video again to reprocess.' },
          { status: 409 },
        );
      }
    }

    // Every start (first run or reprocess) launches a GPU job; 20 per user per hour.
    const rl = await checkRateLimit({
      userId: user.id,
      ip: clientIp(req),
      bucket: 'trigger-process',
      limit: 20,
      windowSec: 3600,
    });
    if (!rl.ok) return rateLimitResponse(rl.retryAfterSec);

    // Atomically move the row to `processing` under a new attempt id. Concurrent
    // requests (double click, two tabs) serialize on the row and only one gets
    // an attempt, so a recording can never have two GPU runs. The worker writes
    // only as this attempt; a stale run can no longer overwrite a newer one.
    const { data: claimed, error: claimError } = await supabaseAdmin.rpc('claim_match_processing', {
      p_match_id: match_id,
      p_user_id: user.id,
    });
    if (claimError) {
      console.error('trigger-process claim failed', claimError);
      return Response.json({ error: START_FAILED }, { status: 500 });
    }
    const attempt_id = (claimed as { attempt_id: string }[] | null)?.[0]?.attempt_id;
    if (!attempt_id) {
      return Response.json(
        { error: 'Already processing. Wait for the current run to finish.' },
        { status: 409 },
      );
    }

    // Modal holds the connection for the entire pipeline. Keep the dispatch
    // alive after the response, but treat our probe timeout as expected.
    const TRIGGER_PROBE_MS = 8000;
    after(async () => {
      const probe = new AbortController();
      const probeTimer = setTimeout(() => probe.abort(), TRIGGER_PROBE_MS);
      try {
        const res = await fetch(process.env.MODAL_FUNCTION_URL!, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${process.env.MODAL_WEBHOOK_SECRET}`,
          },
          body: JSON.stringify({ file_key, match_id, attempt_id }),
          signal: probe.signal,
        });
        if (!res.ok) throw new Error(`Modal rejected trigger (${res.status})`);
      } catch (err) {
        if (probe.signal.aborted) return;
        console.error('Modal dispatch failed', err);
        // Only fails this attempt, and only if its worker never reported in.
        const { error: updateError } = await supabaseAdmin.rpc('fail_match_processing', {
          p_match_id: match_id,
          p_attempt_id: attempt_id,
          p_error: START_FAILED,
          p_only_if_unstarted: true,
        });
        if (updateError) console.error('Modal failure status update failed', updateError);
      } finally {
        clearTimeout(probeTimer);
      }
    });

    return Response.json({ status: 'ok' });
  } catch (e) {
    console.error(e);
    return Response.json({ error: 'Internal server error' }, { status: 500 });
  }
}
