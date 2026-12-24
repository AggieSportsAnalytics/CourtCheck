import type { SupabaseClient } from '@supabase/supabase-js';

// Every file a recording owns lives under "<recording id>/": the upload in
// raw-videos, and the results in results, at the top level for runs before
// 2026-12-24 and under runs/<processing attempt id>/ since then
// (backend/pipeline/artifacts.py). Deleting a recording deletes the folder.
const BUCKETS = ['raw-videos', 'results'] as const;
const PAGE = 100;
const MAX_DEPTH = 3; // <id>/runs/<attempt id>/<file>
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

type StorageClient = Pick<SupabaseClient, 'storage'>;

/** Keys of every file under `folder`, descending into sub-folders. */
export async function listFolderFiles(
  client: StorageClient,
  bucket: string,
  folder: string,
  depth: number = MAX_DEPTH,
): Promise<string[]> {
  const files: string[] = [];
  for (let offset = 0; ; offset += PAGE) {
    const { data, error } = await client.storage.from(bucket).list(folder, { limit: PAGE, offset });
    if (error) throw error;
    for (const entry of data ?? []) {
      const key = `${folder}/${entry.name}`;
      if (entry.id) files.push(key);
      else if (depth > 1) files.push(...(await listFolderFiles(client, bucket, key, depth - 1)));
    }
    if (!data || data.length < PAGE) return files;
  }
}

/**
 * Remove every Storage file of the given recordings. Call it after their rows
 * are deleted; failures are logged, not thrown, because the database (the
 * source of truth) is already consistent and `cleanup_storage --safe` sweeps
 * leftovers.
 */
export async function removeRecordingFiles(client: StorageClient, recordingIds: string[]): Promise<void> {
  for (const id of recordingIds) {
    if (!UUID_RE.test(id)) {
      console.error('Storage cleanup skipped: not a recording id', id);
      continue;
    }
    for (const bucket of BUCKETS) {
      try {
        const keys = await listFolderFiles(client, bucket, id);
        for (let i = 0; i < keys.length; i += PAGE) {
          const { error } = await client.storage.from(bucket).remove(keys.slice(i, i + PAGE));
          if (error) console.error(`Storage cleanup error (${bucket})`, error);
        }
      } catch (error) {
        console.error(`Storage cleanup error (${bucket})`, error);
      }
    }
  }
}
