# Supabase: schema, migrations, and database tests

CourtCheck's database is a hosted Supabase project (Postgres + Auth + Storage).
Everything the application relies on is defined in `migrations/`; the remote
project must not be changed by hand.

```
supabase/
  migrations/   ordered, idempotent SQL; the schema's source of truth
  rollback/     exact reversal of the 2026-12-23 migrations
  tests/        disposable-Postgres test suite and a production-copy rehearsal
```

## Schema at a glance

| Table | Purpose | Access |
|---|---|---|
| `matches` | One row per uploaded recording: its processing state, results, and coach notes | Service role only for writes; owners may `SELECT` their own rows |
| `players` | Coach rosters (`user_id`) and the read-only template roster (`user_id IS NULL`) | RLS: read templates + own, write own |
| `rate_limit_events` | Sliding-window API rate limiting | Service role only; pruned after 24 h |
| `audit_log` | Row history for `matches` and `players` (progress ticks excluded) | Service role only |
| `swing_labels` | Stroke-annotation tool data | Service role only |

Storage buckets: `raw-videos` (private, 2 GiB, video MIME types), `results`
(private, 500 MiB), `assets` (public brand files), `swing-clips` (private).
Every `matches` artifact path must start with the row's own id
(`<match id>/...`); a CHECK constraint enforces it.

Each processing run writes its results only to its own folder,
`results/<match id>/runs/<processing attempt id>/` (`processed.mp4` and the
heatmap PNGs), and `complete_match_processing` rejects result paths outside
the completing attempt's folder, so a run superseded while uploading can never
overwrite or replace the files of the run that took its place. Recordings
completed before 2026-12-24 keep their `<match id>/<file>` keys until they are
reprocessed. A completed run deletes the files of the run it replaced; a failed
or superseded run deletes its own folder; deleting a recording deletes its
whole folder in both buckets; `python -m backend.tools.cleanup_storage --safe`
sweeps anything left behind (see `backend/pipeline/artifacts.py`).

### Processing state machine

```
pending ──claim──▶ processing ──complete──▶ done
   │                  │  ▲                     │
   │                  │  └──────claim──────────┤ (reprocess)
   │                  ├──fail / reap──▶ failed ─┘
   └── 24 h, no upload/claim ──▶ failed
```

Each claim creates a new `processing_attempt_id`. The Modal worker writes only
through `report_match_progress`, `complete_match_processing`, and
`fail_match_processing`, all guarded by that id, so a stale or duplicate run can
never overwrite a newer one. `reap_stale_processing` fails a `processing` row
nothing has written to for 20 minutes (the longest silent pipeline phase is the
15-minute encode budget; Modal kills runs at 30 minutes). These functions are
executable by `service_role` only.

## Migration history

Before 2026-12-23 the migration files were applied by hand in the SQL editor,
had colliding version numbers (three `20260422_*`, five `20260513_*`, three
`20260521_*`), sorted in an order that could not run on an empty database, and
production had drifted from them (`matches.notes` was `text`;
`20260914000000_add_camera_id.sql` had never been applied). The files were
renamed to unique 14-digit versions (content unchanged, except a guard on one
`REVOKE` in `20260520000000_rls_hardening.sql` for databases without Supabase's
`rls_auto_enable()` helper), and `20260401000000_baseline_matches.sql` now
creates the dashboard-made `matches` table and Storage buckets so the chain
builds from an empty database.

| Previous file | Now |
|---|---|
| `20260416_swing_labels.sql` | `20260416000000_swing_labels.sql` |
| `20260422_add_keypoints.sql` / `_add_notes.sql` / `_add_players.sql` | `20260422000000` / `…01` / `…02` |
| `20260423_add_player_shot_map.sql` | `20260423000000_add_player_shot_map.sql` |
| `20260502_add_assigned_to.sql` | `20260502000000_add_assigned_to.sql` |
| `20260513_*` (5 files, alphabetical) | `20260513000000` … `20260513000004` |
| `20260514_add_rallies.sql` | `20260514000000_add_rallies.sql` |
| `20260520_rls_hardening.sql` | `20260520000000_rls_hardening.sql` |
| `20260521_hardening_round2.sql` / `_per_user_players.sql` / `_onboarding.sql` | `20260521000000` / `…01` / `…02` (onboarding now runs after the column it reads) |
| `20260626_add_recording_favorite.sql` | `20260626000000_add_recording_favorite.sql` |
| `20260910_players_cascade_on_user_delete.sql` | `20260910000000_players_cascade_on_user_delete.sql` |
| `20260914_add_camera_id.sql` | `20260914000000_add_camera_id.sql` |

The 2026-12-23 migrations (see `docs/2026-12-23-technical-audit.md`):

| File | What it does |
|---|---|
| `20261223000000_matches_integrity.sql` | Converges `matches` to one definition on any history: missing columns (`camera_id`, `camera_match`, `updated_at`), `notes` → `jsonb` (lossless), status/progress/path CHECKs, NOT NULLs, explicit deletion rules (`player_id` ON DELETE SET NULL; account deletion removes recordings, as it already did players), owner-only RLS, list index, and an audit trigger that ignores progress-only updates. Saves every replaced object to `courtcheck_private.migration_backup`. |
| `20261223000001_processing_attempts.sql` | Attempt columns and the guarded state-transition functions above, plus `delete_player` (player and recordings in one transaction). |
| `20261223000002_maintenance.sql` | `run_courtcheck_maintenance()` (reaper, 24 h pending expiry, rate-limit pruning) scheduled every 15 minutes with `pg_cron`; opt-in `purge_audit_telemetry_noise()`. |
| `20261224000000_processing_run_storage.sql` | `complete_match_processing` accepts only result paths inside the completing attempt's folder (`<match id>/runs/<attempt id>/<file>`), closing the upload race left open on 2026-12-23. Function-only; no data touched. |

## Applying the 2026-12-23 migrations to production

Order matters: **database first, then Vercel, then Modal.** The migrations are
additive, so the currently deployed code keeps working after step 3; the new
code needs the new functions and columns. Vercel builds `main` automatically,
so **do not merge the code to `main` until step 4 passes**; merging first takes
down processing, player deletion, and the recording page until the migrations
are applied.

1. **Check and rehearse** (read-only against production):
   ```bash
   python -m backend.tools.check_schema                        # lists what is missing today
   python supabase/tests/rehearse_on_production_copy.py        # replays the migrations on a local copy
   ```
   The rehearsal on 2026-12-23 kept all 43 recordings byte-identical, validated
   every new constraint against real rows, and rolled back cleanly.
2. **Back up.** Dashboard → Database → Backups (or `pg_dump` with the database
   connection string). Note which backup you would restore.
3. **Apply** in the SQL editor, one file at a time, in this order:
   `20260401000000_baseline_matches.sql` (a no-op on production),
   `20261223000000_matches_integrity.sql`, `20261223000001_processing_attempts.sql`,
   `20261223000002_maintenance.sql`, `20261224000000_processing_run_storage.sql`. `20260914000000_add_camera_id.sql` does not
   need to be applied separately; the integrity migration adds those columns.
   The integrity migration prints a NOTICE for each `matches` policy it replaces.
4. **Verify:** `python -m backend.tools.check_schema` prints "Schema matches what
   the code expects", and `select jobname, schedule from cron.job;` lists
   `courtcheck-maintenance`. If `pg_cron` is not enabled the migration warns;
   enable it under Integrations → Cron and re-run the last file, or schedule
   `python -m backend.tools.reap_stuck_processing --apply` elsewhere.
5. **Expect** the first maintenance run (20+ minutes after step 3) to mark the
   recordings stuck since October and November as `failed` with a message telling
   the coach what to do: on 2026-12-23 that was 3 `processing` rows and 10
   abandoned `pending` rows (no data is deleted).
6. **Deploy** the frontend to Vercel, then `modal deploy backend/app.py`.

Optional and irreversible: `select public.purge_audit_telemetry_noise();`
counts audit rows that only record progress ticks (7,402 of 8,663 on
2026-12-23); `select public.purge_audit_telemetry_noise(true);` deletes them.

### Rollback

Revert the Vercel and Modal deployments first (the new code calls the new
functions), then run `rollback/20261224000000_processing_run_storage.down.sql`,
`rollback/20261223000002_maintenance.down.sql`,
`rollback/20261223000001_processing_attempts.down.sql`, and
`rollback/20261223000000_matches_integrity.down.sql`, in that order. The
integrity rollback restores the exact prior foreign keys, policies, constraints,
defaults, nullability, and `notes` type from `courtcheck_private.migration_backup`
(the test suite checks this). It keeps `camera_id`/`camera_match` and all data.

### Adopting the Supabase CLI later

Production has no migration history table. Before the first `supabase db push`,
mark everything production already has as applied, or the CLI will try to re-run
non-idempotent legacy files:

```bash
supabase link --project-ref <project-ref>
supabase migration repair --status applied 20260401000000 20260416000000 20260422000000 \
  20260422000001 20260422000002 20260423000000 20260502000000 20260513000000 20260513000001 \
  20260513000002 20260513000003 20260513000004 20260514000000 20260520000000 20260521000000 \
  20260521000001 20260521000002 20260626000000 20260910000000 20260914000000 \
  20261223000000 20261223000001 20261223000002   # only after applying them as above
supabase db push --dry-run   # should report nothing to apply
```

## Tests

```bash
supabase/tests/run_db_tests.sh     # needs PostgreSQL 15+ binaries; CI runs it against Postgres 17
```

It builds every migration from an empty database and, separately, replays
production's history (dashboard table + legacy migrations + seed data) before
applying the 2026-12-23 migrations; then checks constraints, RLS as `anon` and
`authenticated`, the attempt state machine, the reaper and pending expiry,
deletion rules, audit filtering, 8 concurrent claims (exactly one wins), a
delete-versus-upload race, schema convergence, idempotent re-application, and
exact rollback. `tests/harness/supabase_stubs.sql` stands in for Supabase's
roles, `auth`, and `storage` schemas; never apply it to a real project.
