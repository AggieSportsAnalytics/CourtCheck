# Supabase: schema, migrations, and database tests

CourtCheck's database is a hosted Supabase project (Postgres + Auth + Storage).
Everything the application relies on is defined in `migrations/`; the remote
project must not be changed by hand.

```
supabase/
  migrations/   ordered, idempotent SQL; the schema's source of truth
  rollback/     exact reversal of the 2026-12-23 and later migrations
  ops/          read-only production inspection (before/after migrating)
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
15-minute encode budget; Modal stops a run after 3 hours, sized for the
15-minute upload cap). These functions are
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
| `20261223000000_matches_integrity.sql` | Converges `matches` to one definition on any history: missing columns (`camera_id`, `camera_match`, `updated_at`), `notes` → `jsonb` (lossless), status/progress/path CHECKs, NOT NULLs, owner-only RLS, list index, and an audit trigger that ignores progress-only updates. Foreign keys are reported and left unchanged (see "Account deletion"). Saves every replaced object to `courtcheck_private.migration_backup`. |
| `20261223000001_processing_attempts.sql` | Attempt columns and the guarded state-transition functions above, plus `delete_player` (player and recordings in one transaction). |
| `20261223000002_maintenance.sql` | `run_courtcheck_maintenance()` (reaper, 24 h pending expiry, rate-limit pruning) scheduled every 15 minutes with `pg_cron`. Never touches `audit_log`. |
| `20261224000000_processing_run_storage.sql` | `complete_match_processing` accepts only result paths inside the completing attempt's folder (`<match id>/runs/<attempt id>/<file>`), closing the upload race left open on 2026-12-23. Function-only; no data touched. |

## Applying migrations to production

**Applied to production on 2026-12-24 at 16:30 PST**
(`docs/2026-12-production-activation-report.md`): `20261223000000_matches_integrity`,
`20261223000001_processing_attempts`, `20261223000002_maintenance`, and
`20261224000000_processing_run_storage`. Production's migration history now
matches this repository (24 versions), so a future migration needs steps 1, 4,
and 5 only. Order matters for any release: **database first, then Vercel, then
Modal.** Vercel builds `main` automatically, so **do not merge code that needs
a migration until step 5 passes**.

Before 2026-12-24, production's history (`supabase_migrations.schema_migrations`)
held only 4 entries, recorded through the dashboard on 2026-05-21:
`20260521015308`, `20260521082505`, `20260521094403`, and `20260521095312`. They
are the same SQL as this repository's `20260520000000` and
`20260521000000`–`02` (the repository's `rls_hardening` adds an existence
check). Step 3 marked them reverted and recorded the 20 repository versions as
applied; no SQL ran. Every CLI command below targets production only because
of `--remote`; without it the CLI targets the local stack. When an agent runs a
command that changes production, the CLI also requires `--yes`.

0. **Prerequisites.** Supabase CLI 3.8 or later, signed in by the project owner
   (`supabase login`) and linked: `supabase link --project-ref <project-ref>`.
1. **Snapshot and rehearse** (read-only against production):
   ```bash
   supabase migration list --remote          # expect no remote history
   supabase db query --remote --read-only -o csv -f supabase/ops/inspect_production.sql > before.csv
   python -m backend.tools.check_schema      # lists what is missing today
   python supabase/tests/rehearse_on_production_copy.py
   # the exact CLI procedure below, on a disposable local stack (`supabase start`
   # in a scratch project with no migrations):
   python supabase/tests/rehearse_on_production_copy.py \
     --supabase-db-url postgresql://postgres:postgres@127.0.0.1:54322/postgres
   ```
   Keep `before.csv`. Stop and investigate if it shows anything the rehearsal
   did not model (an unexpected foreign key, policy, or column type).
2. **Backups.** If your plan has them, note the latest one (Dashboard →
   Database → Backups). For the 2026-12-24 release the owner decided to
   proceed without a separate backup; the migrations delete nothing, and the
   rehearsal replays them on a copy of production first.
3. **Record the history production already has.** Every legacy version is
   marked applied, none is run again:
   * `20260401000000`: production's table predates the baseline (a no-op there);
   * `20260416000000` to `20260626000000`: applied by hand during 2026;
   * `20260910000000`: whether it was applied is unknown, and running it now
     would change what deleting an account does (deferred, see "Account
     deletion"); section 03 of `before.csv` shows the current definition;
   * `20260914000000`: never applied; `20261223000000` adds the same columns.

   The 4 dashboard entries (see above) were marked reverted first, because the
   CLI refuses to push while the remote history has versions it cannot find
   locally:
   ```bash
   supabase migration repair --status reverted --remote \
     20260521015308 20260521082505 20260521094403 20260521095312
   supabase migration repair --status applied --remote \
     20260401000000 20260416000000 20260422000000 20260422000001 20260422000002 \
     20260423000000 20260502000000 20260513000000 20260513000001 20260513000002 \
     20260513000003 20260513000004 20260514000000 20260520000000 20260521000000 \
     20260521000001 20260521000002 20260626000000 20260910000000 20260914000000
   supabase db push --dry-run --remote --skip-vault   # must list exactly the four pending files
   ```
4. **Apply:** `supabase db push --remote --skip-vault`. Each file is one
   transaction. The integrity migration prints a NOTICE for each `matches`
   policy it replaces and for each foreign key it leaves unchanged. On an
   error, stop: re-run the inspection query, compare with `before.csv`, and do
   not run rollback scripts until you know which file failed and why.
5. **Verify:**
   ```bash
   supabase migration list --remote          # every version applied
   supabase db query --remote --read-only -o csv -f supabase/ops/inspect_production.sql > after.csv
   diff before.csv after.csv
   python -m backend.tools.check_schema      # "Schema matches what the code expects"
   ```
   Required: section 03 (foreign keys) identical in both files; the recording
   counts unchanged; the audit rows only grown (the 7,402 progress-only rows
   still there); `courtcheck-maintenance` listed under pg_cron jobs;
   `complete_match_processing` showing `per-run paths enforced=true`. If
   `pg_cron` is not enabled the maintenance migration warns: enable it under
   Integrations → Cron and re-run that file in the SQL editor, or schedule
   `python -m backend.tools.reap_stuck_processing --apply` elsewhere.
6. **Expect** the first maintenance run (20+ minutes after step 4) to mark
   the recordings stuck since October and November as `failed` with a message
   telling the coach what to do: 3 `processing` and 10 abandoned `pending`
   rows in the 2026-12-24 rehearsal (no data is deleted).
7. **Deploy** the frontend to Vercel, then `modal deploy backend/app.py`.

Without the CLI, paste the four pending files into the SQL editor in the order
above, then record them with the `migration repair` command (adding the four
new versions) before anyone runs `supabase db push`.

### Rollback

Revert the Vercel and Modal deployments first (the new code calls the new
functions), then run `rollback/20261224000000_processing_run_storage.down.sql`,
`rollback/20261223000002_maintenance.down.sql`,
`rollback/20261223000001_processing_attempts.down.sql`, and
`rollback/20261223000000_matches_integrity.down.sql`, in that order, and mark
the four versions `reverted` with `supabase migration repair`. The integrity
rollback restores the exact prior policies, constraints, defaults,
nullability, and `notes` type from `courtcheck_private.migration_backup` (the
test suite checks this). It keeps `camera_id`/`camera_match` and all data;
none of the rollbacks deletes a row.

## Account deletion (policy undecided)

The application has no account-deletion feature; an account is deleted only
from Dashboard → Authentication → Users (or the Admin API), and what happens is
decided by three foreign keys that no 2026-12-23/24 migration changes
(definitions as found in production on 2026-12-24):

| Foreign key | Definition in production | Effect of deleting a coach |
|---|---|---|
| `matches.user_id → auth.users` | `runs_user_id_fkey`, no `ON DELETE` rule | if the coach owns any recording, **the whole deletion fails** with a foreign-key error |
| `matches.player_id → players` | no `ON DELETE` rule | the same, for recordings tagged with one of the coach's players |
| `players.user_id → auth.users` | `ON DELETE CASCADE` | for a coach without recordings, the account is deleted and so are their players |

`runs_user_id_fkey` predates this repository (the table was once called
`runs`) and no repository migration creates it, so databases built from this
repository (local stacks, CI) have no foreign key on `matches.user_id`;
production does. On the 2026-12-24 copy of production, with production's
foreign keys, deleting each of the 39 probe accounts fails for the 26 that own
recordings and deletes the other 13.
`supabase/tests/harness/account_deletion_probe.sql` produces that table; the
database tests and the rehearsal require identical results before and after
the migrations. Verify the definitions on production with section 03 of
`supabase/ops/inspect_production.sql`.

Implications for the decision:

* **Delete recordings with the account:** change `runs_user_id_fkey` (and
  `matches_player_id_fkey`) to `ON DELETE CASCADE`. Rows go, Storage files do
  not (a database cascade cannot delete objects): the raw videos and results
  need a sweep (`cleanup_storage --safe` removes result files of missing rows)
  or an account-deletion endpoint that removes files first.
* **Keep recordings:** decide who owns them (`user_id` is `NOT NULL`, and
  `runs_user_id_fkey` blocks the deletion today), and make
  `matches.player_id` `ON DELETE SET NULL`.
* **Until then,** a request to erase a coach's data means deleting their
  recordings first (Recordings page, or `cleanup_storage --match <id>`), then
  the account.

## Audit history

`audit_log` keeps every row (owner's decision, 2026-12-24): 8,663 rows that day,
7,402 of them progress ticks written before the trigger learned to skip them.
Nothing in the repository deletes audit rows: there is no retention policy or
purge function, and the scheduled maintenance prunes only `rate_limit_events`.
The database tests and the rehearsal check that every existing audit row
survives the migrations and a maintenance run.

## Tests

```bash
supabase/tests/run_db_tests.sh     # needs PostgreSQL 15+ binaries; CI runs it against Postgres 17
```

It builds every migration from an empty database and, separately, replays
production's history (dashboard table + legacy migrations + seed data) before
applying the 2026-12-23 and later migrations; then checks constraints, RLS as
`anon` and `authenticated`, the attempt state machine, per-run result paths,
the reaper and pending expiry, `delete_player`, audit filtering, unchanged
foreign keys and account-deletion outcomes, preserved audit history, 8
concurrent claims (exactly one wins), a delete-versus-upload race, schema
convergence, idempotent re-application, exact rollback, and that
`ops/inspect_production.sql` runs on both schemas. `tests/harness/supabase_stubs.sql` stands in for Supabase's
roles, `auth`, and `storage` schemas; never apply it to a real project.
