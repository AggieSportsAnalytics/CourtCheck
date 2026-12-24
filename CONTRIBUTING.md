# Contributing to CourtCheck

These are the engineering standards for everyone who changes this repository,
people and coding agents alike. `CLAUDE.md`, `AGENTS.md`, and
`.github/copilot-instructions.md` point here; when they disagree, this file wins.
Architecture, setup, and commands are in the [README](README.md); the database
is described in [supabase/README.md](supabase/README.md).

## Workflow

### Branches

`main` is what Vercel deploys. Never commit to it directly, never force-push a
shared branch, and never rewrite published history.

| Branch | Use |
|---|---|
| `feat/<topic>` | new behaviour |
| `fix/<topic>` | bug fixes |
| `chore/<topic>`, `build/<topic>`, `ci/<topic>` | tooling, dependencies, pipelines |
| `docs/<topic>`, `test/<topic>`, `refactor/<topic>`, `perf/<topic>` | as named |
| `feature/<release>` | an integration branch that collects several of the above before one review into `main` |

Topics are short and kebab-case (`fix/storage-run-isolation`). Start a branch
from the branch it will merge into (usually `main`, or the current integration
branch), keep it to one concern, and delete it once merged and verified.

### Commits: Conventional Commits

```
<type>(<scope>): <description>

<body: what changed and why, wrapped at ~72 columns>
```

* **type**: `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `build`, `ci`,
  `chore`, `style`. A breaking change adds `!` (`feat(api)!: ...`) and a
  `BREAKING CHANGE:` paragraph.
* **scope** (recommended): the area touched, e.g. `db`, `storage`, `processing`,
  `api`, `web`, `cv`, `scouting`, `tools`, `deps`, `repo`.
* **description**: imperative, lower case, no trailing period, under ~72
  characters. Say what the change does for the product, not which file moved
  (`fix(storage): isolate video uploads by processing run`, not `update storage.py`).
* One logical change per commit. Never mix unrelated work; never write
  "updates", "changes", or "fixes" as the whole description.
* Review `git diff --staged` before every commit. Never commit secrets,
  `.env*` files, production data or exports, videos, model weights, or caches.

`pre-commit install --hook-type pre-commit --hook-type commit-msg` checks the
format, secrets, and whitespace locally; CI checks every pull-request commit.

### Pull requests and review

* Open a pull request into the branch you started from. The description says
  what changed, why, how it was tested, and anything a reviewer must do
  (migrations, environment variables, deploy order).
* CI must be green. Review the whole diff yourself first and remove unrelated
  changes.
* Reviewers check correctness, data integrity (does it hold under concurrency,
  retries, and partial failure?), security (authorization, input validation,
  secrets), tests for the change, and documentation.
* Merge with a merge commit or squash; keep the result in Conventional Commit
  form.

## Definition of Done

A change is done when all of these hold:

1. It does what was asked, and nothing unrelated changed.
2. Tests cover the new behaviour or the fixed bug (the test fails without the
   change), including edge cases and failure paths that matter.
3. All checks pass locally and in CI (see "Checks").
4. Schema changes ship as a migration, a rollback script, and database tests,
   and were rehearsed on a production copy when they touch existing data.
5. Documentation describes the new behaviour; nothing still describes the old one.
6. No secrets, personal data, or debug leftovers are in the diff.
7. Anything left undone, unverified, or risky is written down in the pull
   request, not implied.

## Checks

| What | Command |
|---|---|
| Backend tests | `python -m pytest backend/tests -q` |
| Python lint (syntax errors, undefined names) | `ruff check backend supabase` |
| Database: migrations, RLS, state machine, concurrency, rollback | `supabase/tests/run_db_tests.sh` |
| API contract through a real PostgREST | `POSTGREST_BIN=$(which postgrest) python supabase/tests/postgrest_contract.py` |
| Frontend | `cd frontend/web && npm run lint && npm run typecheck && npm test && npm run build` |
| End-to-end, on a local stack | `frontend/web/scripts/e2e/README.md` |
| Before a production migration | `supabase/README.md`, "Applying migrations to production" |

Never skip, delete, or weaken a test to get a green run. A test that cannot
run in some environment skips with a reason that names what is missing (see
`backend/tests/test_player_tracking.py`).

## Code standards

### Structure

* Keep responsibilities apart: API routes authenticate, validate, and call
  the database; database rules live in SQL (constraints, guarded functions);
  model inference lives in `backend/models`; orchestration in
  `backend/pipeline`; presentation in `frontend/web/components`.
* Prefer small modules with one job (`backend/pipeline/publish.py` publishes
  a run; `backend/pipeline/attempts.py` is the worker's only path to the
  database). Split files that grow past a few hundred lines when you change them.
* Don't duplicate logic that must stay consistent; don't build abstractions
  for requirements nobody has.
* Configuration lives in one place: `backend/pipeline/config.py` for the
  pipeline and the scouting model, environment variables for anything that
  differs between environments. No hard-coded URLs, keys, or project ids.

### Types and validation

* TypeScript is strict; avoid `any` and unchecked casts. Python code is
  annotated; prefer concrete types over `Any`.
* Validate every external input at the boundary: request bodies, query
  parameters, webhook payloads, files, environment variables. Reject what you
  don't expect with a clear 4xx.
* Keep Python, TypeScript, and the database in agreement:
  `backend/tools/check_schema.py` lists the columns and functions the code
  relies on.

### Errors and logging

* Handle the errors you expect explicitly; never swallow an exception
  silently. Log what happened with enough context to debug (ids truncated to
  8 characters, no personal data, no secrets).
* Users see short, actionable messages ("Press Reprocess to try again."),
  never stack traces, SQL errors, or internal identifiers.
* API routes return JSON `{ "error": "<message>" }` with the matching status
  code: 400 invalid input, 401 not signed in, 403/404 not yours (prefer 404 so
  existence isn't revealed), 409 conflicting state, 429 rate limited, 500
  unexpected.
* A failure must never leave the database inconsistent: write related changes
  in one statement or transaction, or make each step safe to retry.
* Log the important lifecycle events: uploads, processing-run claims and
  outcomes, GPU job start and finish, database completion, report generation,
  failures and retries.

### Security

* Least privilege: the browser talks to Supabase only for sign-in. API routes
  check the session, then use the service role with an explicit owner filter
  on every query. Never trust a client-supplied owner id or Storage path.
* Authorization is enforced on the server; hiding a button is not access control.
* Secrets live in Vercel and Modal settings, never in the repository or in
  `NEXT_PUBLIC_*` variables. Rotate anything that leaks
  (`.github/SECURITY.md`).
* Signed URLs are short-lived (1 hour) and created only for paths inside the
  owner's recording folder.
* Run `npm audit` / `pip-audit` (the dependency-scan workflow does weekly) and
  don't ignore a high or critical advisory without a written reason.

### Database migrations

* The schema is defined only by `supabase/migrations/`. Never change the
  hosted project by hand.
* New file per change, named `<YYYYMMDDHHMMSS>_<what>.sql`, idempotent where
  possible, wrapped in a transaction, with a matching
  `supabase/rollback/<same name>.down.sql`.
* Never edit a migration that has been applied anywhere shared; write a new one.
* Prefer additive changes so the deployed code keeps working; document the
  deploy order when it matters (database, then Vercel, then Modal).
* Never drop, truncate, or rewrite existing data in a migration without an
  explicit owner decision recorded in the pull request. Changes to foreign-key
  deletion rules change what deleting an account does: that policy is
  undecided (`supabase/README.md`, "Account deletion").
* State transitions go through the guarded functions
  (`claim_match_processing`, `report_match_progress`, ...); the worker never
  writes `matches` directly.
* Add assertions to `supabase/tests/assertions.sql` and keep
  `run_db_tests.sh` green.

### API design

* One resource per route under `frontend/web/app/api`, plain JSON, consistent
  error shape (above), and the right status codes.
* Mutating routes are rate-limited (`lib/ratelimit.ts`) and idempotent or
  conflict-safe (409 instead of a duplicate).
* Long work runs out of band: `/api/trigger-process` claims an attempt and
  queues the GPU job; the browser polls `/api/status` or the recording.

### Tests

* Add a regression test with every bug fix and a test for every new
  behaviour, including the failure path.
* Mock only at real boundaries; critical database behaviour is tested against
  real Postgres (`supabase/tests`) and the API contract against real
  PostgREST, not only mocks.
* Tests are deterministic and need no network or production data; anything
  that does is a tool or a rehearsal, not a unit test.

### Documentation

Update the README, `supabase/README.md`, `CLAUDE.md`, and the relevant
docs in the same change that alters architecture, APIs, the schema, the
storage layout, configuration, or the developer workflow. Dated reports in
`docs/` record what was true on that date; supersede them, don't rewrite them.
