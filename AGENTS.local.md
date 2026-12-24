# CourtCheck repository standards

The engineering standards for this repository are in
[CONTRIBUTING.md](CONTRIBUTING.md): branches, Conventional Commits, review,
testing, the Definition of Done, and the rules for code, security, database
migrations, APIs, and documentation. Read it before changing anything. Where
it is more specific than the general rules above, it wins; in particular:

- **Commits:** `<type>(<scope>): <description>` (scope recommended), types
  `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `build`, `ci`, `chore`,
  `style`, `revert`. One logical change per commit; review the staged diff first.
- **Branches:** `<type>/<topic>` from the branch you will merge into; never
  commit to `main`, force-push, or rewrite shared history.
- **Database:** schema changes only as a new migration in `supabase/migrations`
  with a rollback script and tests (`supabase/tests/run_db_tests.sh`). The
  worker writes `matches` only through `backend/pipeline/attempts.py`; results
  are published through `backend/pipeline/publish.py` into the run's own
  Storage folder. Never change foreign-key deletion rules or delete audit rows
  without an owner decision (`supabase/README.md`).
- **Production:** never apply migrations, deploy Vercel or Modal, or write
  production data unless the owner asked for exactly that.
- **Done means verified:** run the checks in CONTRIBUTING.md and report what
  ran, what passed, and what could not be verified.

Architecture and commands: [CLAUDE.md](CLAUDE.md) and the [README](README.md).
