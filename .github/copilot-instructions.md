# Copilot instructions for CourtCheck

Follow [CONTRIBUTING.md](../CONTRIBUTING.md): it defines branches,
Conventional Commits (`<type>(<scope>): <description>`), the Definition of
Done, and the rules for code, security, migrations, APIs, tests, and docs.
[CLAUDE.md](../CLAUDE.md) and the [README](../README.md) describe the
architecture and commands; [supabase/README.md](../supabase/README.md) the
database. The same rules apply to every coding agent (`AGENTS.md`).

Things that are easy to get wrong here:

- The repository is public: never commit secrets, `.env*` files, production
  data, recordings, coach or player names, or model weights.
- Schema changes are new files in `supabase/migrations/` with a rollback in
  `supabase/rollback/` and assertions in `supabase/tests/`; never edit an
  applied migration or the hosted database by hand.
- API routes authenticate with the user's session, then use the service-role
  client with an explicit `user_id` filter. Never trust client-supplied owner
  ids or Storage paths; return 404 for other coaches' resources.
- The Modal worker writes the database only through
  `backend/pipeline/attempts.py` (guarded by the processing attempt id) and
  publishes results only through `backend/pipeline/publish.py` into
  `results/<match id>/runs/<attempt id>/`.
- Foreign-key deletion rules and audit-log retention are owner decisions;
  don't change them (`supabase/README.md`).
- The only place a model id is named is `backend/pipeline/config.py`.
- Add a test that fails without your change; run the checks in
  CONTRIBUTING.md and say what ran.
