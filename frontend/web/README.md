# CourtCheck web app

Next.js 16 (App Router, React 19, TypeScript, Tailwind CSS 4) frontend and API
routes for CourtCheck. Setup, environment variables, architecture, and
deployment are documented in the [root README](../../README.md).

```bash
npm install
npm run dev         # http://localhost:3000 (needs .env.local, see the root README)
npm run typecheck   # tsc --noEmit
npm test            # node --test: scouting-report parser against both stored formats
npm run build       # production build
npm run lint        # ESLint (next/core-web-vitals); see the root README for known findings
```

API routes live in `app/api/`. They authenticate with the user's Supabase
session, then read and write through the service-role client in
`lib/supabase/server.ts` with an explicit owner filter on every query.
Processing state changes go through database functions
(`claim_match_processing`, `delete_player`, …) described in
[`supabase/README.md`](../../supabase/README.md).
