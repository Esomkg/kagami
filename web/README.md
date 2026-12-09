# Kagami web

Next.js 15 (App Router) + Tailwind CSS 4 + Framer Motion frontend for the Kagami search API.

```bash
# terminal 1, repo root: the API (CORS already allows http://localhost:3000)
uvicorn kagami.api:app --port 8080
# terminal 2
cd web && npm ci && npm run dev    # http://localhost:3000
```

Set `NEXT_PUBLIC_KAGAMI_API` to point at another API (default `http://localhost:8080`).

- Text search, or drop / paste / pick a screenshot to search by image.
- Filters (genre, format, year range, scene kind, every scene per show) come from `GET /facets`.
- Click a scene for the show drawer (AniList metadata, all indexed scenes, trailer links).
  "more like this" searches with that scene's stored embedding (`GET /search/similar/{scene_id}`).
- Text queries and filters live in the URL, so searches can be shared.

Checks: `npm run lint && npm run typecheck && npm test && npm run build`.
