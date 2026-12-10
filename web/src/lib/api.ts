export const API_BASE = (process.env.NEXT_PUBLIC_KAGAMI_API ?? "http://localhost:8080").replace(/\/$/, "");

export type AnimeSummary = {
  anime_id: number;
  title: string;
  title_romaji: string | null;
  format: string | null;
  season_year: number | null;
  genres: string[];
  cover_url: string | null;
  site_url: string | null;
};

export type SceneHit = {
  scene_id: string;
  score: number;
  kind: string;
  image_url: string;
  video_url: string | null;
  position: number | null;
  start_s: number | null;
  end_s: number | null;
  anime: AnimeSummary;
};

export type SearchResponse = {
  query: string | null;
  mode: "text" | "image" | "similar";
  count: number;
  results: SceneHit[];
  /** LLM rewrites of a text query that were searched alongside it */
  rewrites?: string[];
};

export type Facets = {
  genres: { value: string; count: number }[];
  formats: string[];
  kinds: string[];
  year_min: number | null;
  year_max: number | null;
};

export type AnimeDetail = {
  anime: AnimeSummary & {
    title_native: string | null;
    synopsis: string | null;
    tags: string[];
    studios: string[];
    average_score: number | null;
    popularity: number | null;
    banner_url?: string | null;
    cover_color?: string | null;
    episodes?: number | null;
  };
  scenes: Omit<SceneHit, "score" | "anime">[];
};

export type Recommendation = { score: number; anime: AnimeSummary };

export type RecommendResponse = {
  count: number;
  known: number;
  fallback: "popularity" | null;
  model: "hybrid" | "als" | "content" | "popularity";
  results: Recommendation[];
  request_id?: string | null;
  experiment?: string | null;
  variant?: "als" | "hybrid" | null;
  from_clicks?: number;
};

export type Filters = {
  genre?: string;
  format?: string;
  kind?: string;
  year_min?: number;
  year_max?: number;
  per_anime?: number;
};

export type SearchInput =
  | { mode: "text"; q: string }
  | { mode: "image"; file: File }
  | { mode: "similar"; sceneId: string; label: string };

export function imageUrl(url: string): string {
  return url.startsWith("/") ? `${API_BASE}${url}` : url;
}

function params(filters: Filters, extra: Record<string, string> = {}): string {
  const p = new URLSearchParams(extra);
  for (const [key, value] of Object.entries(filters)) {
    if (value !== undefined && value !== "") p.set(key, String(value));
  }
  return p.toString();
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : `request failed (${res.status})`;
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function search(input: SearchInput, filters: Filters, signal?: AbortSignal): Promise<SearchResponse> {
  const k = "24";
  if (input.mode === "text") {
    return json(await fetch(`${API_BASE}/search?${params(filters, { q: input.q, k, rewrite: "true" })}`, { signal }));
  }
  if (input.mode === "similar") {
    const id = encodeURIComponent(input.sceneId);
    return json(await fetch(`${API_BASE}/search/similar/${id}?${params(filters, { k })}`, { signal }));
  }
  const form = new FormData();
  form.append("file", input.file);
  return json(await fetch(`${API_BASE}/search/image?${params(filters, { k })}`, { method: "POST", body: form, signal }));
}

export async function getFacets(): Promise<Facets> {
  return json(await fetch(`${API_BASE}/facets`));
}

export async function getAnime(id: number): Promise<AnimeDetail> {
  return json(await fetch(`${API_BASE}/anime/${id}`));
}

/** Shows for someone who liked `liked`; the API falls back to the most popular shows when it knows none of them.
 * With a `visitorId` the API also uses their recent clicks and assigns their A/B arm. */
export async function recommend(
  liked: number[],
  k = 18,
  signal?: AbortSignal,
  visitorId?: string,
): Promise<RecommendResponse> {
  return json(
    await fetch(`${API_BASE}/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ liked, k, visitor_id: visitorId }),
      signal,
    }),
  );
}

export type Explanation = { anime_id: number; reason: string; because: string | null; source: "llm" | "template" };

/** One sentence on why `animeId` was recommended to someone who liked `liked` (LLM-written or a template). */
export async function explain(animeId: number, liked: number[], signal?: AbortSignal): Promise<Explanation> {
  return json(
    await fetch(`${API_BASE}/recommend/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ anime_id: animeId, liked }),
      signal,
    }),
  );
}

/** "Fans also liked" (model "als"), or shows with similar art and story when nobody has rated it yet
 * (model "content"); null when the recommender doesn't know the show. */
export async function fansAlsoLiked(id: number, k = 12): Promise<RecommendResponse | null> {
  const res = await fetch(`${API_BASE}/recommend/similar/${id}?k=${k}`);
  if (res.status === 404) return null;
  return json<RecommendResponse>(res);
}

/** Public link to the source video, jumping to the scene start when it is known. Local files are not linked. */
export function sceneLink(scene: { video_url: string | null; start_s: number | null }): string | null {
  if (!scene.video_url?.startsWith("http")) return null;
  if (scene.start_s == null || !scene.video_url.includes("youtube.com")) return scene.video_url;
  const sep = scene.video_url.includes("?") ? "&" : "?";
  return `${scene.video_url}${sep}t=${Math.floor(scene.start_s)}`;
}

export const KIND_LABEL: Record<string, string> = {
  cover: "key art",
  banner: "banner",
  trailer: "trailer",
  video: "episode",
};
