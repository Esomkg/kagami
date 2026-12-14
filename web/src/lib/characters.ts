"use client";

import { useEffect, useState } from "react";

/** A show's character as AniList lists it (main cast first). Art is AniList's, linked not copied. */
export type Character = {
  id: number;
  name: string;
  image: string;
  role: string | null;
};

const ANILIST = "https://graphql.anilist.co";
export const PER_SHOW = 6;
const QUERY = `query ($ids: [Int], $n: Int) {
  Page(perPage: 50) {
    media(id_in: $ids, type: ANIME) {
      id
      characters(sort: [ROLE, FAVOURITES_DESC], perPage: $n) { edges { role node { id name { full } image { large } } } }
    }
  }
}`;

type Edge = {
  role: string | null;
  node: { id: number; name: { full: string }; image: { large: string | null } };
};
type Reply = {
  data?: {
    Page?: { media?: { id: number; characters?: { edges?: Edge[] } }[] };
  };
};

export function parseCharacters(reply: Reply): Map<number, Character[]> {
  const out = new Map<number, Character[]>();
  for (const m of reply.data?.Page?.media ?? []) {
    const chars = (m.characters?.edges ?? [])
      .filter(
        (e) => e.node.image.large && !e.node.image.large.includes("/default."),
      )
      .map((e) => ({
        id: e.node.id,
        name: e.node.name.full,
        image: e.node.image.large as string,
        role: e.role,
      }));
    out.set(m.id, chars);
  }
  return out;
}

const cache = new Map<number, Character[]>();
const inflight = new Map<number, Promise<void>>();

/** Characters for each show id, one batched AniList request for the ids not cached yet. Failures yield []. */
export async function getCharacters(
  ids: number[],
  fetcher: typeof fetch = fetch,
): Promise<Map<number, Character[]>> {
  const missing = [...new Set(ids)].filter(
    (id) => !cache.has(id) && !inflight.has(id),
  );
  for (let i = 0; i < missing.length; i += 50) {
    const batch = missing.slice(i, i + 50);
    const p = fetcher(ANILIST, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({
        query: QUERY,
        variables: { ids: batch, n: PER_SHOW },
      }),
    })
      .then((r) =>
        r.ok ? r.json() : Promise.reject(new Error(`AniList ${r.status}`)),
      )
      .then((reply: Reply) => {
        const got = parseCharacters(reply);
        for (const id of batch) cache.set(id, got.get(id) ?? []);
      })
      .catch(() => undefined) // rate-limited or offline: posters just don't get characters, retried next time
      .finally(() => batch.forEach((id) => inflight.delete(id)));
    batch.forEach((id) => inflight.set(id, p));
  }
  await Promise.all(ids.map((id) => inflight.get(id)));
  return new Map(ids.map((id) => [id, cache.get(id) ?? []]));
}

export function clearCharacterCache() {
  cache.clear();
}

/** Characters for `ids`, fetched once `enabled` turns true (e.g. on first hover, to spare AniList's rate limit). */
export function useCharacters(
  ids: number[],
  enabled = true,
): Map<number, Character[]> {
  const [chars, setChars] = useState<Map<number, Character[]>>(new Map());
  const key = ids.join(",");
  useEffect(() => {
    if (!enabled || !key) return;
    let live = true;
    getCharacters(key.split(",").map(Number)).then((m) => live && setChars(m));
    return () => {
      live = false;
    };
  }, [key, enabled]);
  return chars;
}
