"use client";

import { useEffect, useState } from "react";
import type { AnimeSummary, RecommendResponse } from "@/lib/api";
import { recommend } from "@/lib/api";
import { track, visitorId } from "@/lib/events";
import { PosterRow } from "./PosterRow";
import { WhyThis } from "./WhyThis";

type Props = {
  likes: AnimeSummary[];
  onOpen: (anime: AnimeSummary) => void;
  isLiked: (id: number) => boolean;
  /** changes when the visitor may have clicked something, so the row picks up their online features */
  refresh?: number;
  /** true while the row is hidden (drawer open): no fetch, so every logged exposure is one the visitor can see */
  paused?: boolean;
};

/** Landing-page recommendations from the visitor's likes; "popular" until they like something the model knows. */
export function ForYou({ likes, onOpen, isLiked, refresh = 0, paused = false }: Props) {
  const [recs, setRecs] = useState<RecommendResponse | null>(null);
  const ids = likes.map((a) => a.anime_id).join(",");

  useEffect(() => {
    if (paused) return;
    const ctl = new AbortController();
    recommend(ids ? ids.split(",").map(Number) : [], 18, ctl.signal, visitorId())
      .then(setRecs)
      .catch(() => ctl.signal.aborted || setRecs(null));
    return () => ctl.abort();
  }, [ids, refresh, paused]);

  const personal = recs?.fallback === null;
  const because = likes
    .slice(0, 3)
    .map((a) => a.title)
    .join(", ");
  const reason = likes.length
    ? `because you liked ${because}${likes.length > 3 ? "…" : ""}${recs?.from_clicks ? " and what you opened" : ""}`
    : "because of what you opened recently";
  return (
    <div className="mx-auto mt-14 w-full max-w-5xl space-y-8 px-6">
      {recs && (
        <PosterRow
          title={personal ? "For you" : "Popular on Kagami"}
          subtitle={personal ? reason : "♥ shows to personalise this"}
          items={recs.results.map((r) => r.anime)}
          onOpen={(anime, position) => {
            track({ type: "click", surface: "for_you", anime_id: anime.anime_id, position, request_id: recs.request_id ?? undefined });
            onOpen(anime);
          }}
          isLiked={isLiked}
          footer={
            personal && likes.length
              ? (anime) => <WhyThis key={`${anime.anime_id}:${ids}`} animeId={anime.anime_id} title={anime.title} liked={ids.split(",").map(Number)} />
              : undefined
          }
        />
      )}
      {likes.length > 0 && (
        <PosterRow
          title="Your likes"
          items={likes}
          onOpen={onOpen}
          isLiked={isLiked}
          compact
        />
      )}
    </div>
  );
}
