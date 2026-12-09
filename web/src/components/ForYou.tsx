"use client";

import { useEffect, useState } from "react";
import type { AnimeSummary, RecommendResponse } from "@/lib/api";
import { recommend } from "@/lib/api";
import { PosterRow } from "./PosterRow";

type Props = {
  likes: AnimeSummary[];
  onOpen: (anime: AnimeSummary) => void;
  isLiked: (id: number) => boolean;
};

/** Landing-page recommendations from the visitor's likes; "popular" until they like something the model knows. */
export function ForYou({ likes, onOpen, isLiked }: Props) {
  const [recs, setRecs] = useState<RecommendResponse | null>(null);
  const ids = likes.map((a) => a.anime_id).join(",");

  useEffect(() => {
    const ctl = new AbortController();
    recommend(ids ? ids.split(",").map(Number) : [], 18, ctl.signal)
      .then(setRecs)
      .catch(() => ctl.signal.aborted || setRecs(null));
    return () => ctl.abort();
  }, [ids]);

  const personal = recs?.fallback === null;
  const because = likes
    .slice(0, 3)
    .map((a) => a.title)
    .join(", ");
  return (
    <div className="mx-auto mt-14 w-full max-w-5xl space-y-8 px-6">
      {recs && (
        <PosterRow
          title={personal ? "For you" : "Popular on Kagami"}
          subtitle={
            personal
              ? `because you liked ${because}${likes.length > 3 ? "…" : ""}`
              : "♥ shows to personalise this"
          }
          items={recs.results.map((r) => r.anime)}
          onOpen={onOpen}
          isLiked={isLiked}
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
