"use client";

import { useCallback, useEffect, useState } from "react";
import type { AnimeSummary } from "./api";

const KEY = "kagami.likes";

export function readLikes(storage: Pick<Storage, "getItem"> = localStorage): AnimeSummary[] {
  try {
    const value = JSON.parse(storage.getItem(KEY) ?? "[]");
    return Array.isArray(value) ? value.filter((a) => typeof a?.anime_id === "number") : [];
  } catch {
    return [];
  }
}

export function toggled(likes: AnimeSummary[], anime: AnimeSummary): AnimeSummary[] {
  return likes.some((a) => a.anime_id === anime.anime_id)
    ? likes.filter((a) => a.anime_id !== anime.anime_id)
    : [anime, ...likes];
}

/** Liked shows, kept in localStorage (there are no accounts) and synced across tabs. */
export function useLikes() {
  const [likes, setLikes] = useState<AnimeSummary[]>([]);

  useEffect(() => {
    setLikes(readLikes());
    const onStorage = (e: StorageEvent) => e.key === KEY && setLikes(readLikes());
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  const toggle = useCallback((anime: AnimeSummary) => {
    setLikes((prev) => {
      const next = toggled(prev, anime);
      localStorage.setItem(KEY, JSON.stringify(next));
      return next;
    });
  }, []);

  const isLiked = useCallback((id: number) => likes.some((a) => a.anime_id === id), [likes]);
  return { likes, toggle, isLiked };
}
