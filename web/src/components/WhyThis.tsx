"use client";

import { useState } from "react";
import type { Explanation } from "@/lib/api";
import { explain } from "@/lib/api";

type State = "idle" | "loading" | "error" | Explanation;

/** "why this?" under a recommendation: fetched only when asked for, so explanations cost nothing until read. */
export function WhyThis({ animeId, title, liked }: { animeId: number; title: string; liked: number[] }) {
  const [state, setState] = useState<State>("idle");

  if (state === "loading") return <p className="mt-1 text-[11px] text-moon/40">thinking…</p>;
  if (state === "idle" || state === "error") {
    return (
      <button
        onClick={() => {
          setState("loading");
          explain(animeId, liked)
            .then(setState)
            .catch(() => setState("error"));
        }}
        className="mt-1 text-[11px] text-sakura/70 hover:text-sakura"
      >
        {state === "error" ? "couldn’t explain, retry" : "why this?"}
      </button>
    );
  }
  return (
    <p
      className="mt-1 text-[11px] leading-snug text-moon/60"
      title={state.source === "llm" ? "Written by Amazon Nova from catalogue facts" : "From shared genres and tags"}
    >
      {state.because && !namesLike(state.reason, title, state.because) ? (
        <>
          <span className="text-moon/40">Because you liked {state.because}: </span>
          {state.reason}
        </>
      ) : (
        state.reason
      )}
    </p>
  );
}

/** Whether `reason` names the liked show, not counting it inside the recommended title ("X" in "X Season 2"). */
function namesLike(reason: string, title: string, because: string): boolean {
  return reason.toLowerCase().replaceAll(title.toLowerCase(), " ").includes(because.toLowerCase());
}
