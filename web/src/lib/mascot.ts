export type Mood = "idle" | "search" | "happy" | "sad" | "love" | "error";

/** What Kagami, the mirror spirit, feels and says about the page's state. */
export function moodFor(s: {
  busy: boolean;
  error: string | null;
  count: number | null;
  searching: boolean;
  justLiked: boolean;
}): { mood: Mood; line: string } {
  if (s.justLiked)
    return { mood: "love", line: "Noted! Your picks are updating." };
  if (s.error)
    return { mood: "error", line: "The mirror's clouded… is the API awake?" };
  if (s.busy) return { mood: "search", line: "Looking into the mirror…" };
  if (s.searching && s.count === 0)
    return { mood: "sad", line: "Nothing in the mirror. Try fewer filters?" };
  if (s.searching && s.count)
    return { mood: "happy", line: `Found ${s.count} scenes!` };
  return { mood: "idle", line: "Describe a scene, or show me a screenshot." };
}
