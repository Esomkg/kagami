import { describe, expect, it } from "vitest";
import { moodFor } from "./mascot";

const base = {
  busy: false,
  error: null,
  count: null,
  searching: false,
  justLiked: false,
};

describe("moodFor", () => {
  it("follows the page state", () => {
    expect(moodFor(base).mood).toBe("idle");
    expect(moodFor({ ...base, searching: true, busy: true }).mood).toBe(
      "search",
    );
    expect(moodFor({ ...base, searching: true, count: 24 })).toEqual({
      mood: "happy",
      line: "Found 24 scenes!",
    });
    expect(moodFor({ ...base, searching: true, count: 0 }).mood).toBe("sad");
    expect(moodFor({ ...base, error: "Failed to fetch" }).mood).toBe("error");
  });

  it("celebrates a like over everything else", () => {
    expect(moodFor({ ...base, busy: true, justLiked: true }).mood).toBe("love");
  });
});
