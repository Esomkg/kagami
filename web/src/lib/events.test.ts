import { afterEach, describe, expect, it, vi } from "vitest";
import { EventQueue, visitorId } from "./events";

function memoryStorage(initial: Record<string, string> = {}) {
  const data = { ...initial };
  return { getItem: (k: string) => data[k] ?? null, setItem: (k: string, v: string) => void (data[k] = v), data };
}

describe("visitorId", () => {
  it("creates one id and keeps it", () => {
    const s = memoryStorage();
    const id = visitorId(s);
    expect(id).toMatch(/^[A-Za-z0-9_-]{8,64}$/);
    expect(visitorId(s)).toBe(id);
  });

  it("replaces an invalid stored id", () => {
    const s = memoryStorage({ "kagami.visitor": "bad id!" });
    expect(visitorId(s)).not.toBe("bad id!");
  });
});

describe("EventQueue", () => {
  afterEach(() => vi.useRealTimers());

  it("batches searches and sends clicks at once", () => {
    vi.useFakeTimers();
    const sent: unknown[][] = [];
    const q = new EventQueue((e) => sent.push(e), 1000);
    q.push({ type: "search", query: "a" });
    q.push({ type: "search", query: "b" });
    expect(sent).toHaveLength(0);
    vi.advanceTimersByTime(1000);
    expect(sent).toEqual([[{ type: "search", query: "a" }, { type: "search", query: "b" }]]);
    q.push({ type: "search", query: "c" });
    q.push({ type: "click", anime_id: 1 });
    expect(sent[1]).toEqual([{ type: "search", query: "c" }, { type: "click", anime_id: 1 }]);
    vi.advanceTimersByTime(5000);
    expect(sent).toHaveLength(2);
  });

  it("splits large batches", () => {
    const sent: unknown[][] = [];
    const q = new EventQueue((e) => sent.push(e), 1000, 3);
    for (let i = 0; i < 7; i++) q.push({ type: "search", query: String(i) });
    q.flush();
    expect(sent.map((b) => b.length)).toEqual([3, 3, 1]);
  });
});
