import { describe, expect, it, vi } from "vitest";
import type { AnimeSummary } from "./api";
import { API_BASE, explain, fansAlsoLiked, imageUrl, recommend, sceneLink, search } from "./api";
import { readLikes, toggled } from "./likes";

describe("imageUrl", () => {
  it("prefixes API-served thumbnails and leaves remote images alone", () => {
    expect(imageUrl("/thumbnails/ep01-ab12cd34-0003.jpg")).toBe(`${API_BASE}/thumbnails/ep01-ab12cd34-0003.jpg`);
    expect(imageUrl("https://i.ytimg.com/vi/x/hq2.jpg")).toBe("https://i.ytimg.com/vi/x/hq2.jpg");
  });
});

describe("sceneLink", () => {
  it("links public videos, jumping to the scene start when known", () => {
    expect(sceneLink({ video_url: "https://www.youtube.com/watch?v=abc", start_s: 61.7 })).toBe(
      "https://www.youtube.com/watch?v=abc&t=61",
    );
    expect(sceneLink({ video_url: "https://www.youtube.com/watch?v=abc", start_s: null })).toBe(
      "https://www.youtube.com/watch?v=abc",
    );
  });

  it("does not link local video files", () => {
    expect(sceneLink({ video_url: "data/videos/ep01.mp4", start_s: 3 })).toBeNull();
    expect(sceneLink({ video_url: null, start_s: null })).toBeNull();
  });
});

describe("search", () => {
  it("builds the right request per mode and drops empty filters", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => new Response(JSON.stringify({ results: [] })));
    vi.stubGlobal("fetch", fetchMock);

    await search({ mode: "text", q: "rainy rooftop" }, { genre: "Action", format: "", year_min: 2010 });
    expect(fetchMock.mock.calls[0][0]).toBe(`${API_BASE}/search?q=rainy+rooftop&k=24&rewrite=true&genre=Action&year_min=2010`);

    await search({ mode: "similar", sceneId: "21:trailer:hq2", label: "x" }, {});
    expect(fetchMock.mock.calls[1][0]).toBe(`${API_BASE}/search/similar/21%3Atrailer%3Ahq2?k=24`);

    await search({ mode: "image", file: new File(["x"], "shot.png", { type: "image/png" }) }, { kind: "trailer" });
    const [url, init] = fetchMock.mock.calls[2];
    expect(url).toBe(`${API_BASE}/search/image?k=24&kind=trailer`);
    expect(init.method).toBe("POST");
    expect((init.body as FormData).get("file")).toBeInstanceOf(File);
  });

  it("surfaces the API's error detail", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "image larger than 10 MB" }), { status: 413 })),
    );
    await expect(search({ mode: "text", q: "x" }, {})).rejects.toThrow("image larger than 10 MB");
  });
});

describe("explain", () => {
  it("posts the show and the visitor's likes", async () => {
    const reply = { anime_id: 2, reason: "Shares Mystery with Erased.", because: "Erased", source: "template" };
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(reply)));
    vi.stubGlobal("fetch", fetchMock);
    expect(await explain(2, [1, 3])).toEqual(reply);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(`${API_BASE}/recommend/explain`);
    expect(JSON.parse(init.body as string)).toEqual({ anime_id: 2, liked: [1, 3] });
  });
});

describe("recommend", () => {
  it("posts the liked ids and treats an unrated show as having no fans", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ count: 0, known: 0, fallback: "popularity", results: [] })))
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "no ratings for this anime" }), { status: 404 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ results: [{ score: 0.9, anime: { anime_id: 2 } }] })));
    vi.stubGlobal("fetch", fetchMock);

    expect((await recommend([1, 2], 5)).fallback).toBe("popularity");
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(`${API_BASE}/recommend`);
    expect(JSON.parse(init.body)).toEqual({ liked: [1, 2], k: 5 });

    expect(await fansAlsoLiked(7)).toBeNull();
    expect((await fansAlsoLiked(1, 3))?.results[0].anime.anime_id).toBe(2);
    expect(fetchMock.mock.calls[2][0]).toBe(`${API_BASE}/recommend/similar/1?k=3`);
  });
});

describe("likes", () => {
  const a = { anime_id: 1, title: "A" } as AnimeSummary;
  const b = { anime_id: 2, title: "B" } as AnimeSummary;

  it("toggles a show in and out, newest first", () => {
    expect(toggled([a], b)).toEqual([b, a]);
    expect(toggled([b, a], a)).toEqual([b]);
  });

  it("reads stored likes defensively", () => {
    expect(readLikes({ getItem: () => JSON.stringify([a, { nope: 1 }]) })).toEqual([a]);
    expect(readLikes({ getItem: () => "not json" })).toEqual([]);
    expect(readLikes({ getItem: () => null })).toEqual([]);
  });
});
