import { describe, expect, it, vi } from "vitest";
import { API_BASE, imageUrl, sceneLink, search } from "./api";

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
    expect(fetchMock.mock.calls[0][0]).toBe(`${API_BASE}/search?q=rainy+rooftop&k=24&genre=Action&year_min=2010`);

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
