"use client";

import { motion } from "framer-motion";
import { useCallback, useEffect, useRef, useState } from "react";

const EXAMPLES = [
  "rainy rooftop at night",
  "girl with a katana under cherry blossoms",
  "giant robot fighting in space",
  "volleyball match in a school gym",
  "a cozy bowl of ramen",
  "neon city skyline",
];

type Props = {
  initialQuery: string;
  busy: boolean;
  onText: (q: string) => void;
  onImage: (file: File) => void;
};

export function SearchBar({ initialQuery, busy, onText, onImage }: Props) {
  const [q, setQ] = useState(initialQuery);
  const [dragging, setDragging] = useState(false);
  const [preview, setPreview] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => setQ(initialQuery), [initialQuery]);
  useEffect(() => () => void (preview && URL.revokeObjectURL(preview)), [preview]);

  const pickImage = useCallback(
    (file: File | undefined | null) => {
      if (!file || !file.type.startsWith("image/")) return;
      setPreview(URL.createObjectURL(file));
      onImage(file);
    },
    [onImage],
  );

  // paste a screenshot anywhere on the page
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const item = Array.from(e.clipboardData?.items ?? []).find((i) => i.type.startsWith("image/"));
      if (item) pickImage(item.getAsFile());
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [pickImage]);

  return (
    <div className="w-full">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (q.trim()) {
            setPreview(null);
            onText(q.trim());
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          pickImage(e.dataTransfer.files[0]);
        }}
        className={`relative flex items-center gap-2 rounded-2xl border bg-ink-2/80 p-2 pl-4 shadow-[0_0_60px_-15px] shadow-sakura/40 backdrop-blur transition ${
          dragging ? "border-sakura ring-4 ring-sakura/30" : "border-white/10 focus-within:border-sakura/60"
        }`}
      >
        {preview ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={preview} alt="your screenshot" className="h-10 w-16 rounded-md object-cover" />
        ) : (
          <span className="font-jp text-xl text-sakura" aria-hidden>
            鏡
          </span>
        )}
        <input
          aria-label="Describe a scene"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder={dragging ? "Drop the screenshot…" : "Describe a scene, or drop / paste a screenshot"}
          className="min-w-0 flex-1 bg-transparent py-3 text-lg outline-none placeholder:text-moon/40"
          maxLength={300}
        />
        <input
          ref={fileInput}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          className="hidden"
          data-testid="file-input"
          onChange={(e) => {
            pickImage(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        <button
          type="button"
          onClick={() => fileInput.current?.click()}
          title="Search with a screenshot"
          className="rounded-xl px-3 py-3 text-moon/70 transition hover:bg-white/5 hover:text-moon"
        >
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden>
            <rect x="3" y="5" width="18" height="14" rx="2" />
            <circle cx="9" cy="10" r="1.6" />
            <path d="m21 16-5-5-8 8" />
          </svg>
          <span className="sr-only">Upload screenshot</span>
        </button>
        <motion.button
          whileTap={{ scale: 0.95 }}
          type="submit"
          disabled={busy || !q.trim()}
          className="rounded-xl bg-gradient-to-r from-sakura-deep to-dusk px-5 py-3 font-semibold text-white transition disabled:opacity-40"
        >
          {busy ? "Searching…" : "Search"}
        </motion.button>
      </form>
      <div className="scrollbar-none mt-3 flex gap-2 overflow-x-auto">
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            onClick={() => {
              setQ(ex);
              setPreview(null);
              onText(ex);
            }}
            className="shrink-0 rounded-full border border-white/10 px-3 py-1 text-sm text-moon/60 transition hover:border-sakura/50 hover:text-moon"
          >
            {ex}
          </button>
        ))}
      </div>
    </div>
  );
}
