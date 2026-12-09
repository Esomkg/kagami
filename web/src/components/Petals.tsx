"use client";

import { useEffect, useState } from "react";

type Petal = { left: number; delay: number; duration: number; drift: number; scale: number };

export function Petals({ count = 18 }: { count?: number }) {
  // generated after mount so server and client markup match
  const [petals, setPetals] = useState<Petal[]>([]);
  useEffect(() => {
    setPetals(
      Array.from({ length: count }, () => ({
        left: Math.random() * 100,
        delay: Math.random() * -20,
        duration: 12 + Math.random() * 14,
        drift: (Math.random() - 0.5) * 240,
        scale: 0.6 + Math.random() * 0.8,
      })),
    );
  }, [count]);
  return (
    <div aria-hidden>
      {petals.map((p, i) => (
        <span
          key={i}
          className="petal"
          style={
            {
              left: `${p.left}vw`,
              animationDelay: `${p.delay}s`,
              animationDuration: `${p.duration}s`,
              scale: p.scale,
              "--drift": `${p.drift}px`,
            } as React.CSSProperties
          }
        />
      ))}
    </div>
  );
}
