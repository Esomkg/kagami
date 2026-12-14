"use client";

import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import type { Mood } from "@/lib/mascot";

const SKIN = "#ffe8dc";
const HAIR_DARK = "#2a1f4d";

/** Kagami 鏡: an original chibi mirror spirit (hand-drawn SVG, no third-party art). */
export function Mascot({
  mood,
  line,
  size = 96,
  showLine = true,
}: {
  mood: Mood;
  line?: string;
  size?: number;
  showLine?: boolean;
}) {
  const still = useReducedMotion();
  const arms =
    mood === "happy" || mood === "love"
      ? "up"
      : mood === "search"
        ? "mirror"
        : "down";
  return (
    <div
      className="pointer-events-none relative flex items-end gap-2"
      style={{ height: size * 1.12 }}
    >
      <AnimatePresence mode="wait">
        {showLine && line && (
          <motion.p
            key={line}
            role="status"
            initial={{ opacity: 0, y: 6, scale: 0.9 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -4 }}
            className={`relative mb-[45%] w-max max-w-44 lg:absolute lg:bottom-full lg:left-[15%] lg:mb-1 lg:rounded-bl-sm lg:rounded-br-2xl ${
              mood === "idle" ? "max-lg:hidden" : ""
            } rounded-2xl rounded-br-sm border border-white/10 bg-ink-3/90 px-3 py-1.5 text-xs leading-snug text-moon/80 shadow-lg backdrop-blur`}
          >
            {line}
          </motion.p>
        )}
      </AnimatePresence>
      <motion.svg
        aria-hidden
        width={size}
        height={size * 1.12}
        viewBox="0 0 160 180"
        className="shrink-0 overflow-visible drop-shadow-[0_8px_18px_rgb(139_124_246/0.35)]"
      >
        <defs>
          <linearGradient id="k-hair" x1="0" y1="0" x2="0.3" y2="1">
            <stop offset="0" stopColor="#4b3a8f" />
            <stop offset="0.6" stopColor="#8b7cf6" />
            <stop offset="1" stopColor="#ff8fb8" />
          </linearGradient>
          <linearGradient id="k-robe" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#fff4f8" />
            <stop offset="1" stopColor="#ffc6da" />
          </linearGradient>
          <radialGradient id="k-iris" cx="0.5" cy="0.35" r="0.7">
            <stop offset="0" stopColor="#ffb3cf" />
            <stop offset="0.45" stopColor="#8b7cf6" />
            <stop offset="1" stopColor="#2a1f4d" />
          </radialGradient>
          <radialGradient id="k-glass" cx="0.35" cy="0.3" r="0.8">
            <stop offset="0" stopColor="#ffffff" />
            <stop offset="0.5" stopColor="#d9d2ff" />
            <stop offset="1" stopColor="#8b7cf6" />
          </radialGradient>
        </defs>

        {/* floor shadow breathes with the float */}
        <motion.ellipse
          cx="80"
          cy="172"
          rx="34"
          ry="5"
          fill="#000"
          opacity="0.35"
          animate={
            still
              ? undefined
              : { scaleX: [1, 0.82, 1], opacity: [0.35, 0.22, 0.35] }
          }
          style={{ originX: "80px", originY: "172px" }}
          transition={{ duration: 3, repeat: Infinity, ease: "easeInOut" }}
        />

        <motion.g
          animate={
            still
              ? undefined
              : mood === "happy" || mood === "love"
                ? { y: [0, -14, 0, -8, 0] }
                : mood === "sad" || mood === "error"
                  ? { y: [2, 4, 2] }
                  : { y: [0, -6, 0] }
          }
          transition={{
            duration: mood === "happy" || mood === "love" ? 1.1 : 3,
            repeat: Infinity,
            ease: "easeInOut",
          }}
        >
          {/* back hair */}
          <path
            d="M34 70 C30 120 40 150 52 156 L108 156 C120 150 130 120 126 70 Z"
            fill={HAIR_DARK}
          />
          <path
            d="M38 78 C36 118 44 140 54 150 L64 120 Z M122 78 C124 118 116 140 106 150 L96 120 Z"
            fill="url(#k-hair)"
            opacity="0.9"
          />

          {/* robe with obi */}
          <path
            d="M56 118 L104 118 L114 164 C100 170 60 170 46 164 Z"
            fill="url(#k-robe)"
          />
          <path
            d="M80 118 L70 140 M80 118 L90 140"
            stroke="#e84a86"
            strokeWidth="2"
            fill="none"
          />
          <rect x="52" y="138" width="56" height="9" rx="3" fill="#8b7cf6" />
          <circle cx="80" cy="142.5" r="3.5" fill="#ff8fb8" />

          {/* arms */}
          <motion.g
            animate={{
              rotate: arms === "up" ? -140 : arms === "mirror" ? -55 : 0,
            }}
            style={{ originX: "58px", originY: "124px" }}
            transition={{ type: "spring", stiffness: 160, damping: 12 }}
          >
            <path
              d="M58 122 C48 132 44 144 46 152"
              stroke="#ffd1e1"
              strokeWidth="10"
              strokeLinecap="round"
              fill="none"
            />
            <circle cx="46" cy="153" r="5" fill={SKIN} />
          </motion.g>
          <motion.g
            animate={{ rotate: arms === "up" ? 140 : 0 }}
            style={{ originX: "102px", originY: "124px" }}
            transition={{ type: "spring", stiffness: 160, damping: 12 }}
          >
            <path
              d="M102 122 C112 132 116 144 114 152"
              stroke="#ffd1e1"
              strokeWidth="10"
              strokeLinecap="round"
              fill="none"
            />
            <circle cx="114" cy="153" r="5" fill={SKIN} />
          </motion.g>

          {/* hand mirror: held up and glowing while searching */}
          <motion.g
            initial={false}
            animate={
              arms === "mirror"
                ? {
                    x: -6,
                    y: -40,
                    rotate: still ? -15 : [-15, 10, -15],
                    opacity: 1,
                  }
                : { x: 0, y: 0, rotate: 0, opacity: arms === "up" ? 0 : 1 }
            }
            transition={
              arms === "mirror"
                ? { rotate: { duration: 1.6, repeat: Infinity } }
                : { duration: 0.3 }
            }
            style={{ originX: "34px", originY: "150px" }}
          >
            <rect x="31" y="150" width="6" height="18" rx="3" fill="#8b7cf6" />
            <circle cx="34" cy="142" r="12" fill="#4b3a8f" />
            <circle cx="34" cy="142" r="9" fill="url(#k-glass)" />
            {arms === "mirror" && (
              <motion.circle
                cx="34"
                cy="142"
                r="9"
                fill="none"
                stroke="#fff"
                strokeWidth="2"
                style={{ originX: "34px", originY: "142px" }}
                animate={{ scale: [1, 2.2], opacity: [0.8, 0] }}
                transition={{ duration: 1.2, repeat: Infinity }}
              />
            )}
          </motion.g>

          {/* head */}
          <ellipse cx="80" cy="76" rx="44" ry="42" fill={SKIN} />

          {/* eyes: blink every few seconds, squeeze shut when happy */}
          {mood === "happy" || mood === "love" ? (
            <g
              stroke={HAIR_DARK}
              strokeWidth="4"
              strokeLinecap="round"
              fill="none"
            >
              <path d="M54 82 Q62 72 70 82" />
              <path d="M90 82 Q98 72 106 82" />
            </g>
          ) : (
            <motion.g
              animate={still ? undefined : { scaleY: [1, 1, 0.1, 1] }}
              transition={{
                duration: 4.2,
                times: [0, 0.92, 0.96, 1],
                repeat: Infinity,
              }}
              style={{ originY: "84px" }}
            >
              {[62, 98].map((x) => (
                <g key={x}>
                  <ellipse
                    cx={x}
                    cy="84"
                    rx="9.5"
                    ry={mood === "sad" || mood === "error" ? 10 : 12}
                    fill="url(#k-iris)"
                  />
                  <ellipse
                    cx={x}
                    cy="84"
                    rx="9.5"
                    ry={mood === "sad" || mood === "error" ? 10 : 12}
                    fill="none"
                    stroke={HAIR_DARK}
                    strokeWidth="2"
                  />
                  <motion.g
                    animate={
                      mood === "search" && !still
                        ? { x: [-2, 3, -2] }
                        : { x: 0 }
                    }
                    transition={{ duration: 1.6, repeat: Infinity }}
                  >
                    <circle cx={x - 3} cy="79" r="3.6" fill="#fff" />
                    <circle
                      cx={x + 3.5}
                      cy="89"
                      r="1.6"
                      fill="#fff"
                      opacity="0.9"
                    />
                  </motion.g>
                </g>
              ))}
            </motion.g>
          )}

          {/* brows */}
          <g
            stroke={HAIR_DARK}
            strokeWidth="2.5"
            strokeLinecap="round"
            opacity="0.7"
          >
            {mood === "sad" || mood === "error" ? (
              <>
                <path d="M54 66 L68 70" />
                <path d="M106 66 L92 70" />
              </>
            ) : mood === "search" ? (
              <>
                <path d="M54 68 L68 65" />
                <path d="M92 65 L106 68" />
              </>
            ) : null}
          </g>

          {/* blush */}
          <ellipse
            cx="50"
            cy="98"
            rx="8"
            ry="4"
            fill="#ff8fb8"
            opacity={mood === "love" ? 0.85 : 0.45}
          />
          <ellipse
            cx="110"
            cy="98"
            rx="8"
            ry="4"
            fill="#ff8fb8"
            opacity={mood === "love" ? 0.85 : 0.45}
          />

          {/* mouth */}
          {mood === "happy" || mood === "love" ? (
            <path
              d="M72 98 Q80 110 88 98 Z"
              fill="#e84a86"
              stroke={HAIR_DARK}
              strokeWidth="1.5"
              strokeLinejoin="round"
            />
          ) : mood === "search" ? (
            <ellipse
              cx="80"
              cy="102"
              rx="3"
              ry="3.6"
              fill="#e84a86"
              stroke={HAIR_DARK}
              strokeWidth="1.5"
            />
          ) : mood === "sad" || mood === "error" ? (
            <path
              d="M73 104 Q76.5 100 80 104 Q83.5 100 87 104"
              stroke={HAIR_DARK}
              strokeWidth="2"
              fill="none"
              strokeLinecap="round"
            />
          ) : (
            <path
              d="M74 100 Q80 105 86 100"
              stroke={HAIR_DARK}
              strokeWidth="2"
              fill="none"
              strokeLinecap="round"
            />
          )}

          {/* bangs and side locks */}
          <path
            d="M34 74 C30 36 58 24 80 24 C104 24 132 36 126 74 C120 62 114 54 108 50 C106 60 100 66 96 68 C96 58 92 50 88 46 C84 56 74 64 64 66 C68 58 68 52 66 48 C58 56 46 64 34 74 Z"
            fill="url(#k-hair)"
          />
          <path
            d="M36 70 C32 92 36 108 42 118 C44 100 44 86 46 74 Z"
            fill="url(#k-hair)"
          />
          <path
            d="M124 70 C128 92 124 108 118 118 C116 100 116 86 114 74 Z"
            fill="url(#k-hair)"
          />
          <path
            d="M60 34 C70 30 82 30 90 32"
            stroke="#fff"
            strokeWidth="3"
            strokeLinecap="round"
            opacity="0.35"
            fill="none"
          />

          {/* sakura hairpin with a tiny mirror charm */}
          <g transform="translate(114 40)">
            {[0, 72, 144, 216, 288].map((r) => (
              <ellipse
                key={r}
                cx="0"
                cy="-6"
                rx="4"
                ry="6.5"
                fill="#ff8fb8"
                transform={`rotate(${r})`}
              />
            ))}
            <circle r="3" fill="#fff4f8" />
          </g>

          {/* sweat drop when things go wrong */}
          {(mood === "sad" || mood === "error") && (
            <motion.path
              d="M118 62 C122 70 124 74 120 77 C116 80 112 76 114 72 Z"
              fill="#9fd8ff"
              animate={
                still ? undefined : { y: [0, 4, 0], opacity: [1, 0.6, 1] }
              }
              transition={{ duration: 1.4, repeat: Infinity }}
            />
          )}
        </motion.g>

        {/* sparkles and hearts */}
        <AnimatePresence>
          {(mood === "happy" || mood === "love") &&
            [
              [22, 40, 0],
              [140, 30, 0.25],
              [146, 96, 0.5],
              [14, 104, 0.75],
            ].map(([x, y, d]) => (
              <motion.text
                key={`${mood}-${x}`}
                x={x}
                y={y}
                fontSize={mood === "love" ? 18 : 16}
                fill={mood === "love" ? "#ff8fb8" : "#fff4b8"}
                textAnchor="middle"
                initial={{ opacity: 0, scale: 0 }}
                animate={
                  still
                    ? { opacity: 1, scale: 1 }
                    : {
                        opacity: [0, 1, 0],
                        scale: [0.4, 1.1, 0.4],
                        y: [0, -10, -16],
                      }
                }
                exit={{ opacity: 0 }}
                transition={{ duration: 1.4, delay: d, repeat: Infinity }}
              >
                {mood === "love" ? "♥" : "✦"}
              </motion.text>
            ))}
        </AnimatePresence>
      </motion.svg>
    </div>
  );
}
