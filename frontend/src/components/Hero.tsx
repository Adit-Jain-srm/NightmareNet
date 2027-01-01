"use client";

import { useEffect, useState, useRef, useSyncExternalStore } from "react";
import { motion } from "framer-motion";
import { ChevronDown, ArrowRight, Zap, LayoutDashboard } from "lucide-react";
import Logo from "./Logo";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";

gsap.registerPlugin(useGSAP);

const WORDS = ["Dream", "Nightmare", "Compress", "Evolve"];

const REDUCED_MOTION_QUERY = "(prefers-reduced-motion: reduce)";

function subscribeToReducedMotion(onChange: () => void): () => void {
  const query = window.matchMedia(REDUCED_MOTION_QUERY);
  query.addEventListener("change", onChange);
  return () => query.removeEventListener("change", onChange);
}

function getReducedMotionSnapshot(): boolean {
  return window.matchMedia(REDUCED_MOTION_QUERY).matches;
}

function getReducedMotionServerSnapshot(): boolean {
  return false;
}

/**
 * Subscribes to the reduced-motion media query so the preference is applied
 * immediately when a visitor changes it, rather than only on mount.
 */
function usePrefersReducedMotion(): boolean {
  return useSyncExternalStore(
    subscribeToReducedMotion,
    getReducedMotionSnapshot,
    getReducedMotionServerSnapshot,
  );
}

function useTypewriter(words: string[], enabled: boolean, speed = 100, pause = 2000) {
  const [text, setText] = useState(words[0]);
  const [wordIdx, setWordIdx] = useState(0);
  const [charIdx, setCharIdx] = useState(words[0].length - 1);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    if (!enabled) return;

    const word = words[wordIdx];
    const timeout = deleting ? speed / 2 : speed;

    const timer = setTimeout(() => {
      if (!deleting) {
        setText(word.slice(0, charIdx + 1));
        if (charIdx + 1 === word.length) {
          setTimeout(() => setDeleting(true), pause);
        } else {
          setCharIdx(charIdx + 1);
        }
      } else {
        setText(word.slice(0, charIdx));
        if (charIdx === 0) {
          setDeleting(false);
          setWordIdx((wordIdx + 1) % words.length);
        } else {
          setCharIdx(charIdx - 1);
        }
      }
    }, timeout);

    return () => clearTimeout(timer);
  }, [charIdx, deleting, enabled, wordIdx, words, speed, pause]);

  return enabled ? text : words[0];
}

const phases = [
  { label: "Wake", color: "text-success", bg: "bg-success/10", border: "border-success/20" },
  { label: "Dream", color: "text-dream", bg: "bg-dream/10", border: "border-dream/20" },
  { label: "Nightmare", color: "text-nightmare", bg: "bg-nightmare/10", border: "border-nightmare/20" },
  { label: "Compress", color: "text-neural", bg: "bg-neural/10", border: "border-neural/20" },
];

const stats = [
  { value: "250+", label: "Tests Passing" },
  { value: "4", label: "Training Phases" },
  { value: "7", label: "API Endpoints" },
  { value: "< 50ms", label: "Avg Latency" },
];

export default function Hero() {
  const prefersReducedMotion = usePrefersReducedMotion();
  const typedWord = useTypewriter(WORDS, !prefersReducedMotion, 80, 2500);
  const containerRef = useRef<HTMLDivElement>(null);

  const scrollIndicatorClass =
    "hero-scroll-indicator absolute bottom-8 z-10 flex flex-col items-center gap-2" +
    (prefersReducedMotion ? "" : " hero-scroll-hint");

  useGSAP(() => {
    if (prefersReducedMotion) return;

    gsap.to(".hero-orb-1", {
      x: 18, y: -12, duration: 5, ease: "sine.inOut", repeat: 1, yoyo: true,
    });
    gsap.to(".hero-orb-2", {
      x: -14, y: 9, duration: 5, delay: 0.15, ease: "sine.inOut", repeat: 1, yoyo: true,
    });
    gsap.to(".hero-orb-3", {
      x: 10, y: 16, duration: 5, delay: 0.3, ease: "sine.inOut", repeat: 1, yoyo: true,
    });
  }, { scope: containerRef, dependencies: [prefersReducedMotion], revertOnUpdate: true });

  const entrance = (y: number) => prefersReducedMotion
    ? { initial: false as const, animate: { y: 0, opacity: 1 } }
    : { initial: { y, opacity: 1 }, animate: { y: 0, opacity: 1 } };

  return (
    <section
      ref={containerRef}
      aria-labelledby="hero-heading"
      className="relative min-h-screen flex flex-col items-center justify-center px-6 overflow-hidden"
    >
      {/* Ambient gradient orbs */}
      <div className="hero-orb-1 absolute top-1/4 left-1/4 w-[500px] h-[500px] bg-dream/[0.04] rounded-full blur-[120px] pointer-events-none" />
      <div className="hero-orb-2 absolute bottom-1/4 right-1/4 w-[400px] h-[400px] bg-nightmare/[0.03] rounded-full blur-[120px] pointer-events-none" />
      <div className="hero-orb-3 absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[600px] h-[600px] bg-neural/[0.02] rounded-full blur-[150px] pointer-events-none" />

      {/* Logo with glow */}
      <motion.div
        {...(prefersReducedMotion
          ? { initial: false }
          : { initial: { scale: 0.92, opacity: 1 }, animate: { scale: 1, opacity: 1 } })}
        transition={{ duration: 0.65, ease: [0.16, 1, 0.3, 1] }}
        className="relative z-10 mb-8"
      >
        <div className="relative">
          <Logo size="xl" showText={false} animated={!prefersReducedMotion} />
          <div className="absolute inset-0 bg-neural/15 rounded-full blur-xl" />
        </div>
      </motion.div>

      {/* Title */}
      <motion.h1
        id="hero-heading"
        {...entrance(24)}
        transition={{ duration: 0.65, delay: 0.08, ease: [0.16, 1, 0.3, 1] }}
        className="relative z-10 text-5xl md:text-7xl lg:text-8xl font-black text-center tracking-[-0.04em] leading-[0.9]"
      >
        <span className="text-gradient-dream">Nightmare</span>
        <span className="text-text">Net</span>
      </motion.h1>

      {/* Subtitle with typewriter */}
      <motion.div
        {...entrance(20)}
        transition={{ duration: 0.65, delay: 0.16, ease: [0.16, 1, 0.3, 1] }}
        className="relative z-10 mt-6 text-center"
      >
        <p className="text-lg md:text-xl text-text-dim max-w-2xl leading-relaxed">
          Autonomous AI Self-Improvement through
        </p>
        <p className="text-2xl md:text-3xl font-bold mt-2 h-10" aria-hidden="true">
          <span className="text-gradient-neural">{typedWord}</span>
          <span className="text-neural animate-cursor-blink ml-0.5">|</span>
        </p>
        <span className="sr-only">Dream, Nightmare, Compress, and Evolve.</span>
        <p className="text-sm text-slate-400 mt-3 max-w-lg mx-auto">
          Force neural networks to learn invariant structures — not memorize patterns.
        </p>
      </motion.div>

      {/* CTA Buttons */}
      <motion.div
        {...entrance(16)}
        transition={{ duration: 0.55, delay: 0.24 }}
        className="relative z-10 mt-10 flex flex-wrap items-center justify-center gap-4"
      >
        <a href="/dashboard" className="btn-primary">
          <LayoutDashboard aria-hidden="true" className="w-4 h-4 relative z-10" />
          <span className="relative z-10">Launch Dashboard</span>
        </a>
        <a href="#playground" className="btn-ghost">
          <Zap aria-hidden="true" className="w-4 h-4" />
          Try Playground
        </a>
        <a href="#architecture" className="btn-ghost">
          How It Works
          <ArrowRight aria-hidden="true" className="w-4 h-4" />
        </a>
      </motion.div>

      {/* Phase pills */}
      <motion.div
        {...entrance(0)}
        transition={{ delay: 0.32, duration: 0.6 }}
        className="relative z-10 mt-14 flex flex-wrap justify-center gap-2.5"
      >
        {phases.map((phase, i) => (
          <motion.span
            key={phase.label}
            {...(prefersReducedMotion
              ? { initial: false }
              : { initial: { scale: 0.85, opacity: 1 }, animate: { scale: 1, opacity: 1 } })}
            transition={{ delay: 0.36 + i * 0.04, type: "spring", stiffness: 400, damping: 20 }}
            className={`px-4 py-1.5 rounded-full text-xs font-mono font-semibold ${phase.color} ${phase.bg} border ${phase.border} cursor-default`}
          >
            {phase.label}
          </motion.span>
        ))}
      </motion.div>

      {/* Stats row */}
      <motion.div
        {...entrance(12)}
        transition={{ delay: 0.4, duration: 0.55 }}
        className="relative z-10 mt-16 grid grid-cols-2 sm:grid-cols-4 gap-4 max-w-2xl w-full"
      >
        {stats.map((stat) => (
          <div
            key={stat.label}
            className="text-center p-3 rounded-xl bg-black/[0.02] dark:bg-white/[0.02] border border-black/[0.06] dark:border-white/[0.04]"
          >
            <p className="text-lg font-bold font-mono text-gradient-neural">
              {stat.value}
            </p>
            <p className="text-[10px] text-slate-400 uppercase tracking-wider mt-0.5">
              {stat.label}
            </p>
          </div>
        ))}
      </motion.div>

      {/* Scroll indicator */}
      <motion.div
        {...(prefersReducedMotion
          ? { initial: false }
          : { initial: { opacity: 1 }, animate: { opacity: 1 } })}
        transition={{ delay: 0.55, duration: 0.5 }}
        aria-hidden="true"
        className={scrollIndicatorClass}
      >
        <span className="text-[10px] font-mono text-slate-400 uppercase tracking-widest">
          Scroll
        </span>
        <ChevronDown aria-hidden="true" className="w-4 h-4 text-slate-400" />
      </motion.div>
    </section>
  );
}
