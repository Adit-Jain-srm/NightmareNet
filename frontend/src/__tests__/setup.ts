import "@testing-library/jest-dom";
import React from "react";
import { vi } from "vitest";

// jsdom stubs used by theme / responsive hooks
Object.defineProperty(window, "matchMedia", {
  writable: true,
  value: vi.fn().mockImplementation((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addListener: vi.fn(),
    removeListener: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    dispatchEvent: vi.fn(),
  })),
});

class ResizeObserverMock {
  observe = vi.fn();
  unobserve = vi.fn();
  disconnect = vi.fn();
}
Object.defineProperty(window, "ResizeObserver", {
  writable: true,
  value: ResizeObserverMock,
});

class IntersectionObserverMock {
  readonly root = null;
  readonly rootMargin = "";
  readonly thresholds: number[] = [];
  observe = vi.fn();
  unobserve = vi.fn();
  disconnect = vi.fn();
  takeRecords = vi.fn(() => []);
  constructor(callback?: IntersectionObserverCallback) {
    void callback;
  }
}
Object.defineProperty(window, "IntersectionObserver", {
  writable: true,
  configurable: true,
  value: IntersectionObserverMock,
});

/** Strip animation-only props so motion.* renders as plain DOM in tests. */
function stripMotionProps(props: Record<string, unknown>): Record<string, unknown> {
  const {
    initial: _i,
    animate: _a,
    exit: _e,
    transition: _t,
    whileHover: _wh,
    whileTap: _wt,
    whileFocus: _wf,
    whileInView: _wiv,
    variants: _v,
    layout: _l,
    layoutId: _lid,
    drag: _d,
    dragConstraints: _dc,
    onAnimationComplete: _oac,
    ...rest
  } = props;
  return rest;
}

function createMotionTag(tag: string) {
  return React.forwardRef(function MotionMock(
    props: Record<string, unknown> & { children?: React.ReactNode },
    ref: React.Ref<Element>
  ) {
    const { children, ...rest } = props;
    return React.createElement(tag, { ...stripMotionProps(rest), ref }, children);
  });
}

const motionValue = (initial: unknown = 0) => {
  let current = initial;
  return {
    get: () => current,
    set: (v: unknown) => {
      current = v;
    },
    on: vi.fn(),
    onChange: vi.fn(),
    destroy: vi.fn(),
  };
};

const motionMock = new Proxy(
  {},
  {
    get: (_target, prop: string | symbol) => {
      if (typeof prop !== "string") return undefined;
      return createMotionTag(prop);
    },
  },
);

vi.mock("framer-motion", () => ({
  AnimatePresence: ({ children }: { children?: React.ReactNode }) => children ?? null,
  LazyMotion: ({ children }: { children?: React.ReactNode }) => children ?? null,
  motion: motionMock,
  m: motionMock,
  useReducedMotion: () => false,
  useAnimation: () => ({
    start: vi.fn(),
    stop: vi.fn(),
    set: vi.fn(),
  }),
  useInView: () => true,
  useScroll: () => ({
    scrollY: motionValue(0),
    scrollYProgress: motionValue(0),
    scrollX: motionValue(0),
    scrollXProgress: motionValue(0),
  }),
  useMotionValue: (initial: unknown = 0) => motionValue(initial),
  useMotionValueEvent: vi.fn(),
  useTransform: (_v: unknown, _i: unknown, output?: unknown) => {
    if (typeof output === "function") {
      return motionValue(output(0));
    }
    if (Array.isArray(output)) {
      return motionValue(output[0]);
    }
    return motionValue(output ?? 0);
  },
  useSpring: (v: unknown) => (typeof v === "object" && v !== null ? v : motionValue(v)),
  animate: vi.fn(),
  Reorder: {
    Group: createMotionTag("ul"),
    Item: createMotionTag("li"),
  },
}));
