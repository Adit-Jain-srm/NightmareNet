import type { MotionProps } from "framer-motion";

/** Shared one-time fade and upward entrance used by landing page sections. */
export const landingSectionEntrance = {
  initial: { opacity: 0, y: 30 },
  whileInView: { opacity: 1, y: 0 },
  viewport: { once: true, margin: "-100px" },
} satisfies Pick<MotionProps, "initial" | "whileInView" | "viewport">;
