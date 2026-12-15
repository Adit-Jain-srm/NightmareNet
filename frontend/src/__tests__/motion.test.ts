import { describe, expect, it } from "vitest";
import { landingSectionEntrance } from "@/lib/motion";

describe("landing section entrance preset", () => {
  it("keeps the shared fade, upward offset, viewport margin, and one-time reveal", () => {
    expect(landingSectionEntrance).toEqual({
      initial: { opacity: 0, y: 30 },
      whileInView: { opacity: 1, y: 0 },
      viewport: { once: true, margin: "-100px" },
    });
  });
});
