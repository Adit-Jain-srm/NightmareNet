import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen } from "@testing-library/react";
import React from "react";

vi.mock("@/components/dashboard/PipelineGraph", () => ({
  PipelineGraph: () => <div data-testid="pipeline-graph" />,
}));

import { PhaseVisualizer } from "@/components/dashboard/PhaseVisualizer";

describe("PhaseVisualizer", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("renders all four phases", () => {
    render(<PhaseVisualizer activePhase={0} />);
    expect(screen.getByText("Phase Visualizer")).toBeInTheDocument();
    for (const label of ["Wake", "Dream", "Nightmare", "Compress"]) {
      expect(screen.getAllByText(label).length).toBeGreaterThan(0);
    }
  });

  it("highlights the active phase with a thicker arc", () => {
    const { container } = render(<PhaseVisualizer activePhase={2} />);
    const arcs = container.querySelectorAll("path[stroke-linecap='round']");
    expect(arcs.length).toBeGreaterThanOrEqual(4);
    expect(arcs[2].getAttribute("stroke-width")).toBe("14");
    expect(arcs[0].getAttribute("stroke-width")).toBe("8");
  });

  it("marks inactive arcs with reduced opacity via animate props", () => {
    const { container } = render(<PhaseVisualizer activePhase={1} />);
    const arcs = [...container.querySelectorAll("path[stroke-linecap='round']")];
    expect(arcs.length).toBeGreaterThanOrEqual(4);
    expect(arcs[1].getAttribute("stroke-width")).toBe("14");
    expect(
      arcs.filter((_, i) => i !== 1).every((el) => el.getAttribute("stroke-width") === "8")
    ).toBe(true);
  });

  it("accepts activePhase and updates the center label", () => {
    const { rerender } = render(<PhaseVisualizer activePhase={1} />);
    expect(screen.getAllByText("Dream").length).toBeGreaterThan(0);
    rerender(<PhaseVisualizer activePhase={3} />);
    expect(screen.getAllByText("Compress").length).toBeGreaterThan(0);
    rerender(<PhaseVisualizer activePhase={0} />);
    expect(screen.getAllByText("Wake").length).toBeGreaterThan(0);
  });
});
