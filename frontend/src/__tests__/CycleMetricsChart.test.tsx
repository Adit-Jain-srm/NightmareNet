import { describe, it, expect, vi } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { render, screen, within, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";

vi.mock("@/components/dashboard/PipelineGraph", () => ({
  PipelineGraph: () => <div data-testid="pipeline-graph" />,
}));

import {
  CycleMetricsChart,
  type RunCycleSeries,
} from "@/components/dashboard/CycleMetricsChart";
import { PhaseVisualizer } from "@/components/dashboard/PhaseVisualizer";

const RUN_ALPHA: RunCycleSeries = {
  runId: "run-alpha",
  label: "alpha-wikitext",
  metricName: "Robustness AUC",
  unit: "score",
  sourceUrl: "/api/v1/pipelines/run-alpha/report",
  sourceLabel: "run-alpha/report",
  isDemo: false,
  points: [
    { cycle: 1, value: 0.45, phase: "wake" },
    { cycle: 2, value: 0.55, phase: "dream" },
    { cycle: 3, value: null, phase: "nightmare" },
    { cycle: 4, value: 0.72, phase: "compress" },
    { cycle: 5, value: 0.78, phase: "compress", provisional: true },
  ],
};

const RUN_BETA: RunCycleSeries = {
  runId: "run-beta",
  label: "beta-agnews",
  metricName: "Perplexity",
  unit: "ppl",
  sourceUrl: "/api/v1/pipelines/run-beta/report",
  sourceLabel: "run-beta/report",
  isDemo: true,
  points: [
    { cycle: 1, value: 18.2, phase: "wake" },
    { cycle: 2, value: null, phase: "dream" },
    { cycle: 3, value: 14.5, phase: "nightmare" },
    { cycle: 4, value: 12.1, phase: "compress" },
  ],
};

describe("CycleMetricsChart", () => {
  it("breaks line segments across missing cycles and marks provisional points", () => {
    render(<CycleMetricsChart series={RUN_ALPHA} />);

    // Cycles 1-2 form segment 1, cycle 3 is null (gap), cycles 4-5 form segment 2.
    const segments = screen.getAllByTestId("cycle-metrics-segment");
    expect(segments).toHaveLength(2);
    expect(screen.getByTestId("missing-cycle-3")).toBeInTheDocument();

    const provisionalPoint = screen
      .getByTestId("cycle-metrics-svg")
      .querySelector('[data-cycle="5"]');
    expect(provisionalPoint).toHaveAttribute("data-status", "provisional");

    expect(screen.getByText("Provisional (1)")).toBeInTheDocument();
    expect(screen.getByText("Missing gap (1)")).toBeInTheDocument();

    // Non-demo run must not display demo badge.
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();

    // Source link points to alpha artifact.
    const link = screen.getByRole("link", { name: "run-alpha/report" });
    expect(link).toHaveAttribute("href", "/api/v1/pipelines/run-alpha/report");
  });

  it("renders demo data badge when isDemo is true", () => {
    render(<CycleMetricsChart series={RUN_BETA} />);
    expect(screen.getByText("Demo data")).toBeInTheDocument();
    expect(screen.getByText("ppl")).toBeInTheDocument();
  });

  it("toggles to an accessible table view with explicit missing and provisional labels", async () => {
    const user = userEvent.setup();
    render(<CycleMetricsChart series={RUN_ALPHA} />);

    await user.click(screen.getByRole("button", { name: "table" }));

    const table = screen.getByTestId("cycle-metrics-table");
    expect(table).toBeInTheDocument();
    expect(screen.queryByTestId("cycle-metrics-svg")).not.toBeInTheDocument();

    expect(within(table).getByText("Cycle 3")).toBeInTheDocument();
    expect(within(table).getByText("Missing (gap)")).toBeInTheDocument();
    expect(within(table).getByText("missing")).toBeInTheDocument();
    expect(within(table).getByText("provisional")).toBeInTheDocument();
    expect(within(table).getAllByText("measured")).toHaveLength(3);
  });

  it("handles an empty cycle series gracefully", () => {
    const empty: RunCycleSeries = {
      runId: "empty-run",
      label: "empty",
      metricName: "Robustness AUC",
      unit: "score",
      sourceUrl: "/api/v1/pipelines/empty/report",
      points: [],
    };
    render(<CycleMetricsChart series={empty} />);
    expect(
      screen.getByText("No cycle measurements available for this run."),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("cycle-metrics-svg")).not.toBeInTheDocument();
  });

  it("does not emit NaN or Infinity geometry when the value span overflows", () => {
    const extreme: RunCycleSeries = {
      runId: "extreme-run",
      label: "extreme",
      metricName: "Robustness AUC",
      unit: "score",
      sourceUrl: "/demo/extreme-metrics.json",
      points: [
        { cycle: 1, value: Number.MAX_VALUE },
        { cycle: 2, value: -Number.MAX_VALUE },
      ],
    };
    render(<CycleMetricsChart series={extreme} />);
    const svg = screen.getByTestId("cycle-metrics-svg");
    expect(svg.outerHTML).not.toContain("NaN");
    expect(svg.outerHTML).not.toContain("Infinity");
  });

  it("switches runs cleanly without carrying previous values forward", () => {
    const t0 = performance.now();
    const { rerender } = render(<CycleMetricsChart series={RUN_ALPHA} />);
    const initialMs = performance.now() - t0;

    expect(screen.getByTestId("cycle-metrics-summary").textContent).toContain("0.72 score");
    expect(screen.getByTestId("missing-cycle-3")).toBeInTheDocument();

    const t1 = performance.now();
    rerender(<CycleMetricsChart series={RUN_BETA} />);
    const switchMs = performance.now() - t1;

    // Beta has cycle 2 missing, NOT cycle 3, and none of Alpha's values remain.
    expect(screen.getByTestId("missing-cycle-2")).toBeInTheDocument();
    expect(screen.queryByTestId("missing-cycle-3")).not.toBeInTheDocument();
    const summaryText = screen.getByTestId("cycle-metrics-summary").textContent ?? "";
    expect(summaryText).toContain("18.2 ppl");
    expect(summaryText).toContain("cycle 2: missing");
    expect(summaryText).not.toContain("0.72");
    expect(summaryText).not.toContain("alpha-wikitext");

    const link = screen.getByRole("link", { name: "run-beta/report" });
    expect(link).toHaveAttribute("href", "/api/v1/pipelines/run-beta/report");

    // Log measured render times for review notes.
    console.info(
      `CycleMetricsChart render timing: initial=${initialMs.toFixed(2)}ms switch=${switchMs.toFixed(2)}ms`,
    );
  });
});

describe("PhaseVisualizer run selector integration", () => {
  it("updates series, summary, and source link when selecting another run", () => {
    render(<PhaseVisualizer activePhase={1} runs={[RUN_ALPHA, RUN_BETA]} />);

    const select = screen.getByLabelText("Run");
    expect(select).toHaveValue("run-alpha");
    expect(screen.getByRole("link", { name: "run-alpha/report" })).toHaveAttribute(
      "href",
      "/api/v1/pipelines/run-alpha/report",
    );

    fireEvent.change(select, { target: { value: "run-beta" } });

    expect(select).toHaveValue("run-beta");
    expect(screen.getByRole("link", { name: "run-beta/report" })).toHaveAttribute(
      "href",
      "/api/v1/pipelines/run-beta/report",
    );
    expect(screen.getByTestId("cycle-metrics-section")).toHaveAttribute(
      "data-run-id",
      "run-beta",
    );
    expect(screen.getByTestId("cycle-metrics-summary").textContent).toContain("beta-agnews");
    expect(screen.getByTestId("cycle-metrics-summary").textContent).not.toContain("alpha-wikitext");
  });

  it("resolves every demo run's source link to a bundled artifact", () => {
    render(<PhaseVisualizer activePhase={1} />);

    const select = screen.getByLabelText("Run");
    const optionValues = Array.from(select.querySelectorAll("option")).map(
      (option) => option.getAttribute("value") ?? "",
    );
    expect(optionValues.length).toBeGreaterThan(0);

    for (const runId of optionValues) {
      fireEvent.change(select, { target: { value: runId } });
      const link = screen.getByTestId("cycle-metrics-section").querySelector("a");
      expect(link).not.toBeNull();
      const href = link?.getAttribute("href") ?? "";
      expect(href.startsWith("/demo/")).toBe(true);

      const artifactPath = path.join(process.cwd(), "public", href.replace(/^\//, ""));
      expect(fs.existsSync(artifactPath)).toBe(true);
      const artifact = JSON.parse(fs.readFileSync(artifactPath, "utf-8"));
      expect(artifact.run_id).toBe(runId);
      expect(Array.isArray(artifact.cycles)).toBe(true);
      expect(artifact.cycles.length).toBeGreaterThan(0);
    }
  });
});
