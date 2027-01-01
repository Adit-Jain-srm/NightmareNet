"use client";

import { useId, useMemo, useState } from "react";
import { Badge } from "@/components/ui/Badge";

export interface CycleMetricPoint {
  cycle: number;
  /** Measured value, or null when missing (gaps are preserved, never filled forward). */
  value: number | null;
  /** Marks a preliminary measurement that may still update. */
  provisional?: boolean;
  /** Optional training phase label for additional context. */
  phase?: string;
}

export interface RunCycleSeries {
  runId: string;
  label: string;
  metricName: string;
  unit: string;
  /** Path or URL to the raw metrics artifact for this run. */
  sourceUrl: string;
  /** Optional display label for the raw metrics link. */
  sourceLabel?: string;
  /** When true, displays a visible demo-data badge. */
  isDemo?: boolean;
  points: CycleMetricPoint[];
}

export interface CycleMetricsChartProps {
  series: RunCycleSeries;
  className?: string;
}

function formatValue(value: number | null, unit: string): string {
  if (value === null || !Number.isFinite(value)) return "Missing";
  const formatted = Number.isInteger(value) ? String(value) : value.toFixed(3).replace(/\.?0+$/, "");
  return unit ? `${formatted} ${unit}` : formatted;
}

function pointStatus(point: CycleMetricPoint): "missing" | "provisional" | "measured" {
  if (point.value === null || !Number.isFinite(point.value)) return "missing";
  if (point.provisional) return "provisional";
  return "measured";
}

function buildTextSummary(series: RunCycleSeries, sortedPoints: CycleMetricPoint[]): string {
  if (sortedPoints.length === 0) {
    return `${series.label}: no cycle measurements recorded for ${series.metricName}.`;
  }
  const parts = sortedPoints.map((p) => {
    const status = pointStatus(p);
    if (status === "missing") return `cycle ${p.cycle}: missing`;
    const suffix = status === "provisional" ? " (provisional)" : "";
    return `cycle ${p.cycle}: ${formatValue(p.value, series.unit)}${suffix}`;
  });
  return `${series.label} — ${series.metricName} (${series.unit || "unitless"}): ${parts.join(", ")}. Source: ${series.sourceLabel ?? series.sourceUrl}.`;
}

export function CycleMetricsChart({ series, className = "" }: CycleMetricsChartProps) {
  const [view, setView] = useState<"chart" | "table">("chart");
  const titleId = useId();
  const descId = useId();

  const sortedPoints = useMemo(
    () => [...series.points].sort((a, b) => a.cycle - b.cycle),
    [series.points],
  );

  const summary = useMemo(
    () => buildTextSummary(series, sortedPoints),
    [series, sortedPoints],
  );

  const chartGeometry = useMemo(() => {
    const width = 460;
    const height = 160;
    const pad = { left: 46, right: 16, top: 16, bottom: 28 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;

    const validValues = sortedPoints
      .map((p) => p.value)
      .filter((v): v is number => v !== null && Number.isFinite(v));

    const minCycle = sortedPoints.length > 0 ? sortedPoints[0].cycle : 1;
    const maxCycle =
      sortedPoints.length > 0 ? sortedPoints[sortedPoints.length - 1].cycle : 1;
    const cycleSpan = Math.max(1, maxCycle - minCycle);

    const rawMin = validValues.length > 0 ? Math.min(...validValues) : 0;
    const rawMax = validValues.length > 0 ? Math.max(...validValues) : 1;
    // Derive the span from halved values so subtracting two extreme finite
    // values cannot overflow to Infinity.
    const halfSpan = rawMax / 2 - rawMin / 2;
    const valuePadding =
      rawMax === rawMin
        ? Math.max(0.1, Math.abs(rawMax) * 0.1 || 0.1)
        : Number.isFinite(halfSpan)
          ? halfSpan * 0.24
          : 0;
    let yMin = rawMin - valuePadding;
    let yMax = rawMax + valuePadding;
    let ySpan = Math.max(1e-6, yMax - yMin);
    // Reject geometry that overflowed into non-finite values so toY, the ticks,
    // and the markers never render NaN/Infinity coordinates.
    if (!Number.isFinite(ySpan) || !Number.isFinite(yMin) || !Number.isFinite(yMax)) {
      yMin = 0;
      yMax = 1;
      ySpan = 1;
    }

    const toX = (cycle: number) =>
      sortedPoints.length <= 1
        ? pad.left + innerW / 2
        : pad.left + ((cycle - minCycle) / cycleSpan) * innerW;

    const toY = (value: number) => {
      // Clamp into the axis range so an extreme input cannot overflow the
      // affine transform into Infinity/NaN coordinates.
      const clamped = Math.min(yMax, Math.max(yMin, value));
      return pad.top + (1 - (clamped - yMin) / ySpan) * innerH;
    };

    // Build contiguous line segments broken explicitly at every missing cycle.
    const segments: string[] = [];
    let current: string[] = [];
    for (const p of sortedPoints) {
      if (p.value === null || !Number.isFinite(p.value)) {
        if (current.length > 1) {
          segments.push(current.join(" "));
        }
        current = [];
        continue;
      }
      const cmd = current.length === 0 ? "M" : "L";
      current.push(`${cmd}${toX(p.cycle).toFixed(1)} ${toY(p.value).toFixed(1)}`);
    }
    if (current.length > 1) {
      segments.push(current.join(" "));
    }

    const yTicks = [yMin, yMin / 2 + yMax / 2, yMax].map((v) => ({
      value: v,
      y: toY(v),
    }));

    return { width, height, pad, innerH, segments, yTicks, toX, toY };
  }, [sortedPoints]);

  const missingCount = sortedPoints.filter((p) => pointStatus(p) === "missing").length;
  const provisionalCount = sortedPoints.filter((p) => pointStatus(p) === "provisional").length;

  return (
    <section
      aria-labelledby={titleId}
      className={`rounded-lg border border-white/[0.06] bg-white/[0.02] p-3 ${className}`.trim()}
      data-testid="cycle-metrics-section"
      data-run-id={series.runId}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h3 id={titleId} className="text-xs font-semibold text-slate-100">
              {series.metricName} by cycle
            </h3>
            {series.unit && (
              <span className="rounded bg-white/[0.05] px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                {series.unit}
              </span>
            )}
            {series.isDemo && (
              <Badge variant="warning" size="xs">
                Demo data
              </Badge>
            )}
          </div>
          <p className="mt-0.5 text-[11px] text-slate-400">
            Run: <span className="font-mono text-slate-200">{series.label}</span>
            {" · "}
            <a
              href={series.sourceUrl}
              className="font-mono text-neural underline decoration-neural/40 underline-offset-2 hover:decoration-neural focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-neural/60"
            >
              {series.sourceLabel ?? series.sourceUrl}
            </a>
          </p>
        </div>

        <div
          role="group"
          aria-label="Metrics display format"
          className="inline-flex shrink-0 items-center gap-0.5 rounded-md border border-white/[0.08] p-0.5"
        >
          {(["chart", "table"] as const).map((mode) => {
            const active = view === mode;
            return (
              <button
                key={mode}
                type="button"
                aria-pressed={active}
                onClick={() => setView(mode)}
                className={[
                  "cursor-pointer rounded px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide transition-colors",
                  active
                    ? "bg-white/[0.1] text-slate-100"
                    : "text-slate-400 hover:text-slate-200",
                ].join(" ")}
              >
                {mode}
              </button>
            );
          })}
        </div>
      </div>

      {view === "chart" ? (
        <figure className="mt-3">
          {sortedPoints.length === 0 ? (
            <p className="py-6 text-center text-[11px] text-slate-400">
              No cycle measurements available for this run.
            </p>
          ) : (
            <svg
              viewBox={`0 0 ${chartGeometry.width} ${chartGeometry.height}`}
              className="w-full"
              role="img"
              aria-labelledby={descId}
              data-testid="cycle-metrics-svg"
            >
              <title id={descId}>{summary}</title>

              {chartGeometry.yTicks.map((tick, i) => (
                <g key={i}>
                  <line
                    x1={chartGeometry.pad.left}
                    x2={chartGeometry.width - chartGeometry.pad.right}
                    y1={tick.y}
                    y2={tick.y}
                    stroke="rgba(255,255,255,0.06)"
                    strokeWidth="1"
                  />
                  <text
                    x={chartGeometry.pad.left - 6}
                    y={tick.y}
                    textAnchor="end"
                    dominantBaseline="middle"
                    fontSize="9"
                    fill="rgba(148,163,184,0.8)"
                    className="font-mono"
                  >
                    {tick.value.toFixed(2)}
                  </text>
                </g>
              ))}

              {/* Missing cycle vertical gap indicators */}
              {sortedPoints.map((point) => {
                if (pointStatus(point) !== "missing") return null;
                const x = chartGeometry.toX(point.cycle);
                return (
                  <g key={`gap-${point.cycle}`} data-testid={`missing-cycle-${point.cycle}`}>
                    <line
                      x1={x}
                      x2={x}
                      y1={chartGeometry.pad.top}
                      y2={chartGeometry.pad.top + chartGeometry.innerH}
                      stroke="rgba(245,158,11,0.45)"
                      strokeWidth="1"
                      strokeDasharray="3 3"
                    />
                    <text
                      x={x}
                      y={chartGeometry.pad.top + chartGeometry.innerH / 2}
                      textAnchor="middle"
                      dominantBaseline="middle"
                      fontSize="8"
                      fill="#fbbf24"
                      className="font-mono"
                    >
                      gap
                    </text>
                  </g>
                );
              })}

              {/* Contiguous measured/provisional line segments (broken at missing cycles) */}
              {chartGeometry.segments.map((d, idx) => (
                <path
                  key={`seg-${idx}`}
                  d={d}
                  fill="none"
                  stroke="#22d3ee"
                  strokeWidth="1.75"
                  data-testid="cycle-metrics-segment"
                />
              ))}

              {/* Point markers */}
              {sortedPoints.map((point) => {
                const status = pointStatus(point);
                const x = chartGeometry.toX(point.cycle);
                if (status === "missing") {
                  return (
                    <text
                      key={`x-${point.cycle}`}
                      x={x}
                      y={chartGeometry.height - 8}
                      textAnchor="middle"
                      fontSize="9"
                      fill="#fbbf24"
                      className="font-mono"
                    >
                      C{point.cycle}
                    </text>
                  );
                }

                const y = chartGeometry.toY(point.value as number);
                const isProvisional = status === "provisional";
                return (
                  <g key={`pt-${point.cycle}`}>
                    <circle
                      cx={x}
                      cy={y}
                      r={isProvisional ? 4.5 : 3.5}
                      fill={isProvisional ? "rgba(2,6,23,0.95)" : "#22d3ee"}
                      stroke={isProvisional ? "#fbbf24" : "#22d3ee"}
                      strokeWidth={isProvisional ? 1.75 : 1}
                      strokeDasharray={isProvisional ? "2 1.5" : undefined}
                      data-status={status}
                      data-cycle={point.cycle}
                    >
                      <title>
                        Cycle {point.cycle}: {formatValue(point.value, series.unit)}
                        {isProvisional ? " (provisional)" : ""}
                      </title>
                    </circle>
                    <text
                      x={x}
                      y={chartGeometry.height - 8}
                      textAnchor="middle"
                      fontSize="9"
                      fill="rgba(148,163,184,0.8)"
                      className="font-mono"
                    >
                      C{point.cycle}
                    </text>
                  </g>
                );
              })}
            </svg>
          )}
          <figcaption className="mt-2 flex flex-wrap items-center gap-3 text-[10px] text-slate-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2 w-2 rounded-full bg-neural" aria-hidden="true" />
              Measured
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-2 w-2 rounded-full border border-dashed border-amber-400"
                aria-hidden="true"
              />
              Provisional ({provisionalCount})
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-2.5 w-px border-l border-dashed border-amber-400"
                aria-hidden="true"
              />
              Missing gap ({missingCount})
            </span>
          </figcaption>
          <p className="sr-only" data-testid="cycle-metrics-summary">
            {summary}
          </p>
        </figure>
      ) : (
        <div className="mt-3 overflow-x-auto">
          <table className="w-full border-collapse text-left text-[11px]" data-testid="cycle-metrics-table">
            <caption className="sr-only">{summary}</caption>
            <thead>
              <tr className="border-b border-white/[0.08] text-[10px] uppercase tracking-wider text-slate-400">
                <th scope="col" className="px-2 py-1.5 font-medium">
                  Cycle
                </th>
                <th scope="col" className="px-2 py-1.5 font-medium">
                  Phase
                </th>
                <th scope="col" className="px-2 py-1.5 font-medium">
                  Value ({series.unit || "unitless"})
                </th>
                <th scope="col" className="px-2 py-1.5 font-medium">
                  Status
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.04]">
              {sortedPoints.length === 0 ? (
                <tr>
                  <td colSpan={4} className="px-2 py-3 text-center text-slate-400">
                    No cycle measurements available for this run.
                  </td>
                </tr>
              ) : (
                sortedPoints.map((point) => {
                  const status = pointStatus(point);
                  return (
                    <tr key={point.cycle}>
                      <td className="px-2 py-1.5 font-mono text-slate-200">
                        Cycle {point.cycle}
                      </td>
                      <td className="px-2 py-1.5 capitalize text-slate-300">
                        {point.phase ?? "—"}
                      </td>
                      <td className="px-2 py-1.5 font-mono text-slate-100">
                        {status === "missing" ? "Missing (gap)" : formatValue(point.value, series.unit)}
                      </td>
                      <td className="px-2 py-1.5">
                        {status === "missing" && (
                          <Badge variant="warning" size="xs">
                            missing
                          </Badge>
                        )}
                        {status === "provisional" && (
                          <Badge variant="warning" size="xs">
                            provisional
                          </Badge>
                        )}
                        {status === "measured" && (
                          <Badge variant="success" size="xs">
                            measured
                          </Badge>
                        )}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
