import { IterationMetric } from "../api/client";

// A compact instrument trace of total area vs iteration. Pure SVG so it stays
// crisp and dependency-free. Log-friendly linear scale on area.
export function ConvergenceGraph({
  history,
}: {
  history: IterationMetric[];
}) {
  const W = 320;
  const H = 120;
  const pad = { t: 10, r: 10, b: 20, l: 40 };

  if (history.length < 2) {
    return (
      <div className="graph-empty">
        Run the solver to trace total area against iteration.
      </div>
    );
  }

  const areas = history.map((m) => m.area);
  const iters = history.map((m) => m.iteration);
  const aMin = Math.min(...areas);
  const aMax = Math.max(...areas);
  const iMin = Math.min(...iters);
  const iMax = Math.max(...iters);
  const span = aMax - aMin || 1;

  const x = (i: number) =>
    pad.l + ((i - iMin) / (iMax - iMin || 1)) * (W - pad.l - pad.r);
  const y = (a: number) =>
    pad.t + (1 - (a - aMin) / span) * (H - pad.t - pad.b);

  const path = history
    .map((m, k) => `${k === 0 ? "M" : "L"}${x(m.iteration).toFixed(1)},${y(m.area).toFixed(1)}`)
    .join(" ");

  return (
    <svg className="graph" viewBox={`0 0 ${W} ${H}`} role="img"
         aria-label="Total area versus iteration">
      {/* axes */}
      <line x1={pad.l} y1={pad.t} x2={pad.l} y2={H - pad.b} className="axis" />
      <line x1={pad.l} y1={H - pad.b} x2={W - pad.r} y2={H - pad.b} className="axis" />
      {/* y labels */}
      <text x={pad.l - 4} y={pad.t + 4} className="tick" textAnchor="end">
        {aMax.toFixed(2)}
      </text>
      <text x={pad.l - 4} y={H - pad.b} className="tick" textAnchor="end">
        {aMin.toFixed(2)}
      </text>
      <text x={(W + pad.l) / 2} y={H - 4} className="tick" textAnchor="middle">
        iteration {iMax}
      </text>
      <path d={path} className="trace" />
      <circle
        cx={x(iMax)}
        cy={y(areas[areas.length - 1])}
        r={2.6}
        className="trace-head"
      />
    </svg>
  );
}
