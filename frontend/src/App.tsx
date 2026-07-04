import { useCallback, useEffect, useRef, useState } from "react";
import {
  createSession,
  csvUrl,
  IterationMetric,
  listExamples,
  objUrl,
  resetSession,
  SessionResponse,
  SolverMode,
  stepSession,
} from "./api/client";
import { MeshViewer } from "./viewer/MeshViewer";
import { ConvergenceGraph } from "./components/ConvergenceGraph";

const MODES: { id: SolverMode; label: string }[] = [
  { id: "gradient_descent", label: "Area gradient descent" },
  { id: "mean_curvature_flow", label: "Mean-curvature flow" },
  { id: "lbfgsb", label: "L-BFGS-B" },
];

const num = (x: number, d = 4) =>
  Number.isFinite(x) ? x.toFixed(d) : "—";

export default function App() {
  const mountRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<MeshViewer | null>(null);

  const [examples, setExamples] = useState<string[]>([]);
  const [name, setName] = useState("circle");
  const [resolution, setResolution] = useState(40);
  const [separation, setSeparation] = useState(1.0);
  const [mode, setMode] = useState<SolverMode>("gradient_descent");
  const [stepSize, setStepSize] = useState(0.1);
  const [stepsPerTick, setStepsPerTick] = useState(10);

  const [session, setSession] = useState<SessionResponse | null>(null);
  const [history, setHistory] = useState<IterationMetric[]>([]);
  const [latest, setLatest] = useState<IterationMetric | null>(null);
  const [status, setStatus] = useState("ready");
  const [reason, setReason] = useState("");
  const [converged, setConverged] = useState(false);
  const [totalIters, setTotalIters] = useState(0);
  const [degenerate, setDegenerate] = useState(0);
  const [area, setArea] = useState(0);
  const [quality, setQuality] = useState(0);
  const [running, setRunning] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [wireframe, setWireframe] = useState(true);
  const [heatmap, setHeatmap] = useState(false);

  const curvRef = useRef<number[]>([]);
  const runningRef = useRef(false);
  const sessionRef = useRef<string | null>(null);
  const cfgRef = useRef({ mode, stepSize, stepsPerTick });
  cfgRef.current = { mode, stepSize, stepsPerTick };

  // Initialise the viewer once.
  useEffect(() => {
    if (!mountRef.current) return;
    const v = new MeshViewer(mountRef.current);
    viewerRef.current = v;
    return () => v.dispose();
  }, []);

  useEffect(() => {
    listExamples().then(setExamples).catch((e) => setError(String(e)));
  }, []);

  const loadSession = useCallback(
    async (opts?: { keepView?: boolean }) => {
      setBusy(true);
      setError(null);
      setRunning(false);
      runningRef.current = false;
      try {
        const s = await createSession({
          name,
          resolution,
          separation: name === "two_rings" ? separation : undefined,
        });
        sessionRef.current = s.session;
        setSession(s);
        setHistory([]);
        setLatest(null);
        setStatus("ready");
        setReason("");
        setConverged(false);
        setTotalIters(0);
        setDegenerate(s.n_degenerate);
        setArea(s.area);
        setQuality(s.quality);
        curvRef.current = s.curvature;
        if (!opts?.keepView) {
          viewerRef.current?.setTopology(s.vertices, s.faces, s.boundary);
          viewerRef.current?.setWireframe(wireframe);
          viewerRef.current?.setHeatmap(heatmap, s.curvature);
        }
      } catch (e) {
        setError(String(e));
      } finally {
        setBusy(false);
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [name, resolution, separation, wireframe, heatmap]
  );

  // Build the first session when examples arrive.
  useEffect(() => {
    if (examples.length && !session) loadSession();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [examples]);

  const doStep = useCallback(async () => {
    const sid = sessionRef.current;
    if (!sid) return false;
    const { mode, stepSize, stepsPerTick } = cfgRef.current;
    try {
      const r = await stepSession(sid, {
        mode,
        n_steps: stepsPerTick,
        step_size: mode === "lbfgsb" ? undefined : stepSize,
      });
      viewerRef.current?.updateVertices(r.vertices, r.curvature);
      curvRef.current = r.curvature;
      if (heatmap) viewerRef.current?.setHeatmap(true, r.curvature);
      setHistory((h) => [...h, ...r.metrics].slice(-2000));
      if (r.metrics.length) setLatest(r.metrics[r.metrics.length - 1]);
      setStatus(r.status);
      setReason(r.reason);
      setConverged(r.converged);
      setTotalIters(r.total_iterations);
      setDegenerate(r.n_degenerate);
      setArea(r.area);
      setQuality(r.quality);
      // Stop the run loop once the solver reports it settled.
      if (r.status === "converged" || r.status === "failed") return false;
      return true;
    } catch (e) {
      setError(String(e));
      return false;
    }
  }, [heatmap]);

  // The run loop: keep stepping while `running` until convergence.
  useEffect(() => {
    if (!running) return;
    runningRef.current = true;
    let cancelled = false;
    (async () => {
      while (runningRef.current && !cancelled) {
        const cont = await doStep();
        if (!cont) {
          runningRef.current = false;
          setRunning(false);
          break;
        }
      }
    })();
    return () => {
      cancelled = true;
      runningRef.current = false;
    };
  }, [running, doStep]);

  useEffect(() => {
    viewerRef.current?.setWireframe(wireframe);
  }, [wireframe]);
  useEffect(() => {
    viewerRef.current?.setHeatmap(heatmap, curvRef.current);
  }, [heatmap]);

  const onReset = async () => {
    const sid = sessionRef.current;
    if (!sid) return;
    setRunning(false);
    runningRef.current = false;
    setBusy(true);
    try {
      const s = await resetSession(sid);
      setSession(s);
      setHistory([]);
      setLatest(null);
      setStatus("ready");
      setReason("");
      setConverged(false);
      setTotalIters(0);
      setDegenerate(s.n_degenerate);
      setArea(s.area);
      setQuality(s.quality);
      curvRef.current = s.curvature;
      viewerRef.current?.updateVertices(s.vertices, s.curvature);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const meta = session?.meta;
  const initialArea = history.length ? history[0].area : area;
  const decrease =
    session && initialArea > 0 ? ((session.area - area) / session.area) * 100 : 0;

  return (
    <div className="app">
      <header className="masthead">
        <div className="brand">
          <span className="mark" aria-hidden>◑</span>
          <div>
            <h1>PlateauLab</h1>
            <p className="tagline">
              Discrete minimal-surface solver — relaxing interior vertices to
              minimise area over a pinned 3D boundary.
            </p>
          </div>
        </div>
        <p className="disclaimer">
          Computes a <strong>discrete approximation</strong> of a minimal
          surface, not an exact analytic solution.
        </p>
      </header>

      <main className="console">
        {/* ---------------- viewer (hero) ---------------- */}
        <section className="stage">
          <div className="viewport" ref={mountRef} />
          <div className="stage-overlay">
            <span className="chip chip-boundary">boundary — fixed</span>
            <span className="chip chip-film">film — relaxing</span>
          </div>
          <div className="stage-foot">
            <button
              className="btn ghost"
              onClick={() => viewerRef.current?.resetView()}
            >
              recenter view
            </button>
            <label className="switch">
              <input
                type="checkbox"
                checked={wireframe}
                onChange={(e) => setWireframe(e.target.checked)}
              />
              wireframe
            </label>
            <label className="switch">
              <input
                type="checkbox"
                checked={heatmap}
                onChange={(e) => setHeatmap(e.target.checked)}
              />
              curvature heatmap
            </label>
          </div>
        </section>

        {/* ---------------- control rail ---------------- */}
        <aside className="rail">
          <div className="panel">
            <h2>Boundary</h2>
            <label className="field">
              <span>Example</span>
              <select
                value={name}
                onChange={(e) => setName(e.target.value)}
                disabled={busy}
              >
                {examples.map((n) => (
                  <option key={n} value={n}>
                    {n.replace(/_/g, " ")}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Resolution — {resolution} boundary pts</span>
              <input
                type="range"
                min={12}
                max={72}
                step={4}
                value={resolution}
                onChange={(e) => setResolution(+e.target.value)}
                disabled={busy}
              />
            </label>
            {name === "two_rings" && (
              <label className="field">
                <span>Ring separation — {separation.toFixed(2)}</span>
                <input
                  type="range"
                  min={0.4}
                  max={2.8}
                  step={0.1}
                  value={separation}
                  onChange={(e) => setSeparation(+e.target.value)}
                  disabled={busy}
                />
              </label>
            )}
            <button className="btn" onClick={() => loadSession()} disabled={busy}>
              Build spanning mesh
            </button>
            {meta && (
              <p className="hint">
                {meta.description} <br />
                <em>expected:</em> {meta.expected}
              </p>
            )}
          </div>

          <div className="panel">
            <h2>Solver</h2>
            <label className="field">
              <span>Mode</span>
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as SolverMode)}
              >
                {MODES.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>
                Step size {mode === "lbfgsb" ? "(auto)" : `— ${stepSize}`}
              </span>
              <input
                type="range"
                min={0.01}
                max={1.0}
                step={0.01}
                value={stepSize}
                onChange={(e) => setStepSize(+e.target.value)}
                disabled={mode === "lbfgsb"}
              />
            </label>
            <label className="field">
              <span>Iterations per update — {stepsPerTick}</span>
              <input
                type="range"
                min={1}
                max={50}
                step={1}
                value={stepsPerTick}
                onChange={(e) => setStepsPerTick(+e.target.value)}
              />
            </label>
            <div className="controls">
              <button
                className={`btn ${running ? "warn" : "primary"}`}
                onClick={() => setRunning((r) => !r)}
                disabled={busy || !session}
              >
                {running ? "Pause" : "Start"}
              </button>
              <button
                className="btn"
                onClick={doStep}
                disabled={busy || running || !session}
              >
                Step once
              </button>
              <button
                className="btn"
                onClick={onReset}
                disabled={busy || !session}
              >
                Reset
              </button>
            </div>
          </div>

          <div className="panel telemetry">
            <h2>Telemetry</h2>
            <dl className="readout">
              <div>
                <dt>total area</dt>
                <dd>{num(area, 5)}</dd>
              </div>
              <div>
                <dt>area decrease</dt>
                <dd>{num(decrease, 2)}%</dd>
              </div>
              <div>
                <dt>rel. area Δ</dt>
                <dd>{latest ? num(latest.rel_area_change, 2) : "—"}</dd>
              </div>
              <div>
                <dt>max displacement</dt>
                <dd>{latest ? num(latest.max_displacement, 5) : "—"}</dd>
              </div>
              <div>
                <dt>mean-curv ‖H‖</dt>
                <dd>{latest ? latest.curvature_norm.toExponential(2) : "—"}</dd>
              </div>
              <div>
                <dt>mesh quality</dt>
                <dd>{num(quality, 3)}</dd>
              </div>
              <div>
                <dt>iterations</dt>
                <dd>{totalIters}</dd>
              </div>
              <div>
                <dt>analytic area</dt>
                <dd>{meta?.analytic_area != null ? num(meta.analytic_area, 4) : "n/a"}</dd>
              </div>
            </dl>

            <div className={`status status-${converged ? "ok" : status}`}>
              <strong>{converged ? "converged" : status}</strong>
              {reason && <span> — {reason}</span>}
            </div>
            {degenerate > 0 && (
              <div className="status status-failed">
                ⚠ {degenerate} degenerate triangle(s) — mesh may be collapsing.
              </div>
            )}
            {meta?.analytic_area != null && (
              <div className="status status-note">
                rel. error vs analytic:{" "}
                {num(
                  (Math.abs(area - meta.analytic_area) / meta.analytic_area) *
                    100,
                  3
                )}
                %
              </div>
            )}

            <ConvergenceGraph history={history} />

            <div className="exports">
              {session && (
                <>
                  <a className="btn ghost" href={objUrl(session.session)} download={`${name}.obj`}>
                    Export .obj
                  </a>
                  <a className="btn ghost" href={csvUrl(session.session)} download={`${name}_metrics.csv`}>
                    Export .csv
                  </a>
                </>
              )}
            </div>
          </div>
        </aside>
      </main>

      {error && (
        <div className="toast" role="alert" onClick={() => setError(null)}>
          {error} <span className="toast-x">dismiss</span>
        </div>
      )}
    </div>
  );
}
