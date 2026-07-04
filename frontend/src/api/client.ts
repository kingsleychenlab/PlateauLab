// Typed client for the PlateauLab FastAPI backend. Every field here mirrors a
// value computed by the real solver -- the UI invents nothing.

export type SolverMode =
  | "gradient_descent"
  | "mean_curvature_flow"
  | "lbfgsb";

export interface ExampleMeta {
  name: string;
  description: string;
  expected: string;
  analytic_area: number | null;
  topology: string;
}

export interface SessionResponse {
  session: string;
  vertices: number[]; // flat xyz, length 3*n
  faces: number[]; // flat ijk, length 3*m
  boundary: boolean[]; // length n
  curvature: number[]; // per-vertex |H|, length n
  area: number;
  quality: number;
  n_degenerate: number;
  n_vertices: number;
  n_faces: number;
  meta: ExampleMeta;
}

export interface IterationMetric {
  iteration: number;
  area: number;
  rel_area_change: number;
  max_displacement: number;
  curvature_norm: number;
  quality_score: number;
  n_degenerate: number;
  step_size: number;
  accepted: boolean;
}

export interface StepResponse {
  vertices: number[];
  curvature: number[];
  area: number;
  quality: number;
  n_degenerate: number;
  metrics: IterationMetric[];
  status: string;
  reason: string;
  converged: boolean;
  total_iterations: number;
}

async function post<T>(url: string, body: unknown): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export async function listExamples(): Promise<string[]> {
  const res = await fetch("/api/examples");
  if (!res.ok) throw new Error("failed to load examples");
  return (await res.json()).examples;
}

export function createSession(params: {
  name: string;
  resolution: number;
  separation?: number;
  seed?: number;
}): Promise<SessionResponse> {
  return post<SessionResponse>("/api/session", params);
}

export function stepSession(
  sid: string,
  params: { mode: SolverMode; n_steps: number; step_size?: number }
): Promise<StepResponse> {
  return post<StepResponse>(`/api/session/${sid}/step`, params);
}

export function resetSession(sid: string): Promise<SessionResponse> {
  return post<SessionResponse>(`/api/session/${sid}/reset`, {});
}

export function objUrl(sid: string): string {
  return `/api/session/${sid}/obj`;
}
export function csvUrl(sid: string): string {
  return `/api/session/${sid}/csv`;
}
