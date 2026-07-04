// Three.js scene that renders the spanning mesh. It is a "dumb" renderer: it is
// handed vertex positions + per-vertex curvature by React and draws them. It
// never computes geometry itself.
//
// Visual language (the memorable image of this app): a translucent blueprint-blue
// film, an optional hairline wireframe, and the fixed boundary drawn as a bold
// crimson loop of points + edges so you can always see what is pinned.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// Sequential curvature colormap: cool (near-minimal, |H|~0) -> warm (high |H|).
// Stops chosen for legibility on a light background.
const STOPS: [number, THREE.Color][] = [
  [0.0, new THREE.Color("#2b6ca3")], // blueprint blue
  [0.35, new THREE.Color("#14b8a6")], // iridescent teal
  [0.65, new THREE.Color("#e0a53a")], // amber
  [1.0, new THREE.Color("#d1495b")], // crimson (high curvature)
];

function colormap(t: number, out: THREE.Color): void {
  t = Math.min(1, Math.max(0, t));
  for (let i = 0; i < STOPS.length - 1; i++) {
    const [a, ca] = STOPS[i];
    const [b, cb] = STOPS[i + 1];
    if (t >= a && t <= b) {
      out.copy(ca).lerp(cb, (t - a) / (b - a));
      return;
    }
  }
  out.copy(STOPS[STOPS.length - 1][1]);
}

const SURFACE_COLOR = new THREE.Color("#5b8fc7");

export class MeshViewer {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;

  private group = new THREE.Group();
  private geometry?: THREE.BufferGeometry;
  private surface?: THREE.Mesh;
  private wire?: THREE.LineSegments;
  private boundaryLines?: THREE.LineSegments;
  private boundaryPoints?: THREE.Points;

  private faces: number[] = [];
  private boundary: boolean[] = [];
  private heatmap = false;
  private raf = 0;

  constructor(container: HTMLElement) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.add(this.group);

    this.camera = new THREE.PerspectiveCamera(
      45,
      container.clientWidth / container.clientHeight,
      0.01,
      100
    );
    this.camera.position.set(2.4, 1.8, 3.0);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    const key = new THREE.DirectionalLight(0xffffff, 2.1);
    key.position.set(3, 5, 4);
    const fill = new THREE.DirectionalLight(0xffffff, 0.7);
    fill.position.set(-4, -2, -3);
    this.scene.add(key, fill, new THREE.AmbientLight(0xffffff, 0.55));

    const grid = new THREE.GridHelper(8, 16, 0xcfd6de, 0xe4e9ef);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.5;
    grid.position.y = -1.4;
    this.scene.add(grid);

    this.animate();
    window.addEventListener("resize", this.onResize);
  }

  private onResize = () => {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w === 0 || h === 0) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  };

  private animate = () => {
    this.raf = requestAnimationFrame(this.animate);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  /** Build (or rebuild) the mesh topology from a new session. */
  setTopology(vertices: number[], faces: number[], boundary: boolean[]) {
    this.disposeMesh();
    this.faces = faces;
    this.boundary = boundary;

    const geo = new THREE.BufferGeometry();
    const pos = new Float32Array(vertices);
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const colors = new Float32Array(vertices.length);
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.setIndex(faces);
    geo.computeVertexNormals();
    this.geometry = geo;

    const mat = new THREE.MeshStandardMaterial({
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
      roughness: 0.55,
      metalness: 0.05,
      flatShading: false,
      vertexColors: true,
    });
    this.surface = new THREE.Mesh(geo, mat);
    this.group.add(this.surface);

    const wireMat = new THREE.LineBasicMaterial({
      color: 0x2a3340,
      transparent: true,
      opacity: 0.18,
    });
    this.wire = new THREE.LineSegments(
      new THREE.WireframeGeometry(geo),
      wireMat
    );
    this.group.add(this.wire);

    this.buildBoundary(vertices);
    this.recenter(vertices);
    this.updateColors(new Array(boundary.length).fill(0));
  }

  /** Boundary = edges that belong to exactly one triangle. Drawn crimson. */
  private buildBoundary(vertices: number[]) {
    const count = new Map<string, number>();
    const key = (a: number, b: number) =>
      a < b ? `${a}_${b}` : `${b}_${a}`;
    for (let f = 0; f < this.faces.length; f += 3) {
      const [i, j, k] = [this.faces[f], this.faces[f + 1], this.faces[f + 2]];
      for (const [a, b] of [
        [i, j],
        [j, k],
        [k, i],
      ]) {
        const kk = key(a, b);
        count.set(kk, (count.get(kk) ?? 0) + 1);
      }
    }
    const segPos: number[] = [];
    for (const [kk, c] of count) {
      if (c === 1) {
        const [a, b] = kk.split("_").map(Number);
        segPos.push(
          vertices[3 * a],
          vertices[3 * a + 1],
          vertices[3 * a + 2],
          vertices[3 * b],
          vertices[3 * b + 1],
          vertices[3 * b + 2]
        );
      }
    }
    const bgeo = new THREE.BufferGeometry();
    bgeo.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(segPos), 3)
    );
    this.boundaryLines = new THREE.LineSegments(
      bgeo,
      new THREE.LineBasicMaterial({ color: 0xd1495b, linewidth: 2 })
    );
    this.group.add(this.boundaryLines);

    // boundary vertices as points
    const bpts: number[] = [];
    for (let v = 0; v < this.boundary.length; v++) {
      if (this.boundary[v])
        bpts.push(vertices[3 * v], vertices[3 * v + 1], vertices[3 * v + 2]);
    }
    const pgeo = new THREE.BufferGeometry();
    pgeo.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(bpts), 3)
    );
    this.boundaryPoints = new THREE.Points(
      pgeo,
      new THREE.PointsMaterial({ color: 0xb03047, size: 0.055 })
    );
    this.group.add(this.boundaryPoints);
  }

  /** Update positions (and heatmap colors) after a solver step. */
  updateVertices(vertices: number[], curvature: number[]) {
    if (!this.geometry) return;
    const pos = this.geometry.getAttribute("position") as THREE.BufferAttribute;
    (pos.array as Float32Array).set(vertices);
    pos.needsUpdate = true;
    this.geometry.computeVertexNormals();

    // rebuild boundary + wireframe edge positions (boundary is fixed but wire
    // reflects the moved interior)
    if (this.wire) {
      this.wire.geometry.dispose();
      this.wire.geometry = new THREE.WireframeGeometry(this.geometry);
    }
    this.updateColors(curvature);
  }

  private updateColors(curvature: number[]) {
    if (!this.geometry) return;
    const col = this.geometry.getAttribute("color") as THREE.BufferAttribute;
    const arr = col.array as Float32Array;
    const c = new THREE.Color();
    const maxC = Math.max(1e-6, ...curvature);
    for (let v = 0; v < curvature.length; v++) {
      if (this.heatmap) {
        colormap(curvature[v] / maxC, c);
      } else {
        c.copy(SURFACE_COLOR);
      }
      arr[3 * v] = c.r;
      arr[3 * v + 1] = c.g;
      arr[3 * v + 2] = c.b;
    }
    col.needsUpdate = true;
  }

  setWireframe(on: boolean) {
    if (this.wire) this.wire.visible = on;
  }

  setHeatmap(on: boolean, lastCurvature: number[]) {
    this.heatmap = on;
    this.updateColors(lastCurvature);
  }

  private recenter(vertices: number[]) {
    const box = new THREE.Box3();
    const v = new THREE.Vector3();
    for (let i = 0; i < vertices.length; i += 3) {
      v.set(vertices[i], vertices[i + 1], vertices[i + 2]);
      box.expandByPoint(v);
    }
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length() || 2;
    this.group.position.set(-center.x, -center.y, -center.z);
    this.controls.target.set(0, 0, 0);
    const d = size * 1.3;
    this.camera.position.set(d * 0.7, d * 0.5, d);
    this.camera.updateProjectionMatrix();
  }

  resetView() {
    const pos = this.geometry?.getAttribute("position") as
      | THREE.BufferAttribute
      | undefined;
    if (pos) this.recenter(Array.from(pos.array as Float32Array));
  }

  private disposeMesh() {
    for (const o of [
      this.surface,
      this.wire,
      this.boundaryLines,
      this.boundaryPoints,
    ]) {
      if (o) {
        this.group.remove(o);
        (o as any).geometry?.dispose?.();
        const m = (o as any).material;
        if (m) (Array.isArray(m) ? m : [m]).forEach((x) => x.dispose());
      }
    }
    this.surface = this.wire = undefined;
    this.boundaryLines = undefined;
    this.boundaryPoints = undefined;
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    window.removeEventListener("resize", this.onResize);
    this.disposeMesh();
    this.controls.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container)
      this.container.removeChild(this.renderer.domElement);
  }
}
