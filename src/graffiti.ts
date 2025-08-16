// src/graffiti.ts
import { SelfieSegmentation } from "@mediapipe/selfie_segmentation";
import { Hands } from "@mediapipe/hands";

export type GraffitiOptions = {
  renderW: number;
  renderH: number;
  dpr?: number;
  mlW?: number;
  mlH?: number;
  outlineOffset?: number;
  outlineWidth?: number;
};

type Drip = {
  x: number; // current head x (updates with vx drift)
  y: number; // start y
  lastDrawY: number; // last y we drew to
  len: number; // accumulated length
  maxLen: number; // cap
  width: number; // stroke width
  alpha: number; // opacity
  vx: number; // horizontal drift px/s
  speed: number; // vertical px/s
  col: string; // color captured at spawn
};

type PinchTrack = {
  // raw last
  x: number;
  y: number;
  // filtered (stabilized)
  fx: number;
  fy: number;
  // previous filtered (for curve bridging)
  prevFx: number;
  prevFy: number;
  // smoothed style (to avoid bumpy thickness/opacity)
  rSm: number; // smoothed radius (px)
  aSm: number; // smoothed alpha (0..1)
  // 1-Euro derivative state
  dxHat: number;
  dyHat: number;
  active: boolean;
  lastT: number; // ms
  dwellMs: number; // stillness for drips
  paintActive: boolean; // gated after small hold
  gateMs: number; // time pinch has been continuously valid
  dripCooldownUntil: number;
  // gap handling
  lostMs: number; // how long this track has been missing
};

export class Graffiti {
  private RENDER_W: number;
  private RENDER_H: number;
  private DPR: number;

  private ML_W: number;
  private ML_H: number;

  private video!: HTMLVideoElement;

  // Layers
  private outlineCanvas: OffscreenCanvas;
  private octx: OffscreenCanvasRenderingContext2D;
  private paintCanvas: OffscreenCanvas;
  private pctx: OffscreenCanvasRenderingContext2D;

  // ML scale processing
  private maskCanvas: OffscreenCanvas;
  private maskCtx: OffscreenCanvasRenderingContext2D;
  private ringCanvas: OffscreenCanvas;
  private ringCtx: OffscreenCanvasRenderingContext2D;

  // Models
  private seg!: SelfieSegmentation;
  private hands!: Hands;
  private segReady = false;
  private handsRes: {
    multiHandLandmarks?: Array<Array<{ x: number; y: number }>>;
  } = {};

  // Outline params
  private outlineOffset: number;
  private outlineWidth: number;

  // Fade controls
  private fadeTimeMs = 20_000; // 20 sec
  private fadeTarget = 0.25; // 0..1 (opacity after fadeTimeMs)

  // Paint/input state
  private drips: Drip[] = [];
  private tracks: PinchTrack[] = [];

  // Palette & toggling
  private PALETTE_ALL = [
    "#FCFFEF",
    "#F353DD",
    "#FF9AF5",
    "#E1f060",
    "#7A9CFF",
    "#3C3AA3",
  ];
  private enabledColors: boolean[] = new Array(6).fill(true);
  private colorIdx = 0;

  // --- Color-change gesture (open hand) ---
  // Trigger once on rising-edge of open-hand when NOT pinching.
  private wasAnyOpen = false;

  // Frame throttling & pinch hysteresis
  private _frame = 0;
  private SEG_EVERY = 2; // run segmentation every 2 frames (hands every frame)
  private prevPinchByIndex: boolean[] = [];
  private PINCH_ON_FACTOR = 0.28; // tighter on-threshold
  private PINCH_OFF_FACTOR = 0.34; // looser off-threshold (prevents flicker)

  // Stabilization (One-Euro)
  private stabilize = 0.6; // 0..1
  private DERIV_CUTOFF = 1.5; // Hz for derivative smoothing

  // Density / spacing (smoothness)
  private STAMP_BUDGET_PER_FRAME = 3000; // higher budget for fast motion
  private stampsLeft = this.STAMP_BUDGET_PER_FRAME;
  private SPACING_PX = 0.5; // denser placement for smoother lines
  private OVERSAMPLE_MAX = 5; // more oversampling per long jump
  private ASSOCIATE_THRESH = 90;

  // Speed→pressure (px/s): slow→1 (bold), fast→0 (thin)
  private V_MIN = 80;
  private V_MAX = 1400;

  // Stamp look (crisp circles)
  private BASE_R_MIN = 3.6;
  private BASE_R_MAX = 7.8;
  private BASE_A_MIN = 0.78;
  private BASE_A_MAX = 0.98;

  // Thickness scale (UI)
  private thicknessScale = 1.0;

  // Dwell→drip (short, continuous)
  private DWELL_MOVE_EPS = 8;
  private DRIP_DWELL_MS = 1100;
  private DRIP_COOLDOWN_MS = 600;
  private DRIP_LEN_BASE: [number, number] = [16, 64];
  private DRIP_LEN_PER_SEC = 40;
  private DRIP_WIDTH_BASE: [number, number] = [1.2, 3.0];
  private DRIP_WIDTH_PRESSURE_GAIN = 1.0;
  private DRIP_VX: [number, number] = [-10, 10];
  private DRIP_SPEED_BASE: [number, number] = [40, 90]; // px/s base fall speed

  // Gap bridging thresholds
  private GAP_MAX_MS = 450; // allow longer fast-motion gaps
  private GAP_MAX_DIST = 600; // baseline px range
  private V_BRIDGE_MAX = 2600; // px/s plausible hand speed when bridging
  private CURVE_AHEAD_GAIN = 0.85; // extrapolate end tangent for curvature

  // Style smoothing (prevents "constellation" blobs)
  private WIDTH_TAU_MS = 90; // higher = smoother thickness
  private ALPHA_TAU_MS = 90; // higher = smoother opacity

  // Pinch gating to avoid micro-flicker starts
  private PINCH_ON_MS = 90;

  constructor(opts: GraffitiOptions) {
    this.RENDER_W = opts.renderW;
    this.RENDER_H = opts.renderH;
    this.DPR = Math.max(
      1,
      opts.dpr ?? (globalThis as any).devicePixelRatio ?? 1
    );
    this.ML_W = opts.mlW ?? 320;
    this.ML_H = opts.mlH ?? 180;
    this.outlineOffset = opts.outlineOffset ?? 22;
    this.outlineWidth = opts.outlineWidth ?? 10;

    // DPR-aware offscreens
    this.outlineCanvas = new OffscreenCanvas(
      this.RENDER_W * this.DPR,
      this.RENDER_H * this.DPR
    );
    this.octx = this.outlineCanvas.getContext("2d")!;
    this.octx.setTransform(this.DPR, 0, 0, this.DPR, 0, 0);
    this.octx.imageSmoothingEnabled = false;

    this.paintCanvas = new OffscreenCanvas(
      this.RENDER_W * this.DPR,
      this.RENDER_H * this.DPR
    );
    this.pctx = this.paintCanvas.getContext("2d")!;
    this.pctx.setTransform(this.DPR, 0, 0, this.DPR, 0, 0);
    this.pctx.imageSmoothingEnabled = false;

    // ML canvases
    this.maskCanvas = new OffscreenCanvas(this.ML_W, this.ML_H);
    this.maskCtx = this.maskCanvas.getContext("2d", {
      willReadFrequently: true,
    })!;
    this.ringCanvas = new OffscreenCanvas(this.ML_W, this.ML_H);
    this.ringCtx = this.ringCanvas.getContext("2d")!;
  }

  public resize(w: number, h: number, dpr: number) {
    this.RENDER_W = w;
    this.RENDER_H = h;
    this.DPR = Math.max(1, dpr);

    this.outlineCanvas = new OffscreenCanvas(w * this.DPR, h * this.DPR);
    this.octx = this.outlineCanvas.getContext("2d")!;
    this.octx.setTransform(this.DPR, 0, 0, this.DPR, 0, 0);
    this.octx.imageSmoothingEnabled = false;

    this.paintCanvas = new OffscreenCanvas(w * this.DPR, h * this.DPR);
    this.pctx = this.paintCanvas.getContext("2d")!;
    this.pctx.setTransform(this.DPR, 0, 0, this.DPR, 0, 0);
    this.pctx.imageSmoothingEnabled = false;
  }

  // ---------- Public controls ----------
  public setFadeTime(ms: number) {
    if (!Number.isFinite(ms)) return;
    this.fadeTimeMs = Math.max(500, Math.floor(ms));
  }
  public setFadeOpacity(op: number) {
    if (!Number.isFinite(op)) return;
    this.fadeTarget = Math.min(0.999, Math.max(0.001, op));
  }
  public setOutline(offset: number, width: number) {
    this.outlineOffset = offset;
    this.outlineWidth = width;
  }
  public attachVideo(video: HTMLVideoElement) {
    this.video = video;
  }
  public clearPaint() {
    this.pctx.clearRect(0, 0, this.RENDER_W, this.RENDER_H);
    this.drips.length = 0;
  }

  /** Stronger stabilization (0..1). High values are *very* smooth. */
  public setStabilize(v: number) {
    if (!Number.isFinite(v)) return;
    this.stabilize = Math.max(0, Math.min(1, v));
  }
  public setThicknessScale(v: number) {
    if (!Number.isFinite(v)) return;
    this.thicknessScale = Math.max(0.2, Math.min(3.0, v));
  }
  public setEnabledColors(mask: boolean[]) {
    if (!mask || mask.length !== this.PALETTE_ALL.length) return;
    if (!mask.some(Boolean)) return; // must keep >=1
    this.enabledColors = mask.slice();
    if (!this.enabledColors[this.colorIdx]) this.cycleColor();
  }

  /** Normal global fade: multiply alpha; after fadeTimeMs, reach fadeTarget exactly */
  public fadePaint(dtMs: number) {
    if (dtMs <= 0 || this.fadeTimeMs <= 0) return;
    const factor = Math.pow(this.fadeTarget, dtMs / this.fadeTimeMs);
    if (factor >= 0.9999) return;
    this.pctx.save();
    this.pctx.globalCompositeOperation = "destination-in";
    this.pctx.globalAlpha = Math.max(0.0005, Math.min(0.999, factor));
    this.pctx.fillRect(0, 0, this.RENDER_W, this.RENDER_H);
    this.pctx.restore();
  }

  async initModels() {
    this.seg = new SelfieSegmentation({
      locateFile: (f) =>
        `https://cdn.jsdelivr.net/npm/@mediapipe/selfie_segmentation/${f}`,
    });
    this.seg.setOptions({ modelSelection: 1 });
    this.seg.onResults((r) => {
      this.segReady = true;
      this.maskCtx.clearRect(0, 0, this.ML_W, this.ML_H);
      this.maskCtx.drawImage(
        r.segmentationMask as CanvasImageSource,
        0,
        0,
        this.ML_W,
        this.ML_H
      );
    });

    this.hands = new Hands({
      locateFile: (f: string) =>
        `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}`,
    });
    this.hands.setOptions({
      maxNumHands: 4,
      minDetectionConfidence: 0.3,
      minTrackingConfidence: 0.3,
      modelComplexity: 1,
    });
    this.hands.onResults((r) => {
      this.handsRes = r;
    });

    // Drive models with the current <video> element using RAF.
    const tick = async () => {
      try {
        if (this.video && this.video.readyState >= 2) {
          // Hands every frame for responsiveness
          await this.hands.send({ image: this.video });
          // Segmentation less often to save CPU/GPU cycles
          if (this._frame++ % this.SEG_EVERY === 0) {
            await this.seg.send({ image: this.video });
          }
        }
      } catch (e) {
        // swallow occasional "no frame" race conditions
      } finally {
        requestAnimationFrame(tick);
      }
    };
    requestAnimationFrame(tick);
  }

  // ---------- Internals ----------
  private clamp01(x: number) {
    return Math.max(0, Math.min(1, x));
  }
  private rand(min: number, max: number) {
    return min + Math.random() * (max - min);
  }

  private currentColor(): string {
    return this.PALETTE_ALL[this.colorIdx];
  }
  private cycleColor() {
    for (let k = 1; k <= this.PALETTE_ALL.length; k++) {
      const ni = (this.colorIdx + k) % this.PALETTE_ALL.length;
      if (this.enabledColors[ni]) {
        this.colorIdx = ni;
        return;
      }
    }
    const idx = this.enabledColors.findIndex(Boolean);
    if (idx >= 0) this.colorIdx = idx;
  }

  /** Map speed (px/s) → pressure in [0..1] (slow=1 bold, fast=0 thin) */
  private pressureFromSpeed(v: number) {
    const t = this.clamp01((v - this.V_MIN) / (this.V_MAX - this.V_MIN));
    return 1 - t;
  }

  /** 1-Euro helpers */
  private smoothingFactor(dt: number, cutoff: number) {
    const r = 2 * Math.PI * cutoff * dt;
    return r / (r + 1);
  }
  private oneEuro(
    curr: number,
    prev: number,
    dt: number,
    dHatPrev: number,
    minCutoff: number,
    beta: number,
    dCutoff: number
  ) {
    const dx = (curr - prev) / Math.max(dt, 1e-3);
    const aD = this.smoothingFactor(dt, dCutoff);
    const dHat = aD * dx + (1 - aD) * dHatPrev;

    const cutoff = minCutoff + beta * Math.abs(dHat);
    const a = this.smoothingFactor(dt, cutoff);
    const xHat = a * curr + (1 - a) * prev;
    return { xHat, dHat };
  }

  /** One crisp circle (no outer dots) */
  private stampDot(x: number, y: number, r: number, alpha: number) {
    if (this.stampsLeft <= 0) return;
    this.stampsLeft--;
    this.pctx.save();
    this.pctx.fillStyle = this.currentColor();
    this.pctx.globalAlpha = this.clamp01(alpha);
    this.pctx.beginPath();
    this.pctx.arc(x, y, r, 0, Math.PI * 2);
    this.pctx.fill();
    this.pctx.restore();
  }

  /** Speed-responsive core stamp (width/alpha scale with pressure + thickness) */
  private depositSpray(x: number, y: number, pressure: number) {
    const thick = this.thicknessScale;
    const r = this.rand(
      this.BASE_R_MIN * (0.9 + 0.6 * pressure) * thick,
      this.BASE_R_MAX * (0.9 + 0.6 * pressure) * thick
    );
    const a = this.rand(
      this.BASE_A_MIN * (0.8 + 0.4 * pressure),
      this.BASE_A_MAX * (0.85 + 0.35 * pressure)
    );
    const j = 0.7 * thick;
    const jx = (Math.random() * 2 - 1) * j;
    const jy = (Math.random() * 2 - 1) * j;
    this.stampDot(x + jx, y + jy, r, a);
  }

  /** Continuous drips: single stroke segment per frame (no dotted artifacts) */
  private stepAndDrawDrips(dt: number) {
    const t = dt / 1000;
    for (let i = this.drips.length - 1; i >= 0; i--) {
      const d = this.drips[i];

      // advance head
      const newLen = Math.min(d.maxLen, d.len + d.speed * t);
      const nx = d.x + d.vx * t * 0.35;
      const y1 = d.lastDrawY;
      const y2 = d.y + newLen;

      // draw one continuous segment
      this.pctx.save();
      this.pctx.strokeStyle = d.col;
      this.pctx.globalAlpha = d.alpha;
      this.pctx.lineCap = "round";
      this.pctx.lineJoin = "round";
      this.pctx.lineWidth = d.width;
      this.pctx.beginPath();
      this.pctx.moveTo(d.x, y1);
      this.pctx.lineTo(nx, y2);
      this.pctx.stroke();
      this.pctx.restore();

      // subtle taper when finishing
      if (newLen >= d.maxLen || y2 > this.RENDER_H) {
        this.pctx.save();
        this.pctx.strokeStyle = d.col;
        this.pctx.globalAlpha = d.alpha * 0.45;
        this.pctx.lineCap = "round";
        this.pctx.lineWidth = d.width * 0.8;
        this.pctx.beginPath();
        this.pctx.moveTo(nx, y2 - 0.6);
        this.pctx.lineTo(nx, y2);
        this.pctx.stroke();
        this.pctx.restore();
        this.drips.splice(i, 1);
        continue;
      }

      d.x = nx;
      d.len = newLen;
      d.lastDrawY = y2;
    }
  }

  // ---------- Gesture helpers ----------
  private dist(a: { x: number; y: number }, b: { x: number; y: number }) {
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  /** Finger curl ratio = |TIP-MCP| / |PIP-MCP|. < ~0.9 => curled; > ~1.05 => extended */
  private curlRatio(lms: any, tip: number, pip: number, mcp: number) {
    const tipMcp = this.dist(lms[tip], lms[mcp]);
    const pipMcp = this.dist(lms[pip], lms[mcp]) || 1e-6;
    return tipMcp / pipMcp;
  }

  /** Palm scale ~ distance wrist(0) to middle MCP(9) */
  private palmScale(lms: any) {
    return this.dist(lms[0], lms[9]);
  }

  /** Open hand (flat palm) — used to cycle color once per open→close */
  private classifyOpenHand(lms: any) {
    const I_MCP = 5,
      I_PIP = 6,
      I_TIP = 8,
      M_MCP = 9,
      M_PIP = 10,
      M_TIP = 12,
      R_MCP = 13,
      R_PIP = 14,
      R_TIP = 16,
      P_MCP = 17,
      P_PIP = 18,
      P_TIP = 20,
      T_TIP = 4;

    const crI = this.curlRatio(lms, I_TIP, I_PIP, I_MCP);
    const crM = this.curlRatio(lms, M_TIP, M_PIP, M_MCP);
    const crR = this.curlRatio(lms, R_TIP, R_PIP, R_MCP);
    const crP = this.curlRatio(lms, P_TIP, P_PIP, P_MCP);
    const openFingers = crI > 1.05 && crM > 1.05 && crR > 1.05 && crP > 1.05;

    const s = this.palmScale(lms);
    const spreadOk = this.dist(lms[I_TIP], lms[P_TIP]) > 0.95 * s;
    const thumbAway = this.dist(lms[T_TIP], lms[M_MCP]) > 0.55 * s;

    return openFingers && spreadOk && thumbAway;
  }

  // ---------- Pinch tracks & painting ----------
  private stampFromTo(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    pressure: number
  ) {
    const dx = x1 - x0,
      dy = y1 - y0;
    const dist = Math.hypot(dx, dy);
    let steps = Math.max(
      1,
      Math.ceil(
        (dist / this.SPACING_PX) *
          (1 + this.OVERSAMPLE_MAX * this.clamp01(dist / 30))
      )
    );
    steps = Math.min(steps, this.stampsLeft + 1);
    for (let s = 1; s <= steps; s++) {
      const t = s / steps;
      const qx = x0 + dx * t,
        qy = y0 + dy * t;
      this.depositSpray(qx, qy, pressure);
      if (this.stampsLeft <= 0) break;
    }
  }

  /** Centripetal Catmull–Rom bridging between P1(=old) and P2(=new).
   *  Uses P0(=prev) and P3(=extrapolated ahead) to get nicer curvature.
   */
  private bridgeCatRom(
    p0x: number,
    p0y: number,
    p1x: number,
    p1y: number,
    p2x: number,
    p2y: number,
    p3x: number,
    p3y: number,
    r: number,
    alpha: number
  ) {
    const a = 0.5; // centripetal (alpha=0.5) avoids loops
    const d01 = Math.pow(Math.hypot(p1x - p0x, p1y - p0y), a) + 1e-6;
    const d12 = Math.pow(Math.hypot(p2x - p1x, p2y - p1y), a) + 1e-6;
    const d23 = Math.pow(Math.hypot(p3x - p2x, p3y - p2y), a) + 1e-6;

    // Tangents
    const m1x =
      ((p1x - p0x) / d01 - (p2x - p0x) / (d01 + d12) + (p2x - p1x) / d12) * d12;
    const m1y =
      ((p1y - p0y) / d01 - (p2y - p0y) / (d01 + d12) + (p2y - p1y) / d12) * d12;
    const m2x =
      ((p2x - p1x) / d12 - (p3x - p1x) / (d12 + d23) + (p3x - p2x) / d23) * d12;
    const m2y =
      ((p2y - p1y) / d12 - (p3y - p1y) / (d12 + d23) + (p3y - p2y) / d23) * d12;

    // Cubic Hermite from P1 to P2
    const Cx0 = p1x,
      Cy0 = p1y;
    const Cx1 = m1x,
      Cy1 = m1y; // tangent at P1
    const Cx2 = p2x,
      Cy2 = p2y;
    const Cx3 = m2x,
      Cy3 = m2y; // tangent at P2

    const dist = Math.hypot(p2x - p1x, p2y - p1y);
    let steps = Math.max(8, Math.ceil(dist / Math.max(0.5, this.SPACING_PX)));
    steps = Math.min(steps, this.stampsLeft + 1);

    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      const t2 = t * t,
        t3 = t2 * t;
      // Hermite basis
      const h00 = 2 * t3 - 3 * t2 + 1;
      const h10 = t3 - 2 * t2 + t;
      const h01 = -2 * t3 + 3 * t2;
      const h11 = t3 - t2;
      const x = h00 * Cx0 + h10 * Cx1 + h01 * Cx2 + h11 * Cx3;
      const y = h00 * Cy0 + h10 * Cy1 + h01 * Cy2 + h11 * Cy3;
      this.stampDot(x, y, r, alpha);
      if (this.stampsLeft <= 0) break;
    }
  }
  private stampFromToStyled(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    r: number,
    alpha: number
  ) {
    const dx = x1 - x0,
      dy = y1 - y0;
    const dist = Math.hypot(dx, dy);
    let steps = Math.max(
      1,
      Math.ceil(
        (dist / this.SPACING_PX) *
          (1 + this.OVERSAMPLE_MAX * this.clamp01(dist / 30))
      )
    );
    steps = Math.min(steps, this.stampsLeft + 1);
    for (let s = 1; s <= steps; s++) {
      const t = s / steps;
      const qx = x0 + dx * t,
        qy = y0 + dy * t;
      this.stampDot(qx, qy, r, alpha);
      if (this.stampsLeft <= 0) break;
    }
  }

  private updatePinchTracks(
    points: { x: number; y: number }[],
    rawPoints: { x: number; y: number }[],
    now: number
  ) {
    // mark all inactive
    for (const t of this.tracks) t.active = false;

    // Stabilization param mapping (stronger available at high slider)
    const s = this.stabilize; // 0..1
    const eased = s ** 1.8;
    const minCutoff = 3.2 - 3.12 * eased; // ~[3.2 .. 0.08] Hz
    const beta = 0.05 - 0.038 * eased; // ~[0.05 .. 0.012]
    const dCut = this.DERIV_CUTOFF;

    const used = new Set<number>();

    for (let idx = 0; idx < points.length; idx++) {
      const p = points[idx];
      // associate by nearest raw position for stability
      let best = -1,
        bestD = this.ASSOCIATE_THRESH + 1;
      for (let i = 0; i < this.tracks.length; i++) {
        if (used.has(i)) continue;
        const t = this.tracks[i];
        const d = Math.hypot(p.x - t.x, p.y - t.y);
        if (d < bestD && d <= this.ASSOCIATE_THRESH) {
          bestD = d;
          best = i;
        }
      }

      if (best === -1) {
        this.tracks.push({
          x: p.x,
          y: p.y,
          fx: p.x,
          fy: p.y,
          prevFx: p.x,
          prevFy: p.y,
          rSm: (this.BASE_R_MIN + this.BASE_R_MAX) * 0.5 * this.thicknessScale,
          aSm: (this.BASE_A_MIN + this.BASE_A_MAX) * 0.5,
          dxHat: 0,
          dyHat: 0,
          active: true,
          lastT: now,
          dwellMs: 0,
          paintActive: false,
          gateMs: 0,
          dripCooldownUntil: 0,
          lostMs: 0,
        });
      } else {
        const t = this.tracks[best];
        used.add(best);
        t.active = true;

        const oldFx = t.fx;
        const oldFy = t.fy;

        const dtMs = Math.max(1, now - t.lastT);
        const dtS = dtMs / 1000;

        // One-Euro filtering
        const fxRes = this.oneEuro(
          p.x,
          t.fx,
          dtS,
          t.dxHat,
          minCutoff,
          beta,
          dCut
        );
        const fyRes = this.oneEuro(
          p.y,
          t.fy,
          dtS,
          t.dyHat,
          minCutoff,
          beta,
          dCut
        );
        const newFx = fxRes.xHat,
          newFy = fyRes.xHat;
        t.dxHat = fxRes.dHat;
        t.dyHat = fyRes.dHat;

        // raw speed from rawPoints (to keep pressure responsive)
        const rp = rawPoints[idx];
        const rawDist = Math.hypot(rp.x - t.x, rp.y - t.y);
        const v = rawDist / dtS;
        const pressure = this.pressureFromSpeed(v);

        // Smooth style from pressure to avoid bumpy dots
        const rTarget =
          this.thicknessScale *
          (this.BASE_R_MIN + (this.BASE_R_MAX - this.BASE_R_MIN) * pressure);
        const aTarget =
          this.BASE_A_MIN +
          (this.BASE_A_MAX - this.BASE_A_MIN) * (0.65 + 0.35 * pressure);
        const kr = 1 - Math.exp(-dtMs / this.WIDTH_TAU_MS);
        const ka = 1 - Math.exp(-dtMs / this.ALPHA_TAU_MS);
        t.rSm += kr * (rTarget - t.rSm);
        t.aSm += ka * (aTarget - t.aSm);

        // filtered movement for drawing
        const fdx = newFx - t.fx;
        const fdy = newFy - t.fy;
        const fDist = Math.hypot(fdx, fdy);

        // gate: start painting only after pinch held a short time
        t.gateMs += dtMs;
        if (!t.paintActive && t.gateMs >= this.PINCH_ON_MS) {
          t.paintActive = true;
          this.stampDot(newFx, newFy, t.rSm, t.aSm); // seed dot (styled)
        }

        // If we lost this track recently and it reappeared nearby, bridge with a curve
        if (t.paintActive && t.lostMs > 0 && t.lostMs <= this.GAP_MAX_MS) {
          const gapDist = Math.hypot(newFx - oldFx, newFy - oldFy);
          // allow farther bridges if the time gap implies plausible speed
          const vAllow = this.V_BRIDGE_MAX * (t.lostMs / 1000);
          const viewportCap = 0.6 * Math.hypot(this.RENDER_W, this.RENDER_H); // diagonal-based
          const allowedDist = Math.max(
            this.GAP_MAX_DIST,
            vAllow,
            viewportCap * 0.3
          );

          // Direction consistency check (avoid wild cross-person bridges)
          const v1x = oldFx - t.prevFx,
            v1y = oldFy - t.prevFy;
          const v2x = newFx - oldFx,
            v2y = newFy - oldFy;
          const dot = v1x * v2x + v1y * v2y;
          const m1 = Math.hypot(v1x, v1y) + 1e-6;
          const m2 = Math.hypot(v2x, v2y) + 1e-6;
          const cos = dot / (m1 * m2);
          const angleOk = cos > Math.cos((120 * Math.PI) / 180); // < 120° turn

          if (gapDist <= allowedDist && angleOk) {
            // Extrapolate an ahead point for smoother end tangent
            const exX = newFx + (newFx - oldFx) * this.CURVE_AHEAD_GAIN;
            const exY = newFy + (newFy - oldFy) * this.CURVE_AHEAD_GAIN;
            // Catmull–Rom bridge between old(new segment start) and new
            this.bridgeCatRom(
              t.prevFx,
              t.prevFy, // P0
              oldFx,
              oldFy, // P1 (start)
              newFx,
              newFy, // P2 (end)
              exX,
              exY, // P3 (ahead)
              t.rSm,
              t.aSm
            );
          }
          t.lostMs = 0;
        }

        if (t.paintActive) {
          if (fDist > 0) {
            this.stampFromToStyled(t.fx, t.fy, newFx, newFy, t.rSm, t.aSm);
          } else {
            this.stampDot(newFx, newFy, t.rSm, t.aSm);
          }

          // dwell tracking (filtered stillness)
          t.dwellMs = fDist <= this.DWELL_MOVE_EPS ? t.dwellMs + dtMs : 0;
          // dwell → drip (unchanged)
          if (t.dwellMs >= this.DRIP_DWELL_MS && now >= t.dripCooldownUntil) {
            const extraSec = (t.dwellMs - this.DRIP_DWELL_MS) / 1000;
            const maxLen = Math.min(
              this.rand(this.DRIP_LEN_BASE[0], this.DRIP_LEN_BASE[1]) +
                this.DRIP_LEN_PER_SEC * extraSec,
              160
            );
            const widthBase =
              this.rand(this.DRIP_WIDTH_BASE[0], this.DRIP_WIDTH_BASE[1]) *
              (1 + this.DRIP_WIDTH_PRESSURE_GAIN * pressure);
            const width =
              widthBase * this.thicknessScale * this.rand(0.9, 1.25);
            const speed =
              this.rand(this.DRIP_SPEED_BASE[0], this.DRIP_SPEED_BASE[1]) *
              (0.9 + 0.5 * pressure) *
              (0.8 + 0.4 * this.thicknessScale);
            this.drips.push({
              x: newFx,
              y: newFy,
              lastDrawY: newFy,
              len: 0,
              maxLen,
              width,
              alpha: this.rand(0.6, 0.95),
              vx: this.rand(this.DRIP_VX[0], this.DRIP_VX[1]),
              speed,
              col: this.currentColor(),
            });
            t.dripCooldownUntil = now + this.DRIP_COOLDOWN_MS;
            t.dwellMs = this.DRIP_DWELL_MS * 0.5;
          }
        }

        // advance
        t.x = rp.x;
        t.y = rp.y;
        t.lastT = now;
        t.prevFx = oldFx;
        t.prevFy = oldFy;
        t.fx = newFx;
        t.fy = newFy;
      }

      if (this.stampsLeft <= 0) break;
    }

    // update lost time for unmatched tracks and keep them briefly for bridging
    for (const t of this.tracks) {
      if (!t.active) {
        const dtLost = Math.max(0, now - t.lastT);
        t.lostMs = Math.min(this.GAP_MAX_MS + 1, t.lostMs + dtLost);
        t.lastT = now;
      }
    }
    // prune only those that have been missing too long or never started painting
    this.tracks = this.tracks.filter(
      (t) => t.active || (t.paintActive && t.lostMs <= this.GAP_MAX_MS)
    );
  }

  private buildRing(): ImageData {
    const T1 = 24,
      T2 = 20;

    this.ringCtx.clearRect(0, 0, this.ML_W, this.ML_H);
    this.ringCtx.filter = `blur(${Math.max(
      1,
      Math.floor(this.outlineOffset / 2)
    )}px)`;
    this.ringCtx.drawImage(this.maskCanvas, 0, 0);
    this.ringCtx.filter = "none";
    const A = this.ringCtx.getImageData(0, 0, this.ML_W, this.ML_H);

    this.ringCtx.clearRect(0, 0, this.ML_W, this.ML_H);
    this.ringCtx.filter = `blur(${Math.max(
      1,
      Math.floor((this.outlineOffset + this.outlineWidth) / 2)
    )}px)`;
    this.ringCtx.drawImage(this.maskCanvas, 0, 0);
    this.ringCtx.filter = "none";
    const B = this.ringCtx.getImageData(0, 0, this.ML_W, this.ML_H);

    const out = new ImageData(this.ML_W, this.ML_H);
    for (let i = 0; i < out.data.length; i += 4) {
      const vA = A.data[i],
        vB = B.data[i];
      const on = vB > T2 && !(vA > T1) ? 255 : 0;
      out.data[i] = out.data[i + 1] = out.data[i + 2] = on;
      out.data[i + 3] = 255;
    }
    return out;
  }

  private drawHalftoneRing(ring: ImageData) {
    this.octx.clearRect(0, 0, this.RENDER_W, this.RENDER_H);
    const data = ring.data;
    const scaleX = this.RENDER_W / this.ML_W;
    const scaleY = this.RENDER_H / this.ML_H;
    const CELL = 6;
    const layers = [
      { dx: 0, dy: 0, col: "#33d1ff" },
      { dx: 1.5, dy: 0.5, col: "#ff3bd1" },
      { dx: -1, dy: -0.5, col: "#ffd133" },
    ];
    for (const L of layers) {
      this.octx.fillStyle = L.col;
      for (let y = 0; y < this.ML_H; y++) {
        for (let x = 0; x < this.ML_W; x++) {
          const on = data[(y * this.ML_W + x) * 4] > 127;
          if (!on) continue;
          const cx = Math.floor((x * scaleX) / CELL) * CELL + L.dx;
          const cy = Math.floor((y * scaleY) / CELL) * CELL + L.dy;
          this.octx.beginPath();
          this.octx.arc(cx, cy, CELL * 0.42, 0, Math.PI * 2);
          this.octx.fill();
        }
      }
    }
  }

  // ---------- per-frame ----------
  drawFrame(ctx: CanvasRenderingContext2D, dt: number) {
    // reset budget
    this.stampsLeft = this.STAMP_BUDGET_PER_FRAME;

    // Outline
    if (this.segReady) {
      const ring = this.buildRing();
      this.drawHalftoneRing(ring);
      ctx.drawImage(this.outlineCanvas, 0, 0, this.RENDER_W, this.RENDER_H);
    }

    const handSets = this.handsRes.multiHandLandmarks ?? [];

    // --- Detect pinches for drawing ---
    const pinches: { x: number; y: number }[] = [];
    const rawPinches: { x: number; y: number }[] = [];
    this.prevPinchByIndex.length = handSets.length; // ensure size
    for (let i = 0; i < handSets.length; i++) {
      const lms = handSets[i];
      const tip = lms[8],
        thumb = lms[4];
      if (!tip || !thumb) continue;

      const s = this.palmScale(lms);
      const dist = Math.hypot(tip.x - thumb.x, tip.y - thumb.y);
      const wasPinching = !!this.prevPinchByIndex[i];

      const onT = this.PINCH_ON_FACTOR * s;
      const offT = this.PINCH_OFF_FACTOR * s;

      const isPinch = wasPinching ? dist < offT : dist < onT;
      this.prevPinchByIndex[i] = isPinch;

      if (isPinch) {
        const px = (1 - tip.x) * this.RENDER_W;
        const py = tip.y * this.RENDER_H;
        pinches.push({ x: px, y: py });
        rawPinches.push({ x: px, y: py });
      }
    }

    // --- Open-hand color cycle (one per open→close), only when NOT drawing ---
    let anyOpen = false;
    if (pinches.length === 0) {
      for (const lms of handSets) {
        if (this.classifyOpenHand(lms)) {
          anyOpen = true;
          break;
        }
      }
      if (anyOpen && !this.wasAnyOpen) this.cycleColor();
      this.wasAnyOpen = anyOpen;
    } else {
      // while drawing, ignore color gesture and reset the edge detector
      this.wasAnyOpen = false;
    }

    // Paint & drips with stabilized tracks
    const now = performance.now();
    this.updatePinchTracks(pinches, rawPinches, now);
    this.stepAndDrawDrips(dt);

    // Composite paint
    ctx.drawImage(this.paintCanvas, 0, 0, this.RENDER_W, this.RENDER_H);
  }
}
