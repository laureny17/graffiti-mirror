import { Graffiti } from "./graffiti";
import "./style.css";

// ---------- Canvas + DPR ----------
const canvas = document.querySelector<HTMLCanvasElement>("#main");
if (!canvas) throw new Error("Canvas #main not found");
const ctx = canvas.getContext("2d");
if (!ctx) throw new Error("2D context not available");
ctx.imageSmoothingEnabled = true; // smoothing only affects bg image

let RENDER_W = window.innerWidth;
let RENDER_H = window.innerHeight;
let DPR = Math.max(1, window.devicePixelRatio || 1);

// Graffiti engine
let gfx: Graffiti | null = null;

function resizeCanvas() {
  RENDER_W = window.innerWidth;
  RENDER_H = window.innerHeight;
  DPR = Math.max(1, window.devicePixelRatio || 1);

  canvas.width = Math.round(RENDER_W * DPR);
  canvas.height = Math.round(RENDER_H * DPR);

  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.imageSmoothingEnabled = true;

  gfx?.resize(RENDER_W, RENDER_H, DPR);
}
window.addEventListener("resize", resizeCanvas);
resizeCanvas();

// ---------- UI (setup panel) ----------
const panel = document.getElementById("panel")!;
const sel = document.getElementById("cameraSelect") as HTMLSelectElement;
const refreshBtn = document.getElementById("refresh") as HTMLButtonElement;
const fsBtn = document.getElementById("fs") as HTMLButtonElement;
const mirrorChk = document.getElementById("mirror") as HTMLInputElement;

// Optional fade controls (seconds + target opacity 0..1)
const fadeTimeInput = document.getElementById(
  "fadeTime"
) as HTMLInputElement | null;
const fadeOpacityInput = document.getElementById(
  "fadeOpacity"
) as HTMLInputElement | null;

// NEW: thickness + stabilize + color toggles
const thicknessInput = document.getElementById(
  "thickness"
) as HTMLInputElement | null;
const stabilizeInput = document.getElementById(
  "stabilize"
) as HTMLInputElement | null;
const colorList = document.getElementById("colors") as HTMLDivElement | null;

// camera preview overlay
const preview = document.getElementById("preview") as HTMLDivElement;

// ---------- Control panel events ----------
function applyFadeControls() {
  if (!gfx) return;
  if (fadeTimeInput) {
    const t = Number(fadeTimeInput.value) * 1000;
    if (Number.isFinite(t)) gfx.setFadeTime(t);
  }
  if (fadeOpacityInput) {
    const p = Number(fadeOpacityInput.value);
    if (Number.isFinite(p)) gfx.setFadeOpacity(p);
  }
}
fadeTimeInput?.addEventListener("input", applyFadeControls);
fadeOpacityInput?.addEventListener("input", applyFadeControls);

function applyThickness() {
  if (!gfx || !thicknessInput) return;
  const v = Number(thicknessInput.value);
  if (Number.isFinite(v)) gfx.setThicknessScale(v);
}
function applyStabilize() {
  if (!gfx || !stabilizeInput) return;
  const v = Number(stabilizeInput.value);
  if (Number.isFinite(v)) gfx.setStabilize(v);
}
thicknessInput?.addEventListener("input", applyThickness);
stabilizeInput?.addEventListener("input", applyStabilize);

// Build color swatches (click to enable/disable; must keep >=1 enabled)
const PALETTE = [
  "#FCFFEF",
  "#F353DD",
  "#FF9AF5",
  "#E1f060",
  "#7A9CFF",
  "#3C3AA3",
];
let enabled = new Array(PALETTE.length).fill(true);

function renderColorUI() {
  if (!colorList) return;
  colorList.innerHTML = "";
  const onCount = enabled.filter(Boolean).length;

  PALETTE.forEach((hex, i) => {
    const btn = document.createElement("button");
    btn.className = "swatch" + (enabled[i] ? "" : " off");
    btn.title = hex;
    btn.style.setProperty("--swatch", hex);
    btn.addEventListener("click", () => {
      // prevent turning off the last remaining color
      if (enabled[i] && onCount <= 1) return;
      enabled[i] = !enabled[i];
      // ensure at least one remains enabled
      if (!enabled.some(Boolean)) enabled[i] = true;
      gfx?.setEnabledColors(enabled);
      renderColorUI();
    });
    colorList.appendChild(btn);
  });
}

// ---------- Background ----------
const wall = new Image();
wall.src = "/wall.png";
wall.onerror = (e) => console.error("Wall image failed to load", e);

// ---------- Video ----------
const video = document.createElement("video");
video.autoplay = true;
video.playsInline = true;
video.muted = true;

let mirrorPreview = true; // mirror in setup
let currentDeviceId: string | null = null;
let currentStream: MediaStream | null = null;

// ---------- Fullscreen ----------
function enterFullscreen() {
  document.documentElement.requestFullscreen().catch((err) => {
    console.error("FS error:", err);
  });
}
function exitFullscreen() {
  document.exitFullscreen().catch(() => {});
}
function inFullscreen() {
  return !!document.fullscreenElement;
}
fsBtn.addEventListener("click", () => enterFullscreen());
document.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (k === "f") inFullscreen() ? exitFullscreen() : enterFullscreen();
});
document.addEventListener("fullscreenchange", () => {
  const fs = !!document.fullscreenElement;
  panel.style.display = fs ? "none" : "flex";
  preview.classList.toggle("hidden", fs);
});
mirrorChk.checked = mirrorPreview;
mirrorChk.addEventListener("change", () => {
  mirrorPreview = mirrorChk.checked;
  video.style.transform = mirrorPreview ? "scaleX(-1)" : "none";
});

// ---------- Devices ----------
async function listCameras(): Promise<MediaDeviceInfo[]> {
  try {
    await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  } catch {}
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices.filter((d) => d.kind === "videoinput");
}
async function populateCameraSelect() {
  const cams = await listCameras();
  sel.innerHTML = "";
  cams.forEach((cam, i) => {
    const opt = document.createElement("option");
    opt.value = cam.deviceId;
    opt.textContent = cam.label || `Camera ${i + 1}`;
    sel.appendChild(opt);
  });
  if (currentDeviceId) {
    const found = [...sel.options].find((o) => o.value === currentDeviceId);
    if (found) sel.value = currentDeviceId!;
  } else if (sel.options.length) {
    sel.selectedIndex = sel.options.length - 1;
  }
}
refreshBtn.addEventListener("click", populateCameraSelect);
sel.addEventListener("change", async () => {
  await startCamera(sel.value);
});

function stopCurrentStream() {
  if (currentStream) {
    currentStream.getTracks().forEach((t) => t.stop());
    currentStream = null;
  }
}
async function startCamera(deviceId?: string) {
  stopCurrentStream();
  const cams = await listCameras();
  let target = cams.at(-1) ?? cams[0];
  if (deviceId) target = cams.find((c) => c.deviceId === deviceId) ?? target;
  if (!target) {
    console.warn("No camera found; continuing without video.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        deviceId: { exact: target.deviceId },
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30 },
      },
      audio: false,
    });
    currentStream = stream;
    currentDeviceId = target.deviceId;
    video.srcObject = stream;
    await video.play();

    preview.innerHTML = "";
    preview.appendChild(video);
    video.style.transform = mirrorPreview ? "scaleX(-1)" : "none";
    video.muted = true;
  } catch (err) {
    console.error("Error starting camera:", err);
  }

  const found = [...sel.options].find((o) => o.value === currentDeviceId);
  if (found && currentDeviceId) sel.value = currentDeviceId;
}

// ---------- Render loop ----------
let lastT = performance.now();
function renderLoop() {
  const now = performance.now();
  const dt = now - lastT;
  lastT = now;

  // if (wall.complete) ctx.drawImage(wall, 0, 0, RENDER_W, RENDER_H);
  // else {
  ctx.fillStyle = "#111";
  ctx.fillRect(0, 0, RENDER_W, RENDER_H);
  // }

  if (gfx) {
    gfx.drawFrame(ctx, dt);
    gfx.fadePaint(dt);
  }
  requestAnimationFrame(renderLoop);
}

// ---------- Init all ----------
async function init() {
  await populateCameraSelect();
  await startCamera(sel.value || undefined);

  gfx = new Graffiti({
    renderW: RENDER_W,
    renderH: RENDER_H,
    dpr: DPR,
    mlW: 320,
    mlH: 180,
    outlineOffset: 22,
    outlineWidth: 10,
  });
  gfx.attachVideo(video);
  await gfx.initModels();

  // initial UI -> engine
  applyFadeControls();
  applyThickness();
  applyStabilize();
  renderColorUI();
  if (gfx) gfx.setEnabledColors(enabled);

  renderLoop();
}
init().catch(console.error);
