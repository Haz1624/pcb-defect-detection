const IMG_SIZE = 640;
const CLASSES = [
  "insufficient_solder",
  "excess_solder",
  "solder_bridge",
  "solder_void",
  "missing_component",
  "shifted_component",
  "burn",
  "physical_damage",
  "oxidation",
];
const CRITICAL_CLASSES = new Set([
  "solder_bridge",
  "missing_component",
  "insufficient_solder",
  "burn",
  "physical_damage",
]);
const CLASS_COLORS = {
  insufficient_solder: "#f59e0b",
  excess_solder: "#0284c7",
  solder_bridge: "#dc2626",
  solder_void: "#0d9488",
  missing_component: "#ea580c",
  shifted_component: "#16a34a",
  burn: "#b91c1c",
  physical_damage: "#e11d48",
  oxidation: "#0891b2",
};
const REAL_SAMPLES = Array.from(
  { length: 30 },
  (_, i) => `real_pcb_${String(i + 1).padStart(2, "0")}.jpg`,
);

const confSlider = document.getElementById("confSlider");
const iouSlider = document.getElementById("iouSlider");
const confVal = document.getElementById("confVal");
const iouVal = document.getElementById("iouVal");
const overlayToggleGroup = document.getElementById("overlayToggleGroup");
const segAnnotated = document.getElementById("segAnnotated");
const segRaw = document.getElementById("segRaw");
const exportCsvBtn2 = document.getElementById("exportCsvBtn2");
const cameraBtn = document.getElementById("cameraBtn");
const batchSimBtn = document.getElementById("batchSimBtn");
const fileInput = document.getElementById("fileInput");
const viewportCard = document.getElementById("viewportCard");
const viewportFrame = document.getElementById("viewportFrame");
const dropZone = document.getElementById("dropZone");
const sampleStrip = document.getElementById("sampleStrip");
const outputCanvas = document.getElementById("outputCanvas");
const cameraVideo = document.getElementById("cameraVideo");
const liveOverlayCanvas = document.getElementById("liveOverlayCanvas");
const cameraPill = document.getElementById("cameraPill");
const cameraPillText = document.getElementById("cameraPillText");
const cameraBar = document.getElementById("cameraBar");
const captureBtn = document.getElementById("captureBtn");
const liveScanBtn = document.getElementById("liveScanBtn");
const flipCameraBtn = document.getElementById("flipCameraBtn");
const closeCameraBtn = document.getElementById("closeCameraBtn");
const placeholderMsg = document.getElementById("placeholderMsg");
const thresholdSheet = document.getElementById("thresholdSheet");
const settingsSheetBtn = document.getElementById("settingsSheetBtn");
const closeSettingsSheetBtn = document.getElementById("closeSettingsSheetBtn");
const toastContainer = document.getElementById("toastContainer");
const qaGateBanner = document.getElementById("qaGateBanner");
const qaBadge = document.getElementById("qaBadge");

const $ = (id) => document.getElementById(id);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const escapeHtml = (text) =>
  text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const label = (name) => name.replaceAll("_", " ");
let busy = false;

let ortSession = null;
let lastImage = null;
let lastFilename = "pcb.jpg";
let lastResult = null;
let showingRaw = false;
let sliderTimer = null;
let realIdx = 0;

let batchRunning = false;
let batchAbort = false;
let cameraStream = null;
let cameraActive = false;
let liveScanning = false;
let facingMode = "environment";
let inFlightInference = Promise.resolve();

function setOverlayToggleEnabled(enabled, tooltipText) {
  const tip = tooltipText || (enabled ? "Toggle Annotated / Raw (A)" : "Load a board first");
  segAnnotated.disabled = !enabled;
  segRaw.disabled = !enabled;
  overlayToggleGroup.classList.toggle("is-disabled", !enabled);
  overlayToggleGroup.setAttribute("title", tip);
  segAnnotated.setAttribute("title", tip);
  segRaw.setAttribute("title", tip);
}
setOverlayToggleEnabled(false, "Load a board first");

function showToast(title, subtitle, tone = "") {
  if (!toastContainer) return;
  while (toastContainer.children.length >= 2) {
    toastContainer.removeChild(toastContainer.firstChild);
  }
  const el = document.createElement("div");
  el.className = `toast ${tone}`.trim();
  el.setAttribute("role", "status");
  el.innerHTML = `<div class="toast-title">${escapeHtml(title)}</div>${subtitle ? `<div class="toast-sub">${escapeHtml(subtitle)}</div>` : ""}`;
  toastContainer.appendChild(el);
  requestAnimationFrame(() => el.classList.add("visible"));
  setTimeout(() => {
    el.classList.remove("visible");
    setTimeout(() => {
      if (el.parentNode) el.parentNode.removeChild(el);
    }, 200);
  }, 3200);
}

/* Render 30-board horizontal sample thumbnail strip */
function initSampleStrip() {
  if (!sampleStrip) return;
  sampleStrip.innerHTML = REAL_SAMPLES.map((fname, idx) => {
    const num = String(idx + 1).padStart(2, "0");
    return `
      <button type="button" class="sample-thumb" data-sample-idx="${idx}" disabled title="Inspect ${fname}" aria-label="Inspect sample ${num} (${fname})" aria-pressed="false">
        <img src="/samples/${fname}" alt="" decoding="async" />
        <span class="sample-thumb-num">${num}</span>
      </button>
    `;
  }).join("");
  sampleStrip.addEventListener("click", (e) => {
    const btn = e.target.closest(".sample-thumb");
    if (!btn || btn.disabled || batchRunning) return;
    const idx = Number(btn.dataset.sampleIdx);
    if (Number.isInteger(idx)) withProgress(() => inspectSampleByIndex(idx));
  });
}

function setActiveSampleThumb(idx) {
  if (!sampleStrip) return;
  sampleStrip.querySelectorAll(".sample-thumb").forEach((btn) => {
    const isMatch = Number(btn.dataset.sampleIdx) === idx;
    btn.classList.toggle("active", isMatch);
    btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
    if (isMatch) {
      const left = btn.offsetLeft;
      if (
        left < sampleStrip.scrollLeft ||
        left + btn.offsetWidth > sampleStrip.scrollLeft + sampleStrip.clientWidth
      )
        sampleStrip.scrollLeft = left;
    }
  });
}

initSampleStrip();

/* Theme toggle (Light / Dark) */
const themeToggleBtn = document.getElementById("themeToggleBtn");
const themeIconMoon = document.getElementById("themeIconMoon");
const themeIconSun = document.getElementById("themeIconSun");

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const isDark = theme === "dark";
  themeIconMoon.style.display = isDark ? "none" : "block";
  themeIconSun.style.display = isDark ? "block" : "none";
  themeToggleBtn.setAttribute(
    "aria-label",
    isDark ? "Switch to light mode" : "Switch to dark mode",
  );
  themeToggleBtn.setAttribute("title", isDark ? "Switch to light mode" : "Switch to dark mode");
  try {
    localStorage.setItem("vision_inspect_theme", theme);
  } catch (e) {}
}

const savedTheme = (() => {
  try {
    return localStorage.getItem("vision_inspect_theme");
  } catch (e) {
    return null;
  }
})();
applyTheme(savedTheme === "dark" ? "dark" : "light");

themeToggleBtn.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme");
  applyTheme(current === "dark" ? "light" : "dark");
});

const session = {
  inspected: 0,
  passed: 0,
  failed: 0,
  totalInferMs: 0,
  totalDefects: 0,
  defectCounts: {},
  history: [],
};

const titles = {
  inspect: "PCB inspection",
  analytics: "Session analytics",
  benchmarks: "Model & benchmarks",
};
const metrics = $("metrics");
const confirmReset = $("confirmReset");
function switchView(view) {
  if (view !== "inspect" && cameraActive) stopCamera();
  document
    .querySelectorAll(".view-panel")
    .forEach((panel) => panel.classList.toggle("active", panel.id === "view-" + view));
  document.querySelectorAll(".nav-item").forEach((btn) => {
    if (btn.dataset.view === view) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });
  $("pageTitle").textContent = titles[view];
  $("pageTitle").classList.toggle("sr", view === "inspect");
  if (view === "analytics") $("view-analytics").prepend(metrics);
  else $("view-inspect").append(metrics);
  window.scrollTo(0, 0);
}
document
  .querySelectorAll(".nav-item")
  .forEach((btn) => (btn.onclick = () => switchView(btn.dataset.view)));
document.querySelector(".brand").onclick = (e) => {
  e.preventDefault();
  switchView("inspect");
};
$("goAnalytics").onclick = () => switchView("analytics");
settingsSheetBtn.onclick = () => thresholdSheet.showModal();
closeSettingsSheetBtn.onclick = $("done").onclick = () => thresholdSheet.close();
$("defaults").onclick = () => {
  for (const input of [confSlider, iouSlider]) {
    input.value = input.defaultValue;
    input.dispatchEvent(new Event("input"));
  }
};
function updateArrows() {
  $("prevSamples").disabled = sampleStrip.scrollLeft < 1;
  $("nextSamples").disabled =
    sampleStrip.scrollLeft + sampleStrip.clientWidth >= sampleStrip.scrollWidth - 1;
}
for (const [id, sign] of [
  ["prevSamples", -1],
  ["nextSamples", 1],
]) {
  $(id).onclick = () =>
    sampleStrip.scrollBy({
      left: sign * sampleStrip.clientWidth,
      behavior: reducedMotion.matches ? "instant" : "smooth",
    });
}
sampleStrip.addEventListener("scroll", updateArrows);
new ResizeObserver(updateArrows).observe(sampleStrip);
function syncControls() {
  const blocked = busy || batchRunning;
  sampleStrip.inert = blocked;
  $("newBoard").disabled = blocked;
  $("resetStatsBtn2").disabled = blocked || !session.inspected;
  batchSimBtn.disabled = !ortSession || busy;
  cameraBtn.disabled = !ortSession || blocked;
  settingsSheetBtn.disabled = blocked;
  $("uploadBtn").disabled = blocked;
  viewportCard.setAttribute("aria-busy", String(busy));
  for (const input of [confSlider, iouSlider, $("defaults")]) input.disabled = blocked;
}
async function withProgress(action) {
  if (busy || batchRunning) return;
  busy = true;
  clearTimeout(sliderTimer);
  syncControls();
  try {
    await action();
  } catch (err) {
    console.error(err);
    showToast("Inspection failed", "Try another image or reload the app.", "FAIL");
    setActiveSampleThumb(-1);
    if (cameraActive) stopCamera();
    if (!lastImage) clearBoard();
  } finally {
    busy = false;
    syncControls();
  }
}

/* ONNX Runtime Web initialization (WebGPU -> WASM auto-acceleration with warmup check) */
let activeRuntimeLabel = "ONNX WASM";

async function initOnnxEngine() {
  const dot = document.getElementById("runtimeDot");
  const dotMobile = document.getElementById("runtimeDotMobile");
  const engineModeEl = document.getElementById("engineMode");
  const engineModeMobileEl = document.getElementById("engineModeMobile");
  const inferLabelEl = document.getElementById("inferEngineLabel");
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    ort.env.wasm.numThreads = 1;

    let loadedSession = null;
    let usedWebGpu = false;

    if (typeof navigator !== "undefined" && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          const gpuSession = await ort.InferenceSession.create("/models/yolo26s_int8.onnx", {
            executionProviders: ["webgpu", "wasm"],
          });
          // Warmup & benchmark: only keep WebGPU if it executes natively (< 350 ms)
          // without Dynamic INT8 CPU<->GPU copy fallback ping-pong
          const dummy = new ort.Tensor("float32", new Float32Array(1 * 3 * IMG_SIZE * IMG_SIZE), [
            1,
            3,
            IMG_SIZE,
            IMG_SIZE,
          ]);
          const feeds = {};
          feeds[gpuSession.inputNames[0]] = dummy;
          await gpuSession.run(feeds);
          const tStart = performance.now();
          const outMap = await gpuSession.run(feeds);
          const gpuMs = performance.now() - tStart;
          const outTensor = outMap[gpuSession.outputNames[0]];
          if (
            gpuMs < 350 &&
            outTensor &&
            outTensor.data &&
            outTensor.data.length > 0 &&
            Number.isFinite(outTensor.data[0])
          ) {
            loadedSession = gpuSession;
            usedWebGpu = true;
          } else {
            console.info(
              `WebGPU INT8 fallback took ${gpuMs.toFixed(0)}ms; selecting faster ONNX WASM.`,
            );
          }
        }
      } catch (gpuErr) {
        console.info(
          "WebGPU unavailable or unsupported for INT8 op; falling back to WASM:",
          gpuErr,
        );
      }
    }

    if (!loadedSession) {
      loadedSession = await ort.InferenceSession.create("/models/yolo26s_int8.onnx", {
        executionProviders: ["wasm"],
      });
    }

    ortSession = loadedSession;
    activeRuntimeLabel = usedWebGpu ? "ONNX WebGPU" : "ONNX WASM";
    dot.classList.add("ready");
    if (dotMobile) dotMobile.classList.add("ready");
    engineModeEl.textContent = "Model ready";
    engineModeEl.title = activeRuntimeLabel;
    if (engineModeMobileEl) engineModeMobileEl.textContent = activeRuntimeLabel;
    if (inferLabelEl) inferLabelEl.textContent = activeRuntimeLabel;
    document.getElementById("kpiFps").textContent = activeRuntimeLabel;
    syncControls();
    cameraBtn.disabled = false;
    batchSimBtn.disabled = false;
    if (sampleStrip) {
      sampleStrip.querySelectorAll(".sample-thumb").forEach((btn) => {
        btn.disabled = false;
      });
    }
    placeholderMsg.className = "drop-zone-status ready";
    placeholderMsg.textContent = "";
  } catch (err) {
    console.error(err);
    dot.classList.add("error");
    if (dotMobile) dotMobile.classList.add("error");
    engineModeEl.textContent = "Load error";
    if (engineModeMobileEl) engineModeMobileEl.textContent = "Load error";
    placeholderMsg.className = "drop-zone-status error";
    placeholderMsg.textContent =
      "Could not load the model. Check your connection and refresh the page.";
  }
}

/* Offline-Capable PWA Service Worker & Install Prompt */
let deferredInstallPrompt = null;
const installPwaBtnMobile = document.getElementById("installPwaBtnMobile");

function setInstallButtonsVisible(visible) {
  const disp = visible ? "inline-flex" : "none";
  if (installPwaBtnMobile) installPwaBtnMobile.style.display = disp;
}

async function triggerInstallPrompt() {
  if (!deferredInstallPrompt) return;
  deferredInstallPrompt.prompt();
  await deferredInstallPrompt.userChoice;
  deferredInstallPrompt = null;
  setInstallButtonsVisible(false);
}

window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  deferredInstallPrompt = e;
  setInstallButtonsVisible(true);
});

if (installPwaBtnMobile) installPwaBtnMobile.addEventListener("click", triggerInstallPrompt);

window.addEventListener("appinstalled", () => {
  deferredInstallPrompt = null;
  setInstallButtonsVisible(false);
});

if (import.meta.env.PROD && "serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  });
}

function preprocessLetterbox(img) {
  const origW = img.videoWidth || img.naturalWidth || img.width;
  const origH = img.videoHeight || img.naturalHeight || img.height;
  const scale = Math.min(IMG_SIZE / origW, IMG_SIZE / origH);
  const newW = Math.round(origW * scale);
  const newH = Math.round(origH * scale);
  const padW = (IMG_SIZE - newW) / 2;
  const padH = (IMG_SIZE - newH) / 2;

  const off = document.createElement("canvas");
  off.width = IMG_SIZE;
  off.height = IMG_SIZE;
  const ctx = off.getContext("2d");
  ctx.fillStyle = "rgb(114, 114, 114)";
  ctx.fillRect(0, 0, IMG_SIZE, IMG_SIZE);
  ctx.drawImage(img, Math.round(padW), Math.round(padH), newW, newH);

  const pixels = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
  const area = IMG_SIZE * IMG_SIZE;
  const floatData = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    const idx = i * 4;
    floatData[i] = pixels[idx] / 255.0;
    floatData[area + i] = pixels[idx + 1] / 255.0;
    floatData[2 * area + i] = pixels[idx + 2] / 255.0;
  }
  const tensor = new ort.Tensor("float32", floatData, [1, 3, IMG_SIZE, IMG_SIZE]);
  return { tensor, scale, padW, padH, origW, origH };
}

function computeIoU(a, b) {
  const xx1 = Math.max(a[0], b[0]);
  const yy1 = Math.max(a[1], b[1]);
  const xx2 = Math.min(a[2], b[2]);
  const yy2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, xx2 - xx1) * Math.max(0, yy2 - yy1);
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return inter / Math.max(areaA + areaB - inter, 1e-6);
}

function postprocessYolo(outputTensor, meta, confThresh, iouThresh) {
  const data = outputTensor.data;
  const dims = outputTensor.dims;
  const features = dims[1];
  const numAnchors = dims[2];
  const numClasses = features - 4;

  const candidates = [];
  for (let i = 0; i < numAnchors; i++) {
    let bestCls = 0;
    let bestScore = 0;
    for (let c = 0; c < numClasses; c++) {
      const score = data[(4 + c) * numAnchors + i];
      if (score > bestScore) {
        bestScore = score;
        bestCls = c;
      }
    }
    if (bestScore < confThresh) continue;

    const cx = data[i];
    const cy = data[numAnchors + i];
    const bw = data[2 * numAnchors + i];
    const bh = data[3 * numAnchors + i];

    const x1 = Math.max(0, Math.min(meta.origW, (cx - bw / 2 - meta.padW) / meta.scale));
    const y1 = Math.max(0, Math.min(meta.origH, (cy - bh / 2 - meta.padH) / meta.scale));
    const x2 = Math.max(0, Math.min(meta.origW, (cx + bw / 2 - meta.padW) / meta.scale));
    const y2 = Math.max(0, Math.min(meta.origH, (cy + bh / 2 - meta.padH) / meta.scale));

    candidates.push({
      class_id: bestCls,
      class_name: CLASSES[bestCls] || `class_${bestCls}`,
      confidence: bestScore,
      bbox: [x1, y1, x2, y2],
    });
  }

  candidates.sort((a, b) => b.confidence - a.confidence);
  const kept = [];
  const suppressed = new Uint8Array(candidates.length);
  for (let i = 0; i < candidates.length; i++) {
    if (suppressed[i]) continue;
    kept.push(candidates[i]);
    for (let j = i + 1; j < candidates.length; j++) {
      if (suppressed[j] || candidates[j].class_id !== candidates[i].class_id) continue;
      if (computeIoU(candidates[i].bbox, candidates[j].bbox) > iouThresh) {
        suppressed[j] = 1;
      }
    }
  }
  return kept;
}

function drawDetections(ctx, w, h, detections) {
  const scaleStroke = Math.max(2, Math.round(Math.min(w, h) / 250));
  const fontSize = Math.max(12, Math.round(Math.min(w, h) / 40));
  ctx.font = `600 ${fontSize}px Inter, -apple-system, sans-serif`;

  const placedLabels = [];
  for (const det of detections) {
    const [x1, y1, x2, y2] = det.bbox;
    const color = CLASS_COLORS[det.class_name] || "#0f62fe";
    ctx.strokeStyle = color;
    ctx.lineWidth = scaleStroke;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const label = `${det.class_name.replaceAll("_", " ")} ${(det.confidence * 100).toFixed(0)}%`;
    const tw = ctx.measureText(label).width;
    const lw = tw + 10;
    const th = fontSize + 7;
    const lx = Math.max(0, Math.min(x1, w - lw));
    let ly = Math.max(th, y1);

    for (let attempt = 0; attempt < 4; attempt++) {
      const hit = placedLabels.find(
        (b) => lx < b.x2 + 2 && lx + lw > b.x1 - 2 && ly - th < b.y2 + 2 && ly > b.y1 - 2,
      );
      if (!hit) break;
      ly = hit.y2 + th + 2;
      if (ly > h) {
        ly = Math.max(th, y2 + th);
        if (ly > h) ly = h;
        break;
      }
    }
    placedLabels.push({ x1: lx, y1: ly - th, x2: lx + lw, y2: ly });

    ctx.fillStyle = color;
    ctx.fillRect(lx, ly - th, lw, th);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, lx + 5, ly - 5);
  }
}

function drawInspectionCanvas(img, result, rawOnly = false) {
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  outputCanvas.width = w;
  outputCanvas.height = h;
  outputCanvas.style.display = "block";
  dropZone.style.display = "none";
  viewportCard.classList.add("has-board");

  const ctx = outputCanvas.getContext("2d");
  ctx.drawImage(img, 0, 0, w, h);
  if (rawOnly || !result) return;
  drawDetections(ctx, w, h, result.detections);
}

function drawLiveOverlay(w, h, detections) {
  if (liveOverlayCanvas.width !== w || liveOverlayCanvas.height !== h) {
    liveOverlayCanvas.width = w;
    liveOverlayCanvas.height = h;
  }
  const ctx = liveOverlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  if (detections && detections.length) {
    drawDetections(ctx, w, h, detections);
  }
}

function renderParetoMarkup(sortedClasses) {
  if (!sortedClasses.length) {
    return "No defects recorded this session.";
  }
  const maxVal = sortedClasses[0][1];
  return `<div class="pareto-list">${sortedClasses
    .map(([cls, cnt]) => {
      const color = CLASS_COLORS[cls] || "#0f62fe";
      return `
    <div class="pareto-item">
      <span class="pareto-name"><span class="swatch" style="background:${color}"></span><span class="pareto-name-text">${label(cls)}</span></span>
      <div class="pareto-bar-bg"><div class="pareto-bar-fill" style="width:${Math.max(6, (cnt / maxVal) * 100)}%; background:${color};"></div></div>
      <span class="pareto-count">${cnt}</span>
    </div>
  `;
    })
    .join("")}</div>`;
}

function renderSessionAnalytics() {
  document.getElementById("kpiTotal").textContent = session.inspected;
  document.getElementById("kpiPassFail").textContent =
    `${session.passed} passed · ${session.failed} failed`;
  const kpiYieldEl = document.getElementById("kpiYield");
  const kpiLatencyEl = document.getElementById("kpiLatency");
  if (session.inspected) {
    kpiYieldEl.textContent = `${((session.passed / session.inspected) * 100).toFixed(1)}%`;
    const avg = session.totalInferMs / session.inspected;
    kpiLatencyEl.textContent = `${avg.toFixed(1)} ms`;
    document.getElementById("kpiFps").textContent =
      `Effective: ${(1000 / Math.max(avg, 0.1)).toFixed(1)} FPS`;
  } else {
    kpiYieldEl.textContent = "—";
    kpiLatencyEl.textContent = "—";
    document.getElementById("kpiFps").textContent = ortSession
      ? activeRuntimeLabel
      : "ONNX Runtime Web";
  }

  document.getElementById("kpiDefects").textContent = session.totalDefects;
  const sortedClasses = Object.entries(session.defectCounts).sort((a, b) => b[1] - a[1]);
  document.getElementById("kpiTopDefect").textContent = sortedClasses.length
    ? `Top class: ${label(sortedClasses[0][0])} (${sortedClasses[0][1]})`
    : "Top class: none";

  const paretoHtml = renderParetoMarkup(sortedClasses);
  metrics.classList.toggle("populated", session.inspected > 0);
  syncControls();
  document.getElementById("paretoChartFull").innerHTML = paretoHtml;

  const hasHistory = session.history.length > 0;

  exportCsvBtn2.disabled = !hasHistory;

  if (!hasHistory) {
    document.getElementById("historyTableFull").innerHTML =
      `<tr class="empty-row"><td colspan="6" class="empty-cell">No boards inspected yet.</td></tr>`;
  } else {
    document.getElementById("historyTableFull").innerHTML = session.history
      .map(
        (h) => `
      <tr>
        <td class="td-num" data-label="Time">${h.time}</td>
        <td class="td-strong" data-label="Board">${escapeHtml(h.board)}</td>
        <td data-label="Status"><span class="status-badge status-badge-sm ${h.qa}">${h.qa}</span></td>
        <td data-label="Defects">${h.defects}</td>
        <td class="td-num" data-label="Classes">${label(h.classes) || "—"}</td>
        <td class="td-num" data-label="Inference">${h.inferMs} ms</td>
      </tr>
    `,
      )
      .join("");
  }
}

function runInferenceSerialized(source) {
  const task = inFlightInference.then(async () => {
    if (!ortSession) return null;
    const confThresh = Number(confSlider.value);
    const iouThresh = Number(iouSlider.value);

    const t0 = performance.now();
    const meta = preprocessLetterbox(source);
    const t1 = performance.now();

    const feeds = {};
    feeds[ortSession.inputNames[0]] = meta.tensor;
    const outMap = await ortSession.run(feeds);
    const t2 = performance.now();

    const detections = postprocessYolo(
      outMap[ortSession.outputNames[0]],
      meta,
      confThresh,
      iouThresh,
    );
    const t3 = performance.now();

    const preMs = Number((t1 - t0).toFixed(1));
    const infMs = Number((t2 - t1).toFixed(1));
    const postMs = Number((t3 - t2).toFixed(1));
    const totalMs = Number((t3 - t0).toFixed(1));

    const criticalFound = [
      ...new Set(detections.map((d) => d.class_name).filter((c) => CRITICAL_CLASSES.has(c))),
    ];
    const qaStatus = detections.length > 0 ? "FAIL" : "PASS";
    return {
      qa_status: qaStatus,
      critical_defects: criticalFound,
      detections,
      preprocess_ms: preMs,
      inference_ms: infMs,
      postprocess_ms: postMs,
      total_ms: totalMs,
      width: meta.origW,
      height: meta.origH,
    };
  });
  inFlightInference = task.catch(() => null);
  return task;
}

function resetQaReport() {
  qaGateBanner.className = "qa-gate-banner";
  qaBadge.className = "status-badge qa-gate-badge";
  qaBadge.textContent = "READY";
  document.getElementById("verdictSub").textContent = "Capture a board or start live scan.";
  document.getElementById("e2eMs").textContent = "—";
  document.getElementById("preMs").textContent = "—";
  document.getElementById("inferMs").textContent = "—";
  document.getElementById("postMs").textContent = "—";
  document.getElementById("defectCount").textContent = "0 found";
  document.getElementById("detTable").innerHTML =
    `<tr class="empty-row"><td colspan="3" class="empty-cell">No detections yet.</td></tr>`;
}

function renderQaReport(result, filename) {
  document.getElementById("currentBoardName").textContent = filename;
  const detections = result.detections;
  qaGateBanner.className = `qa-gate-banner ${result.qa_status}`;
  qaBadge.className = `status-badge qa-gate-badge ${result.qa_status}`;
  qaBadge.textContent = result.qa_status;
  $("verdictSub").textContent = result.critical_defects.length
    ? "Critical: " + result.critical_defects.map(label).join(", ")
    : detections.length
      ? "Non-critical defects detected"
      : "No defects above the confidence threshold.";

  const preMs = result.preprocess_ms;
  const infMs = result.inference_ms;
  const postMs = result.postprocess_ms;
  const totalMs = result.total_ms;
  const pipeSum = Math.max(preMs + infMs + postMs, 0.1);
  document.getElementById("preMs").textContent = `${preMs} ms`;
  document.getElementById("inferMs").textContent = `${infMs} ms`;
  document.getElementById("postMs").textContent = `${postMs} ms`;
  document.getElementById("e2eMs").textContent = `${totalMs} ms total`;
  document.getElementById("barPre").style.width = `${Math.max(4, (preMs / pipeSum) * 100)}%`;
  document.getElementById("barInf").style.width = `${Math.max(10, (infMs / pipeSum) * 100)}%`;
  document.getElementById("barPost").style.width = `${Math.max(4, (postMs / pipeSum) * 100)}%`;

  document.getElementById("defectCount").textContent = `${detections.length} found`;
  const tbody = document.getElementById("detTable");
  if (!detections.length) {
    tbody.innerHTML = `<tr class="empty-row"><td colspan="3" class="empty-cell" style="color:var(--pass);">No defects detected.</td></tr>`;
  } else {
    tbody.innerHTML = detections
      .map((d) => {
        const color = CLASS_COLORS[d.class_name] || "#0f62fe";
        return `
        <tr class="anomaly-row" style="--row-accent:${color}">
          <td class="td-strong" data-label="Defect class"><span class="class-cell"><span class="swatch" style="background:${color}"></span><span>${label(d.class_name)}</span></span></td>
          <td class="td-nowrap" data-label="Confidence">${(d.confidence * 100).toFixed(1)}%</td>
          <td class="td-num" data-label="Box (px)">[${d.bbox.map((v) => Math.round(v)).join(",")}]</td>
        </tr>
      `;
      })
      .join("");
  }
}

async function inspectImage(img, filename, opts = { recordHistory: true, showToast: true }) {
  if (!ortSession) return null;
  if (cameraActive) stopCamera({ restoreLast: false });

  const result = await runInferenceSerialized(img);
  if (!result) return null;
  lastImage = img;
  lastFilename = filename;
  showingRaw = false;
  lastResult = result;

  drawInspectionCanvas(img, result, false);
  setOverlayToggleEnabled(true, "Toggle Annotated / Raw (A)");
  segAnnotated.setAttribute("aria-pressed", "true");
  segRaw.setAttribute("aria-pressed", "false");
  segAnnotated.classList.add("active");
  segRaw.classList.remove("active");
  renderQaReport(result, filename);

  if (opts.recordHistory !== false) {
    session.inspected += 1;
    if (result.qa_status === "PASS") session.passed += 1;
    else session.failed += 1;
    session.totalInferMs += result.inference_ms;
    session.totalDefects += result.detections.length;
    for (const d of result.detections) {
      session.defectCounts[d.class_name] = (session.defectCounts[d.class_name] || 0) + 1;
    }
    session.history.unshift({
      time: new Date().toLocaleTimeString(),
      board: filename,
      qa: result.qa_status,
      defects: result.detections.length,
      classes: [...new Set(result.detections.map((d) => d.class_name))].join("; "),
      inferMs: result.inference_ms,
      totalMs: result.total_ms,
    });
    renderSessionAnalytics();
  }
  if (
    opts.showToast !== false &&
    opts.recordHistory !== false &&
    matchMedia("(max-width: 760px)").matches
  ) {
    const cnt = result.detections.length;
    showToast(
      `${filename} · ${result.qa_status}`,
      `${cnt} defect${cnt === 1 ? "" : "s"} · ${result.total_ms} ms total`,
      result.qa_status,
    );
  }
  return result;
}

/* Live Camera & Capture Inspection */
async function openCamera(preferredFacing = facingMode) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    outputCanvas.style.display = "none";
    dropZone.style.display = "flex";
    viewportCard.classList.remove("has-board");
    placeholderMsg.className = "drop-zone-status error";
    placeholderMsg.textContent =
      "Camera unavailable: requires HTTPS (or localhost) and a supported browser.";
    return;
  }

  stopCamera({ restoreLast: false });
  facingMode = preferredFacing;

  try {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
        audio: false,
      });
    } catch (err) {
      if (err && (err.name === "OverconstrainedError" || err.name === "NotFoundError")) {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } else {
        throw err;
      }
    }

    cameraStream = stream;
    cameraActive = true;
    cameraVideo.srcObject = stream;
    await cameraVideo.play();

    outputCanvas.style.display = "none";
    dropZone.style.display = "none";
    viewportCard.classList.add("has-board");
    cameraVideo.style.display = "block";
    liveOverlayCanvas.style.display = "block";
    drawLiveOverlay(cameraVideo.videoWidth || 640, cameraVideo.videoHeight || 480, []);
    resetQaReport();
    cameraBar.classList.add("open");
    cameraPill.classList.add("visible");
    cameraPill.classList.remove("scanning");
    cameraPillText.textContent = "Camera ready";
    setOverlayToggleEnabled(false, "Capture a frame first");
    document.getElementById("currentBoardName").textContent =
      `Live camera (${facingMode === "environment" ? "rear" : "front"})`;
  } catch (err) {
    stopCamera({ restoreLast: false });
    outputCanvas.style.display = "none";
    dropZone.style.display = "flex";
    viewportCard.classList.remove("has-board");
    placeholderMsg.className = "drop-zone-status error";
    const msg =
      err && err.name === "NotAllowedError"
        ? "Camera permission denied. Allow camera access in browser settings."
        : err && err.name === "NotFoundError"
          ? "No camera detected. Connect a webcam or upload a PCB photo."
          : `Unable to open camera: ${err && err.message ? err.message : "unknown error"}`;
    placeholderMsg.textContent = msg;
  }
}

function stopLiveScan() {
  liveScanning = false;
  liveScanBtn.textContent = "Live scan";
  liveScanBtn.classList.remove("btn-active-scan");
  cameraPill.classList.remove("scanning");
  if (cameraActive) {
    cameraPillText.textContent = "Camera ready";
    const ctx = liveOverlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, liveOverlayCanvas.width, liveOverlayCanvas.height);
  }
}

function stopCamera(opts = { restoreLast: true }) {
  stopLiveScan();
  cameraActive = false;
  if (cameraStream) {
    cameraStream.getTracks().forEach((t) => t.stop());
    cameraStream = null;
  }
  cameraVideo.pause();
  cameraVideo.srcObject = null;
  cameraVideo.style.display = "none";
  liveOverlayCanvas.style.display = "none";
  cameraBar.classList.remove("open");
  cameraPill.classList.remove("visible", "scanning");

  if (opts.restoreLast) {
    if (lastImage && lastResult) {
      drawInspectionCanvas(lastImage, lastResult, showingRaw);
      renderQaReport(lastResult, lastFilename);
      setOverlayToggleEnabled(true, "Toggle Annotated / Raw (A)");
      document.getElementById("currentBoardName").textContent = lastFilename;
    } else {
      dropZone.style.display = "flex";
      viewportCard.classList.remove("has-board");
      setOverlayToggleEnabled(false, "Load a board first");
      document.getElementById("currentBoardName").textContent = "No board selected";
    }
  }
}

async function liveScanLoop() {
  while (liveScanning && cameraActive) {
    if (cameraVideo.readyState >= 2 && cameraVideo.videoWidth > 0) {
      const result = await runInferenceSerialized(cameraVideo);
      if (!liveScanning || !cameraActive) break;
      if (result) {
        drawLiveOverlay(result.width, result.height, result.detections);
        renderQaReport(result, "live_camera_feed");
        const fps = (1000 / Math.max(result.total_ms, 1)).toFixed(1);
        cameraPillText.textContent = `Live · ${fps} FPS · ${result.qa_status} (${result.detections.length})`;
      }
    }
    await new Promise((r) => setTimeout(r, 40));
  }
}

async function captureAndInspect() {
  if (!cameraActive || cameraVideo.readyState < 2 || !cameraVideo.videoWidth) return;
  stopLiveScan();
  await inFlightInference;

  const snap = document.createElement("canvas");
  snap.width = cameraVideo.videoWidth;
  snap.height = cameraVideo.videoHeight;
  snap.getContext("2d").drawImage(cameraVideo, 0, 0, snap.width, snap.height);

  const now = new Date();
  const stamp = `${String(now.getHours()).padStart(2, "0")}${String(now.getMinutes()).padStart(2, "0")}${String(now.getSeconds()).padStart(2, "0")}`;
  const fname = `camera_pcb_${stamp}.jpg`;
  setActiveSampleThumb(-1);
  await inspectImage(snap, fname, { recordHistory: true, showToast: true });
}

cameraBtn.addEventListener("click", () => {
  if (cameraActive) {
    stopCamera({ restoreLast: true });
  } else {
    openCamera(facingMode);
  }
});
captureBtn.addEventListener("click", captureAndInspect);
liveScanBtn.addEventListener("click", () => {
  if (!cameraActive) return;
  if (liveScanning) {
    stopLiveScan();
  } else {
    liveScanning = true;
    liveScanBtn.textContent = "Stop live";
    liveScanBtn.classList.add("btn-active-scan");
    cameraPill.classList.add("scanning");
    cameraPillText.textContent = "Live scanning...";
    liveScanLoop();
  }
});
flipCameraBtn.addEventListener("click", () => {
  if (!cameraActive) return;
  openCamera(facingMode === "environment" ? "user" : "environment");
});
closeCameraBtn.addEventListener("click", () => stopCamera({ restoreLast: true }));
window.addEventListener("pagehide", () => stopCamera({ restoreLast: false }));
window.addEventListener("beforeunload", () => stopCamera({ restoreLast: false }));

function loadImageFromUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}

function scheduleReinspect() {
  if (cameraActive || !lastImage || !ortSession || batchRunning) return;
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => {
    withProgress(() =>
      inspectImage(lastImage, lastFilename, { recordHistory: false, showToast: false }),
    );
  }, 160);
}

confSlider.addEventListener("input", () => {
  confVal.textContent = Number(confSlider.value).toFixed(2);
  scheduleReinspect();
});
iouSlider.addEventListener("input", () => {
  iouVal.textContent = Number(iouSlider.value).toFixed(2);
  scheduleReinspect();
});

function setOverlayMode(raw) {
  if (!lastImage || cameraActive) return;
  showingRaw = raw;
  segAnnotated.setAttribute("aria-pressed", String(!raw));
  segRaw.setAttribute("aria-pressed", String(raw));
  segAnnotated.classList.toggle("active", !raw);
  segRaw.classList.toggle("active", raw);
  drawInspectionCanvas(lastImage, lastResult, raw);
}

segAnnotated.addEventListener("click", () => setOverlayMode(false));
segRaw.addEventListener("click", () => setOverlayMode(true));

function resetSession() {
  session.inspected = 0;
  session.passed = 0;
  session.failed = 0;
  session.totalInferMs = 0;
  session.totalDefects = 0;
  session.defectCounts = {};
  session.history = [];
  clearBoard();
  renderSessionAnalytics();
}

function clearBoard() {
  clearTimeout(sliderTimer);
  if (ortSession) placeholderMsg.textContent = "";
  lastImage = null;
  lastResult = null;
  showingRaw = false;
  setActiveSampleThumb(-1);
  if (cameraActive) stopCamera({ restoreLast: false });
  outputCanvas.style.display = "none";
  dropZone.style.display = "flex";
  viewportCard.classList.remove("has-board");
  document.getElementById("currentBoardName").textContent = "No board selected";
  setOverlayToggleEnabled(false, "Load a board first");
  resetQaReport();
}
$("newBoard").onclick = () => {
  clearBoard();
  $("uploadBtn").focus();
};
$("resetStatsBtn2").onclick = () => {
  confirmReset.returnValue = "";
  confirmReset.showModal();
};
confirmReset.onclose = () => {
  if (confirmReset.returnValue === "reset") resetSession();
};

function exportCsv() {
  if (!session.history.length) return;
  const header = [
    "timestamp",
    "board",
    "qa_status",
    "defect_count",
    "classes",
    "inference_ms",
    "total_ms",
  ];
  const rows = session.history.map((h) =>
    [
      h.time,
      '"' + h.board.replaceAll('"', '""') + '"',
      h.qa,
      h.defects,
      `"${h.classes}"`,
      h.inferMs,
      h.totalMs,
    ].join(","),
  );
  const csv = [header.join(","), ...rows].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `vision_inspect_qa_report_${Date.now()}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

exportCsvBtn2.addEventListener("click", exportCsv);

async function handleUploadedFile(file) {
  if (!file || busy || batchRunning) return;
  if (!ortSession) {
    showToast(
      "Model unavailable",
      placeholderMsg.textContent || "Wait for the model to load before uploading.",
    );
    return;
  }
  if (cameraActive) stopCamera();
  switchView("inspect");
  setActiveSampleThumb(-1);
  const url = URL.createObjectURL(file);
  try {
    await withProgress(async () => inspectImage(await loadImageFromUrl(url), file.name));
  } finally {
    URL.revokeObjectURL(url);
  }
}

fileInput.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  await handleUploadedFile(file);
  e.target.value = "";
});

/* Interactive Drop Zone click & drag-and-drop */
$("uploadBtn").onclick = () => fileInput.click();

function onDragEnterOver(e) {
  e.preventDefault();
  e.stopPropagation();
  dropZone.classList.add("dragover");
  viewportFrame.classList.add("dragover");
}
function onDragLeave(e) {
  if (!viewportFrame.contains(e.relatedTarget)) {
    dropZone.classList.remove("dragover");
    viewportFrame.classList.remove("dragover");
  }
}
async function onDropFile(e) {
  e.preventDefault();
  e.stopPropagation();
  dropZone.classList.remove("dragover");
  viewportFrame.classList.remove("dragover");
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) {
    await handleUploadedFile(file);
  }
}
viewportFrame.addEventListener("dragenter", onDragEnterOver);
viewportFrame.addEventListener("dragover", onDragEnterOver);
viewportFrame.addEventListener("dragleave", onDragLeave);
viewportFrame.addEventListener("drop", onDropFile);

async function inspectSampleByIndex(idx, opts = { recordHistory: true, showToast: true }) {
  if (!ortSession) return;
  if (cameraActive) stopCamera();
  const safeIdx = ((idx % REAL_SAMPLES.length) + REAL_SAMPLES.length) % REAL_SAMPLES.length;
  const fname = REAL_SAMPLES[safeIdx];
  realIdx = (safeIdx + 1) % REAL_SAMPLES.length;

  setActiveSampleThumb(safeIdx);
  const img = await loadImageFromUrl(`/samples/${fname}`);
  await inspectImage(img, fname, opts);
  window.scrollTo(0, 0);
}

batchSimBtn.addEventListener("click", async () => {
  if (batchRunning) {
    batchAbort = true;
    batchSimBtn.textContent = "Stopping…";
    return;
  }
  if (cameraActive) stopCamera({ restoreLast: false });
  switchView("inspect");
  batchRunning = true;
  batchSimBtn.classList.add("running");
  clearTimeout(sliderTimer);
  syncControls();
  batchAbort = false;
  const origHtml = batchSimBtn.innerHTML;
  let ranCount = 0;
  let batchPassed = 0;
  try {
    for (let i = 0; i < REAL_SAMPLES.length; i++) {
      if (batchAbort) break;
      batchSimBtn.textContent = `Stop batch · ${i + 1}/${REAL_SAMPLES.length}`;
      const fname = REAL_SAMPLES[i];
      setActiveSampleThumb(i);
      const img = await loadImageFromUrl(`/samples/${fname}`);
      const res = await inspectImage(img, fname, { recordHistory: true, showToast: false });
      if (res) {
        ranCount += 1;
        if (res.qa_status === "PASS") batchPassed += 1;
      }
      // Yield between WASM runs so the next paint and stop action can complete.
      await new Promise((resolve) => setTimeout(resolve, 120));
    }
  } catch (error) {
    console.error(error);
    batchAbort = true;
    showToast("Batch interrupted", "Unable to inspect the next board.", "FAIL");
  } finally {
    batchRunning = false;
    batchSimBtn.classList.remove("running");
    syncControls();
  }
  const aborted = batchAbort;
  batchAbort = false;
  batchSimBtn.innerHTML = origHtml;
  if (ranCount > 0) {
    const yieldPct = ((batchPassed / ranCount) * 100).toFixed(1);
    showToast(
      aborted ? `Batch stopped · ${ranCount} boards` : `Batch complete · ${ranCount} boards`,
      `${yieldPct}% pass rate (${batchPassed} passed · ${ranCount - batchPassed} failed)`,
    );
  }
});

/* Global Keyboard Shortcuts (U = upload, Space = next sample, A = Annotated/Raw, Escape = close overlays) */
document.addEventListener("keydown", (e) => {
  if (thresholdSheet.open || confirmReset.open || busy || batchRunning) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const active = document.activeElement;
  const tag = active ? active.tagName : "";
  if (
    tag === "INPUT" ||
    tag === "TEXTAREA" ||
    tag === "SELECT" ||
    (active && active.isContentEditable)
  ) {
    return;
  }
  const key = e.key.toLowerCase();
  if (key === "u") {
    e.preventDefault();
    fileInput.click();
  } else if (e.code === "Space" || e.key === " ") {
    if (
      tag === "BUTTON" ||
      tag === "A" ||
      tag === "LABEL" ||
      (active && active.getAttribute("role") === "button")
    ) {
      return;
    }
    e.preventDefault();
    if (ortSession && !batchRunning) {
      switchView("inspect");
      withProgress(() => inspectSampleByIndex(realIdx));
    }
  } else if (key === "a") {
    if (lastImage && !cameraActive && viewportCard.offsetWidth) {
      e.preventDefault();
      setOverlayMode(!showingRaw);
    }
  }
});

renderSessionAnalytics();
initOnnxEngine();
