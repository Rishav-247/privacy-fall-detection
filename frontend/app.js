const canvas = document.getElementById("skeletonCanvas");
const ctx = canvas.getContext("2d");
const backendStatusEl = document.getElementById("backendStatus");
const liveStateEl = document.getElementById("liveState");
const alertsBody = document.getElementById("alertsBody");

let apiAvailable = false;
let localDemoAlerts = [];

const BONES = [
  [11, 12], [11, 23], [12, 24], [23, 24],
  [11, 13], [13, 15], [12, 14], [14, 16],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [0, 11], [0, 12]
];

function makePoseFrame(cx, hipY, torsoDx, torsoDy, legDx = 0.04, legDy = 0.28) {
  const lm = Array.from({ length: 33 }, () => [cx, hipY, 0, 1]);
  const shX = cx + torsoDx;
  const shY = hipY - torsoDy;

  lm[0] = [shX + torsoDx * 0.25, shY - torsoDy * 0.35, 0, 1];
  lm[11] = [shX - 0.04, shY, 0, 1];
  lm[12] = [shX + 0.04, shY, 0, 1];
  lm[13] = [shX - 0.07, shY + 0.1, 0, 1];
  lm[14] = [shX + 0.07, shY + 0.1, 0, 1];
  lm[15] = [shX - 0.08, shY + 0.18, 0, 1];
  lm[16] = [shX + 0.08, shY + 0.18, 0, 1];

  lm[23] = [cx - 0.03, hipY, 0, 1];
  lm[24] = [cx + 0.03, hipY, 0, 1];
  lm[25] = [cx - legDx, hipY + legDy * 0.5, 0, 1];
  lm[26] = [cx + legDx, hipY + legDy * 0.5, 0, 1];
  lm[27] = [cx - legDx * 1.1, hipY + legDy, 0, 1];
  lm[28] = [cx + legDx * 1.1, hipY + legDy, 0, 1];
  return lm;
}

function buildScenarioFrames(type) {
  const frames = [];
  for (let i = 0; i < 30; i++) {
    const t = i / 29;
    if (type === "walk") {
      const sway = Math.sin(t * Math.PI * 4) * 0.015;
      frames.push(makePoseFrame(0.35 + t * 0.3, 0.52 + sway, 0.01, 0.22));
    } else if (type === "sit") {
      const drop = Math.sin(t * Math.PI * 0.5) * 0.12;
      frames.push(makePoseFrame(0.5, 0.50 + drop, 0.03 * Math.sin(t * Math.PI), 0.20));
    } else {
      if (t < 0.45) {
        const p = t / 0.45;
        frames.push(makePoseFrame(0.45 + p * 0.08, 0.48 + p * 0.28, p * 0.20, 0.22 * (1 - p * 0.85), 0.06, 0.26 * (1 - p * 0.7)));
      } else {
        frames.push(makePoseFrame(0.53, 0.76, 0.22, 0.03, 0.12, 0.05));
      }
    }
  }
  return frames;
}

function drawSkeleton(frame, isAlert) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.strokeStyle = "#172338";
  ctx.lineWidth = 1;
  for (let y = 40; y < canvas.height; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(canvas.width, y);
    ctx.stroke();
  }

  const color = isAlert ? "#ef4444" : "#38bdf8";
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 3;

  for (const [a, b] of BONES) {
    const pa = frame[a];
    const pb = frame[b];
    ctx.beginPath();
    ctx.moveTo(pa[0] * canvas.width, pa[1] * canvas.height);
    ctx.lineTo(pb[0] * canvas.width, pb[1] * canvas.height);
    ctx.stroke();
  }

  for (const idx of [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
    const p = frame[idx];
    ctx.beginPath();
    ctx.arc(p[0] * canvas.width, p[1] * canvas.height, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function clientFallbackAnalyze(frames) {
  const last = frames[frames.length - 1];
  const shMidY = (last[11][1] + last[12][1]) / 2;
  const shMidX = (last[11][0] + last[12][0]) / 2;
  const hipMidY = (last[23][1] + last[24][1]) / 2;
  const hipMidX = (last[23][0] + last[24][0]) / 2;
  const angle = Math.atan2(Math.abs(shMidX - hipMidX), Math.max(hipMidY - shMidY, 1e-4)) * (180 / Math.PI);
  const fall = angle >= 55;
  return {
    fall_detected: fall,
    confidence: fall ? 0.92 : 0.12,
    features: {
      max_torso_angle_deg: angle,
      min_aspect_ratio: fall ? 0.48 : 1.95,
      post_event_motion: fall ? 0.002 : 0.018
    }
  };
}

function updateMetrics(res) {
  document.getElementById("metricAngle").textContent = `${res.features.max_torso_angle_deg.toFixed(1)}°`;
  document.getElementById("metricRatio").textContent = res.features.min_aspect_ratio.toFixed(2);
  document.getElementById("metricConfidence").textContent = `${(res.confidence * 100).toFixed(1)}%`;
  document.getElementById("metricMotion").textContent = res.features.post_event_motion.toFixed(4);

  liveStateEl.textContent = res.fall_detected ? "FALL ALERT" : "NORMAL";
  liveStateEl.className = `pill ${res.fall_detected ? "danger" : "safe"}`;
}

function renderAlerts(alerts) {
  if (!alerts.length) {
    alertsBody.innerHTML = `<tr><td colspan="5" class="empty">No alerts recorded yet.</td></tr>`;
    return;
  }
  alertsBody.innerHTML = alerts
    .map(
      (a) => `
      <tr>
        <td>${new Date(a.created_at).toLocaleTimeString()}</td>
        <td>${(a.confidence * 100).toFixed(1)}%</td>
        <td>${Number(a.max_torso_angle_deg).toFixed(1)}°</td>
        <td>${a.status}</td>
        <td>
          ${a.status === "OPEN" ? `<button class="btn btn-small" onclick="ackAlert(${a.id})">Acknowledge</button>` : "Done"}
        </td>
      </tr>`
    )
    .join("");
}

window.ackAlert = async (id) => {
  if (apiAvailable) {
    await fetch(`/api/alerts/${id}/acknowledge`, { method: "POST" });
    await loadAlerts();
  } else {
    localDemoAlerts = localDemoAlerts.map((a) => (a.id === id ? { ...a, status: "ACKNOWLEDGED" } : a));
    renderAlerts(localDemoAlerts);
  }
};

async function loadAlerts() {
  if (!apiAvailable) {
    renderAlerts(localDemoAlerts);
    return;
  }
  const resp = await fetch("/api/alerts");
  const data = await resp.json();
  renderAlerts(data.alerts || []);
}

async function runScenario(type) {
  const frames = buildScenarioFrames(type);
  let idx = 0;
  const timer = setInterval(() => {
    drawSkeleton(frames[idx], type === "fall" && idx > 14);
    idx++;
    if (idx >= frames.length) {
      clearInterval(timer);
    }
  }, 35);

  let result;
  if (apiAvailable) {
    const resp = await fetch("/api/analyze-window", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frames, fps: 30 })
    });
    result = await resp.json();
    await loadAlerts();
  } else {
    result = clientFallbackAnalyze(frames);
    if (result.fall_detected) {
      localDemoAlerts.unshift({
        id: Date.now(),
        created_at: new Date().toISOString(),
        confidence: result.confidence,
        max_torso_angle_deg: result.features.max_torso_angle_deg,
        status: "OPEN"
      });
      renderAlerts(localDemoAlerts);
    }
  }
  updateMetrics(result);
}

async function init() {
  try {
    const resp = await fetch("/api/health");
    if (resp.ok) {
      const data = await resp.json();
      apiAvailable = true;
      backendStatusEl.textContent = `API Online (${data.model_name})`;
      await loadAlerts();
    } else {
      throw new Error("API unavailable");
    }
  } catch {
    apiAvailable = false;
    backendStatusEl.textContent = "Static Demo Mode (No Backend)";
  }
  drawSkeleton(makePoseFrame(0.5, 0.52, 0.01, 0.22), false);
}

document.querySelectorAll("[data-scenario]").forEach((btn) => {
  btn.addEventListener("click", () => runScenario(btn.dataset.scenario));
});
document.getElementById("refreshBtn").addEventListener("click", loadAlerts);

init();
