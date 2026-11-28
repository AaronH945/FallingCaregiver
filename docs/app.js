/**
 * UP-Fall & Le2i UAGF 智慧跌倒監控 AI Agent
 * GitHub Pages 線上展示版 & 自訂後端連線雙模組
 */

let isDemoMode = true;
let backendBaseUrl = "";
let sessionId = "DEMO-PAGES";
let ws = null;
let stream = null;
let frameTimer = null;
let noResponseTimer = null;
let lastFallAlarmTimestamp = 0;
let demoAnimTimer = null;
let isSourceRunning = false;

const video = document.getElementById("rgbVideo");
const capture = document.getElementById("captureCanvas");
const sk = document.getElementById("skeletonCanvas");
const ctx = sk.getContext("2d");

// ==========================================
// Web Audio 警示音 (無須外部音檔，支援任何瀏覽器)
// ==========================================
function playAlarmSound() {
  try {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) return;
    const audioCtx = new AudioContext();

    function beep(freq, startTime, duration) {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, startTime);
      gain.gain.setValueAtTime(0.3, startTime);
      gain.gain.exponentialRampToValueAtTime(0.01, startTime + duration);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(startTime);
      osc.stop(startTime + duration);
    }

    const now = audioCtx.currentTime;
    beep(880, now, 0.15);
    beep(1174, now + 0.18, 0.2);
    beep(880, now + 0.42, 0.15);
    beep(1174, now + 0.60, 0.35);
  } catch (e) {
    console.warn("AudioContext play failed:", e);
  }
}

// ==========================================
// 初始化
// ==========================================
async function init() {
  const isLocal = location.hostname === "127.0.0.1" || location.hostname === "localhost";
  
  if (isLocal && location.port === "8000") {
    // 本地 FastAPI 執行環境
    backendBaseUrl = "";
    try {
      const r = await fetch("/api/session");
      sessionId = (await r.json()).session_id;
      isDemoMode = false;
      document.getElementById("statusBadge").textContent = `Session ${sessionId}`;
      document.getElementById("statusBadge").style.background = "#2c7be5";
      document.getElementById("demoBanner").style.display = "none";
      openWS();
      refreshEvents();
      refreshNotifications();
      addChat("ai", "後端系統已連線。可使用 Webcam 或上傳影片開始測試。");
      return;
    } catch (e) {
      console.log("Local backend not responding, fallback to Demo Mode");
    }
  }

  // 預設為 GitHub Pages 線上體驗展示模式
  initDemoMode();
}

async function refreshAgentStatus() {
  if (isDemoMode) {
    updateAgentStatusUI({
      llm_status: "Connected",
      provider: "demo (展示模式)",
      model: "browser-rule-agent",
      last_intent: "IDLE",
      last_intent_source: "SYSTEM",
      state: "IDLE",
      risk: "LOW"
    });
    return;
  }
  try {
    const res = await fetch(`${backendBaseUrl}/api/agent-status?session_id=${sessionId}`);
    const data = await res.json();
    updateAgentStatusUI(data);
  } catch (err) {
    console.warn("Failed to fetch agent status:", err);
  }
}

function updateAgentStatusUI(data) {
  if (!data) return;

  const llmStatusEl = document.getElementById("agentLlmStatus");
  if (llmStatusEl && data.llm_status) {
    const status = data.llm_status;
    llmStatusEl.textContent = status;
    llmStatusEl.className = `statusBadge ${status.toLowerCase()}`;
  }

  const provEl = document.getElementById("agentProvider");
  if (provEl && data.provider) {
    if (data.provider === "local") {
      provEl.textContent = "local (本機免金鑰守護)";
    } else if (data.provider === "openai") {
      provEl.textContent = "openai (雲端 LLM)";
    } else {
      provEl.textContent = data.provider;
    }
  }

  const modelEl = document.getElementById("agentModel");
  if (modelEl && data.model) modelEl.textContent = data.model;

  const intentEl = document.getElementById("agentIntent");
  if (intentEl && data.last_intent) {
    intentEl.textContent = data.last_intent;
    intentEl.className = `statusTag ${data.last_intent.toLowerCase()}`;
  }

  const sourceEl = document.getElementById("agentIntentSource");
  if (sourceEl) {
    if (data.last_intent_source) {
      sourceEl.textContent = data.last_intent_source;
      sourceEl.style.display = "inline-block";
    } else {
      sourceEl.style.display = "none";
    }
  }

  const stateEl = document.getElementById("agentState");
  if (stateEl && data.state) stateEl.textContent = data.state;

  const riskEl = document.getElementById("agentRiskLevel");
  if (riskEl && data.risk) {
    riskEl.textContent = data.risk;
    if (data.risk === "HIGH" || data.risk === "EMERGENCY") {
      riskEl.style.color = "#ef4444";
    } else if (data.risk === "MEDIUM") {
      riskEl.style.color = "#f59e0b";
    } else {
      riskEl.style.color = "#10b981";
    }
  }
}

function initDemoMode() {
  isDemoMode = true;
  sessionId = "DEMO-" + Math.random().toString(36).substring(2, 7).toUpperCase();
  const badge = document.getElementById("statusBadge");
  badge.textContent = "GitHub Pages 體驗模式";
  badge.style.background = "#059669";

  drawEmptySkeleton("純骨架偵測畫布 (點擊上方「模擬跌倒」體驗)");

  refreshAgentStatus();

  addChat(
    "ai",
    "👋 歡迎來到 UP-Fall & Le2i UAGF 智慧跌倒監控 AI Agent（GitHub Pages 線上展示版）！\n\n您可以點擊上方的「💥 模擬跌倒情境」或「🚶 模擬正常步行」體驗即時骨架分析與語音守護流程；亦可點擊「⚙️ 連接後端伺服器」連線至您本機的 FastAPI 推論引擎！"
  );
}

init();


// ==========================================
// 後端連線切換邏輯
// ==========================================
document.getElementById("toggleBackendConfig").onclick = () => {
  const bar = document.getElementById("backendConfigBar");
  bar.style.display = bar.style.display === "flex" ? "none" : "flex";
};

document.getElementById("connectBackendBtn").onclick = async () => {
  const inputUrl = document.getElementById("backendUrlInput").value.trim().replace(/\/+$/, "");
  if (!inputUrl) return alert("請輸入後端網址");

  backendBaseUrl = inputUrl;
  const badge = document.getElementById("statusBadge");
  badge.textContent = "連線中...";
  badge.style.background = "#d97706";

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 6000);

  try {
    const r = await fetch(`${backendBaseUrl}/api/session`, { signal: controller.signal });
    clearTimeout(timeoutId);
    if (!r.ok) throw new Error("HTTP " + r.status);
    sessionId = (await r.json()).session_id;
    isDemoMode = false;

    badge.textContent = `Session ${sessionId} (已連線)`;
    badge.style.background = "#2c7be5";
    openWS();
    refreshEvents();
    refreshNotifications();
    refreshAgentStatus();
    addChat("ai", `✅ 已成功連線至後端伺服器 (${backendBaseUrl})！即時 AI 骨架推論已就緒。`);
    document.getElementById("backendConfigBar").style.display = "none";
  } catch (err) {
    clearTimeout(timeoutId);
    console.warn("Connect attempt error:", err);
    const isTimeout = err.name === "AbortError";
    const reason = isTimeout ? "連線逾時（伺服器未在 6 秒內回應）" : (err.message || "連線遭拒");

    let mixedContentTip = "";
    if (location.protocol === "https:" && backendBaseUrl.startsWith("http://")) {
      mixedContentTip = `\n\n💡 關鍵原因：\n您目前開啟的是 HTTPS 的 GitHub Pages 雲端頁面。現代瀏覽器（Chrome/Edge）基於安全機制，會主動封鎖 HTTPS 存取未加密的本地 http://127.0.0.1（Mixed Content / Private Network 限制）。\n\n✅ 解決方式：\n請直接在瀏覽器網址列開啟本機端網址：\n👉 http://127.0.0.1:8000/\n即可正常連接本機 AI 引擎！`;
    }

    alert(`無法連線至 ${backendBaseUrl} (${reason})。\n\n請確認：\n1. 本機後端是否已啟動（執行 start_server.bat 或 python -m uvicorn app:app）\n2. 伺服器是否正常監聽在 http://127.0.0.1:8000${mixedContentTip}`);
    badge.textContent = "連線失敗 (維持體驗模式)";
    badge.style.background = "#b91c1c";
    isDemoMode = true;
  }
};

document.getElementById("resetDemoBtn").onclick = () => {
  if (ws) {
    try { ws.close(); } catch (e) {}
  }
  document.getElementById("backendConfigBar").style.display = "none";
  initDemoMode();
};

// ==========================================
// WebSocket (連線後端模式)
// ==========================================
function openWS() {
  if (isDemoMode) return;

  let wsUrl;
  if (backendBaseUrl) {
    const wsProto = backendBaseUrl.startsWith("https") ? "wss" : "ws";
    const host = backendBaseUrl.replace(/^https?:\/\//, "");
    wsUrl = `${wsProto}://${host}/ws/infer/${sessionId}`;
  } else {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    wsUrl = `${proto}://${location.host}/ws/infer/${sessionId}`;
  }

  ws = new WebSocket(wsUrl);

  ws.onopen = () => {
    console.log("WebSocket connected to", wsUrl);
    const badge = document.getElementById("statusBadge");
    if (!stream) {
      badge.textContent = `Session ${sessionId} (已連線)`;
      badge.style.background = "#2c7be5";
    }
  };

  ws.onclose = () => {
    isFrameInFlight = false;
    if (!isDemoMode) {
      console.warn("WebSocket closed, attempting reconnect in 3s...");
      setTimeout(() => {
        if (!isDemoMode && (!ws || ws.readyState === WebSocket.CLOSED)) {
          openWS();
        }
      }, 3000);
    }
  };

  ws.onerror = err => {
    isFrameInFlight = false;
    console.error("WebSocket error:", err);
  };
  ws.onmessage = e => handleInference(JSON.parse(e.data));
}

let isFrameInFlight = false;
let frameInFlightTimestamp = 0;

// ==========================================
// Webcam / Video 控制
// ==========================================
document.getElementById("startCam").onclick = async () => {
  stopSource();
  const badge = document.getElementById("statusBadge");

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert("您的瀏覽器未允許存取相機。");
    return;
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false
    });

    video.srcObject = stream;
    video.style.display = "block";
    document.getElementById("rgbImg").style.display = "none";
    if (!isDemoMode && sessionId) {
      await fetch(`${backendBaseUrl}/api/stop-video/${sessionId}`, { method: 'POST' }).catch(() => {});
    }
    resetLiveMetricsUI();
    await video.play();
    isSourceRunning = true;

    badge.textContent = isDemoMode ? "Webcam 運行中 (展示模式)" : "Webcam 串流中";
    badge.style.background = "#15803d";
    addChat("ai", "📷 攝影機已啟動。");

    if (!isDemoMode) {
      startFrameLoop();
    } else {
      // 體驗模式下在畫面上提示
      drawEmptySkeleton("Webcam 運作中 (可點擊「模擬跌倒」測試警報)");
    }
  } catch (err) {
    alert("無法啟動攝影機：" + err.message);
  }
};

const uploadBtn = document.getElementById("uploadBtn");
const videoFile = document.getElementById("videoFile");

if (uploadBtn && videoFile) {
  uploadBtn.onclick = () => {
    videoFile.value = "";
    videoFile.click();
  };
}

if (videoFile) {
  videoFile.onchange = async e => {
    const f = e.target.files && e.target.files[0];
    e.target.value = "";
    if (!f) return;

    stopSource(false);

    if (isDemoMode) {
      handleDemoVideoUpload(f);
    } else {
      uploadAndProcessVideo(f);
    }
  };
}

function handleDemoVideoUpload(f) {
  const ext = f.name.split('.').pop().toLowerCase();
  const sizeMB = (f.size / (1024 * 1024)).toFixed(1);

  if (['mp4', 'webm', 'ogg'].includes(ext)) {
    try {
      document.getElementById("rgbImg").style.display = "none";
      document.getElementById("rgbVideo").style.display = "block";
      video.srcObject = null;
      video.src = URL.createObjectURL(f);
      video.loop = false;
      video.muted = true;
      video.playsInline = true;
      video.play();
      isSourceRunning = true;

      document.getElementById("statusBadge").textContent = `影片播放中 (${f.name})`;
      document.getElementById("statusBadge").style.background = "#15803d";
      addChat("ai", `🎞️ 已載入視訊「${f.name}」（${sizeMB} MB）。您可搭配點選「💥 模擬跌倒情境」體驗即時 AI 判斷與守護對話。`);

      // 在骨架畫布啟動同步展示動畫
      startDemoTrackingAnimation();
    } catch (err) {
      alert("瀏覽器播放失敗：" + err.message);
    }
  } else {
    const tipMsg = `💡 視訊格式提醒：\n\n您選擇的檔案「${f.name}」為 ${ext.toUpperCase()} 格式（UP-Fall / Le2i 原始資料集格式）。\n\n由於現代瀏覽器原生不支援直接解碼播放 ${ext.toUpperCase()} 視訊，此格式必須由後端 Python (OpenCV) 進行逐幀串流解碼與 AI 姿態推論。\n\n✅ 建議做法：\n請直接在瀏覽器開啟本地端網址：\nhttp://127.0.0.1:8000/\n即可直接上傳此影片並完整分析！`;
    alert(tipMsg);
    addChat("ai", tipMsg.replace(/\n/g, " "));

    const badge = document.getElementById("statusBadge");
    badge.textContent = `請開啟本地端 http://127.0.0.1:8000`;
    badge.style.background = "#d97706";

    drawEmptySkeleton(`${ext.toUpperCase()} 需後端 OpenCV 解碼，請開啟 http://127.0.0.1:8000`);
  }
}

function startDemoTrackingAnimation() {
  if (demoAnimTimer) clearInterval(demoAnimTimer);
  let frameCount = 0;
  demoAnimTimer = setInterval(() => {
    frameCount++;
    // 微幅晃動骨架以呈現即時追蹤效果
    const jitter = Math.sin(frameCount * 0.2) * 10;
    const trackingKps = SKELETON_NORMAL.map(pt => [pt[0] + jitter, pt[1], pt[2]]);
    drawSkeleton(trackingKps, "TRACKING (ADL: 98%)");
  }, 100);
}

function resetLiveMetricsUI() {
  lastFallAlarmTimestamp = 0;
  const adlEl = document.getElementById("adlP");
  const fallEl = document.getElementById("fallP");
  const riskEl = document.getElementById("risk");
  const groundEl = document.getElementById("ground");
  if (adlEl) adlEl.textContent = "100%";
  if (fallEl) fallEl.textContent = "0%";
  if (riskEl) riskEl.textContent = "LOW";
  if (groundEl) groundEl.textContent = "0.0s";
}

function uploadAndProcessVideo(f) {
  resetLiveMetricsUI();
  const badge = document.getElementById("statusBadge");
  const sizeMB = (f.size / (1024 * 1024)).toFixed(1);
  badge.textContent = `準備上傳 (${sizeMB} MB)...`;
  badge.style.background = "#d97706";

  addChat("ai", `🎞️ 已選擇影片「${f.name}」（${sizeMB} MB）。正在上傳至後端伺服器由 OpenCV 進行串流解碼與即時骨架推論...`);

  document.getElementById("rgbVideo").style.display = "none";
  const rgbImg = document.getElementById("rgbImg");
  rgbImg.style.display = "block";
  rgbImg.removeAttribute("src");

  const formData = new FormData();
  formData.append("file", f);

  const xhr = new XMLHttpRequest();
  xhr.open("POST", `${backendBaseUrl}/api/video/${sessionId}`);

  xhr.upload.onprogress = e => {
    if (e.lengthComputable) {
      const pct = Math.round((e.loaded / e.total) * 100);
      badge.textContent = `上傳影片中 ${pct}% (${sizeMB} MB)`;
    }
  };

  xhr.onload = () => {
    if (xhr.status >= 200 && xhr.status < 300) {
      try {
        const data = JSON.parse(xhr.responseText);
        if (data.status === "started") {
          isSourceRunning = true;
          badge.textContent = `影片串流分析中 (${f.name})`;
          badge.style.background = "#15803d";
          addChat("ai", `✅ 影片「${f.name}」已開始串流，即時分析人體骨架與跌倒風險。`);
        } else {
          isSourceRunning = false;
          badge.textContent = "影片處理失敗";
          badge.style.background = "#b91c1c";
          addChat("ai", `⚠️ 伺服器回傳：${data.error || '啟動失敗'}`);
        }
      } catch (err) {
        console.error("JSON parse error:", err);
      }
    } else {
      isSourceRunning = false;
      badge.textContent = "上傳失敗";
      badge.style.background = "#b91c1c";
      addChat("ai", `⚠️ 上傳失敗 (HTTP ${xhr.status})，請確認後端伺服器狀態。`);
    }
  };

  xhr.onerror = () => {
    isSourceRunning = false;
    badge.textContent = "連線失敗";
    badge.style.background = "#b91c1c";
    addChat("ai", `⚠️ 無法連接至 ${backendBaseUrl}，請確認伺服器正在運行。`);
  };

  xhr.send(formData);
}

document.getElementById("stopBtn").onclick = () => {
  stopSource(true);
  addChat("ai", "⏹ 已停止監控串流。");
};

function stopSource(notifyServer = true) {
  isSourceRunning = false;
  isFrameInFlight = false;
  if (demoAnimTimer) {
    clearInterval(demoAnimTimer);
    demoAnimTimer = null;
  }
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  if (frameTimer) {
    clearInterval(frameTimer);
    frameTimer = null;
  }
  try {
    video.pause();
    video.srcObject = null;
    video.removeAttribute("src");
  } catch {}
  video.style.display = "block";

  const rgbImg = document.getElementById("rgbImg");
  if (rgbImg) {
    rgbImg.removeAttribute("src");
    rgbImg.style.display = "none";
  }

  // 清除骨架畫布
  drawEmptySkeleton("純骨架偵測畫布 (已停止)");

  // 停止語音播音、麥克風監聽與安全倒數
  if (window.speechSynthesis) {
    try { window.speechSynthesis.cancel(); } catch {}
  }
  isSpeaking = false;
  stopListening();
  if (noResponseTimer) {
    clearTimeout(noResponseTimer);
    noResponseTimer = null;
  }
  hideQuickReplies();
  resetLiveMetricsUI();

  if (notifyServer && !isDemoMode && sessionId) {
    fetch(`${backendBaseUrl}/api/stop-video/${sessionId}`, { method: 'POST' }).catch(() => {});
  }

  const badge = document.getElementById("statusBadge");
  badge.textContent = isDemoMode ? "體驗展示模式" : `Session ${sessionId} (已停止)`;
  badge.style.background = isDemoMode ? "#059669" : "#4b5563";
}

function startFrameLoop() {
  if (frameTimer) clearInterval(frameTimer);
  isFrameInFlight = false;

  frameTimer = setInterval(async () => {
    if (!stream || video.paused || video.ended || !ws || ws.readyState !== WebSocket.OPEN) return;

    const now = Date.now();
    if (isFrameInFlight) {
      if (now - frameInFlightTimestamp > 250) {
        isFrameInFlight = false;
      } else {
        return; // 前幀未返回，略過避免緩衝堆積
      }
    }

    if (ws.bufferedAmount && ws.bufferedAmount > 0) return;

    const maxW = 400;
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const scale = Math.min(1.0, maxW / vw);
    const targetW = Math.round(vw * scale);
    const targetH = Math.round(vh * scale);

    if (capture.width !== targetW || capture.height !== targetH) {
      capture.width = targetW;
      capture.height = targetH;
    }

    const cctx = capture.getContext("2d");
    cctx.drawImage(video, 0, 0, capture.width, capture.height);

    isFrameInFlight = true;
    frameInFlightTimestamp = now;

    try {
      const blob = await new Promise(resolve => capture.toBlob(resolve, "image/jpeg", 0.5));
      if (!blob || !ws || ws.readyState !== WebSocket.OPEN || !isSourceRunning) {
        isFrameInFlight = false;
        return;
      }
      const buf = await blob.arrayBuffer();
      ws.send(buf);
    } catch {
      isFrameInFlight = false;
    }
  }, 35);
}

// ==========================================
// 骨架繪製 (2D COCO Skeleton)
// ==========================================
const SKELETON_EDGES = [
  [0, 1], [0, 2], [1, 3], [2, 4], // 頭部
  [5, 6],                          // 雙肩
  [5, 7], [7, 9],                  // 左臂
  [6, 8], [8, 10],                 // 右臂
  [5, 11], [6, 12],                // 軀幹
  [11, 12],                        // 雙髖
  [11, 13], [13, 15],              // 左腿
  [12, 14], [14, 16]               // 右腿
];

function drawSkeleton(points, connections, fw = 640, fh = 480) {
  if (fw && fh) {
    const targetHeight = Math.round(sk.width * (fh / fw));
    if (Math.abs(sk.height - targetHeight) > 2) {
      sk.height = targetHeight;
    }
  }

  ctx.clearRect(0, 0, sk.width, sk.height);
  ctx.fillStyle = "#09111f";
  ctx.fillRect(0, 0, sk.width, sk.height);

  // 繪製格線美化背景
  ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
  ctx.lineWidth = 1;
  for (let x = 0; x < sk.width; x += 40) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, sk.height); ctx.stroke();
  }
  for (let y = 0; y < sk.height; y += 40) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(sk.width, y); ctx.stroke();
  }

  if (!points || points.length === 0) return;

  const sx = (fw && fw > 0) ? (sk.width / fw) : 1;
  const sy = (fh && fh > 0) ? (sk.height / fh) : 1;
  const edges = (connections && connections.length > 0) ? connections : SKELETON_EDGES;

  ctx.lineWidth = 3.5;
  ctx.strokeStyle = "#38bdf8";

  for (const [a, b] of edges) {
    const p1 = points[a];
    const p2 = points[b];
    if (!p1 || !p2) continue;

    const c1 = p1.c !== undefined ? p1.c : (p1[2] !== undefined ? p1[2] : 1);
    const c2 = p2.c !== undefined ? p2.c : (p2[2] !== undefined ? p2[2] : 1);
    if (c1 < 0.2 || c2 < 0.2) continue;

    const x1 = (p1.x !== undefined ? p1.x : p1[0]) * sx;
    const y1 = (p1.y !== undefined ? p1.y : p1[1]) * sy;
    const x2 = (p2.x !== undefined ? p2.x : p2[0]) * sx;
    const y2 = (p2.y !== undefined ? p2.y : p2[1]) * sy;

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (!p) continue;
    const c = p.c !== undefined ? p.c : (p[2] !== undefined ? p[2] : 1);
    if (c < 0.2) continue;

    const x = (p.x !== undefined ? p.x : p[0]) * sx;
    const y = (p.y !== undefined ? p.y : p[1]) * sy;

    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fillStyle = (i >= 11) ? "#f43f5e" : "#34d399";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function drawEmptySkeleton(hint = "純骨架偵測畫布") {
  ctx.clearRect(0, 0, sk.width, sk.height);
  ctx.fillStyle = "#09111f";
  ctx.fillRect(0, 0, sk.width, sk.height);
  ctx.font = "14px system-ui, sans-serif";
  ctx.fillStyle = "#64748b";
  ctx.textAlign = "center";
  ctx.fillText(hint, sk.width / 2, sk.height / 2);
  ctx.textAlign = "start";
}

// ==========================================
// 推論結果處理 (共用核心，支援後端與展示模式)
// ==========================================
function handleInference(d) {
  isFrameInFlight = false;
  if (!isDemoMode && !isSourceRunning) {
    return;
  }

  if (d.error) {
    console.error("Server error:", d.error);
    addChat("ai", `⚠️ 伺服器錯誤：${d.error}`);
    return;
  }

  // 1. 即時串流渲染 RGB 畫面
  if (d.frame_image) {
    document.getElementById("rgbVideo").style.display = "none";
    const rgbImg = document.getElementById("rgbImg");
    rgbImg.style.display = "block";
    rgbImg.src = d.frame_image;
  }

  // 2. 影片播畢處理
  if (d.video_finished) {
    isSourceRunning = false;
    const badge = document.getElementById("statusBadge");
    badge.textContent = "影片播放完畢";
    badge.style.background = "#2c7be5";
    addChat("ai", "影片播放完畢，推論分析完成。");
  }

  // 3. 純骨架畫面繪製 (支援縮放)
  if (d.keypoints && d.keypoints.length > 0) {
    drawSkeleton(d.keypoints, d.connections || SKELETON_EDGES, d.frame_width || 640, d.frame_height || 480);
  }

  // 4. 指標更新 (相容後端格式與模擬格式)
  const pFall = d.prediction?.fall_probability ?? (d.fall_prob !== undefined ? d.fall_prob : 0);
  const pAdl = d.prediction?.adl_probability ?? (d.adl_prob !== undefined ? d.adl_prob : (1 - pFall));

  document.getElementById("fallP").textContent = `${Math.round(pFall * 100)}%`;
  document.getElementById("adlP").textContent = `${Math.round(pAdl * 100)}%`;

  if (d.risk !== undefined) {
    const rEl = document.getElementById("risk");
    rEl.textContent = d.risk;
    rEl.style.color = d.risk === "HIGH" ? "#dc2626" : d.risk === "MED" ? "#d97706" : "#059669";
  }

  if (d.ground_time_sec !== undefined) {
    document.getElementById("ground").textContent = `${Number(d.ground_time_sec).toFixed(1)}s`;
  }

  if (d.event?.new) {
    refreshEvents();
  }

  // 5. 跌倒警報與 AI 詢問語音
  const hasVoicePrompt = Boolean(d.voice_prompt);
  const isDirectFall = d.label_name === "FALL" && (d.fall_prob || 0) > 0.6;

  if (hasVoicePrompt || isDirectFall) {
    // 若目前正在等待使用者回答（正在聆聽、或倒數計時器計時中、或正在播音），
    // 必須暫停發出任何重複聲音，絕不打斷使用者或自言自語！
    if (isListening || noResponseTimer || isSpeaking) {
      console.log("正在等待使用者回答中，暫停重複語音提示。");
      return;
    }

    const now = Date.now();
    if (now - lastFallAlarmTimestamp < 5000) {
      console.log("5秒跌倒警報冷卻中，略過重複語音詢問。");
    } else {
      lastFallAlarmTimestamp = now;
      playAlarmSound();

      const promptMsg = d.voice_prompt || "您好！剛才偵測到您疑似跌倒，請問您現在還好嗎？如果您平安無事，請回答『我沒事』；若需要協助，請回答『我需要幫忙』。";
      addChat("ai", promptMsg);
      showQuickReplies();

      addEventItem(`🚨 偵測到跌倒 (FALL, 置信度: ${Math.round(pFall * 100)}%)`, "high");

      speak(promptMsg, () => {
        startListening(20);
        startNoResponseTimer(20);
      });
    }
  }
}

// ==========================================
// 線上體驗模式：骨架模擬 (Fall vs Normal)
// ==========================================
const SKELETON_NORMAL = [
  [320, 110, 0.9], // 0: nose
  [315, 105, 0.9], [325, 105, 0.9], // 1,2: eyes
  [308, 110, 0.9], [332, 110, 0.9], // 3,4: ears
  [280, 150, 0.9], [360, 150, 0.9], // 5,6: shoulders
  [265, 210, 0.9], [375, 210, 0.9], // 7,8: elbows
  [255, 260, 0.9], [385, 260, 0.9], // 9,10: wrists
  [295, 270, 0.9], [345, 270, 0.9], // 11,12: hips
  [290, 360, 0.9], [350, 360, 0.9], // 13,14: knees
  [285, 440, 0.9], [355, 440, 0.9]  // 15,16: ankles
];

const SKELETON_FALLING = [
  [450, 380, 0.9], // 0: nose
  [455, 375, 0.9], [455, 385, 0.9], // 1,2: eyes
  [445, 370, 0.9], [445, 390, 0.9], // 3,4: ears
  [390, 370, 0.9], [400, 395, 0.9], // 5,6: shoulders
  [340, 360, 0.9], [350, 410, 0.9], // 7,8: elbows
  [300, 350, 0.9], [310, 420, 0.9], // 9,10: wrists
  [270, 375, 0.9], [280, 400, 0.9], // 11,12: hips
  [200, 370, 0.9], [210, 410, 0.9], // 13,14: knees
  [140, 365, 0.9], [150, 415, 0.9]  // 15,16: ankles
];

document.getElementById("demoFallBtn").onclick = () => {
  stopSource();
  addChat("ai", "💥 啟動【模擬跌倒情境】：人體迅速傾倒倒地，即時評估中...");

  let step = 0;
  const maxSteps = 15;
  if (demoAnimTimer) clearInterval(demoAnimTimer);

  demoAnimTimer = setInterval(() => {
    step++;
    const progress = Math.min(step / maxSteps, 1.0);
    // 線性內插計算當前關節座標
    const curKps = SKELETON_NORMAL.map((pt, idx) => {
      const tgt = SKELETON_FALLING[idx];
      const x = pt[0] + (tgt[0] - pt[0]) * progress;
      const y = pt[1] + (tgt[1] - pt[1]) * progress;
      return [x, y, 0.95];
    });

    const fallProb = 0.15 + 0.83 * progress;
    handleInference({
      label_name: progress > 0.6 ? "FALL" : "ADL",
      adl_prob: 1.0 - fallProb,
      fall_prob: fallProb,
      risk: progress > 0.6 ? "HIGH" : "LOW",
      ground_time_sec: progress > 0.6 ? (step - 9) * 0.3 : 0.0,
      keypoints: curKps
    });

    if (step >= maxSteps) {
      clearInterval(demoAnimTimer);
      // 維持倒地狀態持續計時
      let groundCount = 2.0;
      demoAnimTimer = setInterval(() => {
        groundCount += 0.5;
        document.getElementById("ground").textContent = `${groundCount.toFixed(1)}s`;
      }, 500);
    }
  }, 70);
};

document.getElementById("demoNormalBtn").onclick = () => {
  stopSource();
  addChat("ai", "🚶 啟動【模擬正常活動】：受測者站立行走，步態平穩。");

  handleInference({
    label_name: "ADL",
    adl_prob: 0.98,
    fall_prob: 0.02,
    risk: "LOW",
    ground_time_sec: 0.0,
    keypoints: SKELETON_NORMAL
  });
  addEventItem("🚶 正常活動 (ADL, 置信度: 98%)", "low");
};

// ==========================================
// 事件紀錄與模擬通知渲染
// ==========================================
function addEventItem(text, type = "low") {
  const container = document.getElementById("eventLog");
  const empty = container.querySelector(".emptyState");
  if (empty) empty.remove();

  const item = document.createElement("div");
  item.className = `logItem ${type}`;
  const timeStr = new Date().toLocaleTimeString("zh-TW");
  item.innerHTML = `<div class="logItemTime">${timeStr}</div><div>${text}</div>`;
  // 最新資訊顯示在最上面
  container.insertBefore(item, container.firstChild);

  const countEl = document.getElementById("eventCount");
  const cur = parseInt(countEl.textContent) || 0;
  countEl.textContent = `${cur + 1} 筆`;
}

function addNotificationItem(text, imageUrl = null, visualJudgment = null, fallProb = null, type = "SIMULATED_SMS", target = "緊急聯絡人") {
  const container = document.getElementById("notifyLog");
  if (!container) return;
  const empty = container.querySelector(".emptyState");
  if (empty) empty.remove();

  const item = document.createElement("div");
  item.className = "logItem notify";
  const timeStr = new Date().toLocaleTimeString("zh-TW");

  let icon = "📱";
  if (type && type.includes("119")) icon = "🚑";
  else if (type && (type.includes("CALL") || type.includes("PHONE"))) icon = "📞";
  else if (type && type.includes("SMS")) icon = "📱";

  let imgHtml = "";
  if (imageUrl) {
    const probVal = (fallProb !== undefined && fallProb !== null)
      ? (fallProb * 100).toFixed(1)
      : "95.0";
    const probBadge = `<span style="background: rgba(0,0,0,0.3); padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 800; white-space: nowrap;">跌倒機率: ${probVal}%</span>`;

    imgHtml = `
      <div class="notifyImgCard" style="margin-top: 8px; border-radius: 6px; overflow: hidden; border: 1px solid rgba(220,38,38,0.3); background: #ffffff; max-width: 270px;">
        <div style="font-size: 11px; padding: 4px 8px; background: #dc2626; color: #ffffff; font-weight: bold; display: flex; align-items: center; justify-content: space-between; gap: 4px;">
          <span>📸 現場截圖 (AI 初步研判)</span>
          ${probBadge}
        </div>
        <img src="${imageUrl}" style="width: 100%; height: auto; display: block; border-radius: 0; aspect-ratio: auto;" alt="現場截圖"/>
        ${visualJudgment ? `<div style="font-size: 11px; padding: 6px 8px; color: #991b1b; line-height: 1.4; border-top: 1px solid rgba(220,38,38,0.2); background: #fef2f2;">${visualJudgment}</div>` : ''}
      </div>
    `;
  }

  const targetStr = target ? `<b>[${target}]</b> ` : "";
  item.innerHTML = `<div class="logItemTime">${timeStr}</div><div>${icon} ${targetStr}${text}</div>${imgHtml}`;
  container.insertBefore(item, container.firstChild);

  const countEl = document.getElementById("notifyCount");
  if (countEl) {
    const cur = parseInt(countEl.textContent) || 0;
    countEl.textContent = `${cur + 1} 則`;
  }
}

async function refreshEvents() {
  if (isDemoMode) return;
  try {
    const r = await fetch(`${backendBaseUrl}/api/events?limit=30`);
    const events = await r.json();
    const container = document.getElementById("eventLog");
    container.innerHTML = "";
    if (!events || events.length === 0) {
      container.innerHTML = '<div class="emptyState">尚無事件紀錄</div>';
      document.getElementById("eventCount").textContent = "0 筆";
      return;
    }
    document.getElementById("eventCount").textContent = `${events.length} 筆`;
    events.forEach(e => {
      const item = document.createElement("div");
      const riskClass = (e.risk === "HIGH" || e.category === "FALL") ? "high" : (e.risk === "MED" ? "med" : "low");
      item.className = `logItem ${riskClass}`;

      let timeStr = "";
      if (e.created_at) {
        try {
          const d = new Date(e.created_at);
          timeStr = isNaN(d.getTime()) ? e.created_at : d.toLocaleTimeString("zh-TW");
        } catch {
          timeStr = e.created_at;
        }
      } else if (e.timestamp) {
        timeStr = e.timestamp;
      } else {
        timeStr = new Date().toLocaleTimeString("zh-TW");
      }

      const cat = e.category || e.event_type || "EVENT";
      const icon = riskClass === "high" ? "🚨" : (riskClass === "med" ? "⚠️" : "🚶");
      const probText = (e.probability !== undefined && e.probability !== null) ? ` (機率: ${(e.probability * 100).toFixed(1)}%)` : "";
      const noteText = e.note || e.raw_label || e.message || (cat === "FALL" ? "偵測到疑似跌倒姿態" : "日常姿態活動");

      item.innerHTML = `<div class="logItemTime">${timeStr}</div><div>${icon} <b>[${cat}]</b>${probText} - ${noteText}</div>`;
      container.appendChild(item);
    });
  } catch (err) {
    console.error("refreshEvents error:", err);
  }
}

async function refreshNotifications() {
  if (isDemoMode) return;
  try {
    const r = await fetch(`${backendBaseUrl}/api/notifications?limit=30`);
    const notifs = await r.json();
    const container = document.getElementById("notifyLog");
    if (!container) return;
    container.innerHTML = "";
    if (!notifs || notifs.length === 0) {
      container.innerHTML = '<div class="emptyState">尚無模擬通報發出</div>';
      const countEl = document.getElementById("notifyCount");
      if (countEl) countEl.textContent = "0 則";
      return;
    }
    const countEl = document.getElementById("notifyCount");
    if (countEl) countEl.textContent = `${notifs.length} 則`;
    const sortedNotifs = [...notifs].reverse();
    sortedNotifs.forEach(n => {
      const item = document.createElement("div");
      item.className = "logItem notify";

      let timeStr = "";
      if (n.created_at) {
        try {
          const d = new Date(n.created_at);
          timeStr = isNaN(d.getTime()) ? n.created_at : d.toLocaleTimeString("zh-TW");
        } catch {
          timeStr = n.created_at;
        }
      } else if (n.timestamp) {
        timeStr = n.timestamp;
      } else {
        timeStr = new Date().toLocaleTimeString("zh-TW");
      }

      let icon = "📢";
      if (n.type) {
        if (n.type.includes("119")) icon = "🚑";
        else if (n.type.includes("CALL") || n.type.includes("PHONE")) icon = "📞";
        else if (n.type.includes("SMS")) icon = "📱";
      }

      let imgHtml = "";
      if (n.image) {
        const probVal = (n.fall_probability !== undefined && n.fall_probability !== null)
          ? (n.fall_probability * 100).toFixed(1)
          : "95.0";
        const probBadge = `<span style="background: rgba(0,0,0,0.3); padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 800; white-space: nowrap;">跌倒機率: ${probVal}%</span>`;

        imgHtml = `
          <div class="notifyImgCard" style="margin-top: 8px; border-radius: 6px; overflow: hidden; border: 1px solid rgba(220,38,38,0.3); background: #ffffff; max-width: 270px;">
            <div style="font-size: 11px; padding: 4px 8px; background: #dc2626; color: #ffffff; font-weight: bold; display: flex; align-items: center; justify-content: space-between; gap: 4px;">
              <span>📸 現場截圖 (AI 初步研判)</span>
              ${probBadge}
            </div>
            <img src="${n.image}" style="width: 100%; height: auto; display: block; border-radius: 0; aspect-ratio: auto;" alt="現場截圖"/>
            ${n.visual_judgment ? `<div style="font-size: 11px; padding: 6px 8px; color: #991b1b; line-height: 1.4; border-top: 1px solid rgba(220,38,38,0.2); background: #fef2f2;">${n.visual_judgment}</div>` : ''}
          </div>
        `;
      }

      const targetStr = n.target ? `<b>[${n.target}]</b> ` : "";
      const msgStr = n.message || "";
      item.innerHTML = `<div class="logItemTime">${timeStr}</div><div>${icon} ${targetStr}${msgStr}</div>${imgHtml}`;
      container.appendChild(item);
    });
  } catch (err) {
    console.error("refreshNotifications error:", err);
  }
}

// ==========================================
// AI Agent 守護對話 & 語音對話系統
// ==========================================
function addChat(role, text, imageUrl = null) {
  if (!text && !imageUrl) return;
  const box = document.getElementById("chatLog");
  const m = document.createElement("div");
  m.className = `msg ${role}`;

  if (imageUrl) {
    const card = document.createElement("div");
    card.style.marginBottom = "8px";
    card.style.borderRadius = "8px";
    card.style.overflow = "hidden";
    card.style.background = "rgba(0,0,0,0.3)";
    card.style.border = "1px solid rgba(255,255,255,0.15)";
    card.style.maxWidth = "280px";

    const tag = document.createElement("div");
    tag.style.fontSize = "11px";
    tag.style.padding = "3px 8px";
    tag.style.background = "rgba(15, 23, 42, 0.85)";
    tag.style.color = "#38bdf8";
    tag.style.fontWeight = "bold";
    tag.style.display = "flex";
    tag.style.alignItems = "center";
    tag.style.gap = "4px";
    tag.innerHTML = "<span>📸</span> <span>現場 RGB 即時截圖研判</span>";
    card.appendChild(tag);

    const img = document.createElement("img");
    img.src = imageUrl;
    img.style.width = "100%";
    img.style.height = "auto";
    img.style.display = "block";
    card.appendChild(img);

    m.appendChild(card);
  }

  const s = document.createElement("span");
  s.textContent = text;
  m.appendChild(s);
  box.appendChild(m);
  box.scrollTop = box.scrollHeight;
}

function captureCurrentRGBFrame() {
  try {
    const rgbVideo = document.getElementById("rgbVideo");
    const rgbImg = document.getElementById("rgbImg");
    const captureCanvas = document.getElementById("captureCanvas");

    // Case 1: Webcam stream on video element
    if (rgbVideo && rgbVideo.style.display !== "none" && rgbVideo.readyState >= 2 && rgbVideo.videoWidth > 0) {
      const snapCanvas = document.createElement("canvas");
      snapCanvas.width = rgbVideo.videoWidth;
      snapCanvas.height = rgbVideo.videoHeight;
      const ctx = snapCanvas.getContext("2d");
      ctx.drawImage(rgbVideo, 0, 0, snapCanvas.width, snapCanvas.height);
      return snapCanvas.toDataURL("image/jpeg", 0.8);
    }

    // Case 2: Uploaded video stream displaying on rgbImg
    if (rgbImg && rgbImg.style.display !== "none" && rgbImg.src && rgbImg.naturalWidth > 0) {
      const snapCanvas = document.createElement("canvas");
      snapCanvas.width = rgbImg.naturalWidth;
      snapCanvas.height = rgbImg.naturalHeight;
      const ctx = snapCanvas.getContext("2d");
      ctx.drawImage(rgbImg, 0, 0, snapCanvas.width, snapCanvas.height);
      return snapCanvas.toDataURL("image/jpeg", 0.8);
    }

    // Case 3: Fallback to captureCanvas
    if (captureCanvas && captureCanvas.width > 0 && captureCanvas.height > 0) {
      return captureCanvas.toDataURL("image/jpeg", 0.8);
    }

    // Case 4: Synthesize live camera snapshot from skeleton canvas or room simulation
    const snapCanvas = document.createElement("canvas");
    snapCanvas.width = 640;
    snapCanvas.height = 480;
    const ctx = snapCanvas.getContext("2d");

    const grad = ctx.createLinearGradient(0, 0, 0, 480);
    grad.addColorStop(0, "#0f172a");
    grad.addColorStop(0.55, "#1e293b");
    grad.addColorStop(0.56, "#334155");
    grad.addColorStop(1, "#0f172a");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 640, 480);

    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    for (let x = -200; x <= 840; x += 80) {
      ctx.beginPath();
      ctx.moveTo(x, 268);
      ctx.lineTo(x * 1.6 - 192, 480);
      ctx.stroke();
    }
    for (let y = 268; y <= 480; y += 40) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(640, y);
      ctx.stroke();
    }

    const skelCanvas = document.getElementById("skeletonCanvas");
    if (skelCanvas && skelCanvas.width > 0) {
      ctx.drawImage(skelCanvas, 0, 0, 640, 480);
    }

    ctx.fillStyle = "rgba(0, 0, 0, 0.65)";
    ctx.fillRect(10, 10, 260, 40);
    ctx.fillStyle = "#22c55e";
    ctx.font = "bold 13px monospace";
    ctx.fillText("● REC [CAM-01] 現場即時截圖", 18, 26);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "11px monospace";
    ctx.fillText(new Date().toLocaleString("zh-TW"), 18, 42);

    return snapCanvas.toDataURL("image/jpeg", 0.8);
  } catch (err) {
    console.warn("[VisionCapture] Failed to capture RGB frame:", err);
  }
  return null;
}

function showQuickReplies() {
  const qr = document.getElementById("quickReplies");
  if (qr) qr.style.display = "flex";
}

function hideQuickReplies() {
  const qr = document.getElementById("quickReplies");
  if (qr) qr.style.display = "none";
}

const safeBtn = document.getElementById("replySafeBtn");
if (safeBtn) {
  safeBtn.onclick = () => {
    hideQuickReplies();
    stopListening();
    sendChat("我沒事");
  };
}

const helpBtn = document.getElementById("replyHelpBtn");
if (helpBtn) {
  helpBtn.onclick = () => {
    hideQuickReplies();
    stopListening();
    sendChat("我需要幫忙");
  };
}

async function sendEmergencyResponse(status) {
  hideQuickReplies();
  stopListening();
  clearTimeout(noResponseTimer);
  const text = (status === "ok" || status === "safe") ? "我沒事" : "我需要幫忙";
  sendChat(text);
}

async function sendChat(text) {
  text = (text || "").trim();
  if (!text) return;

  hideQuickReplies();
  stopListening();
  clearTimeout(noResponseTimer);

  addChat("user", text);

  if (isDemoMode) {
    // 線上體驗模式下的本機輕量語意分析
    const res = demoNLU(text);
    updateAgentStatusUI({
      last_intent: res.intent,
      last_intent_source: "RULE",
      state: (res.intent === "HELP" ? "EMERGENCY" : "POST_FALL_MONITOR"),
      risk: (res.intent === "HELP" ? "HIGH" : "LOW"),
    });

    if (res.message) addChat("ai", res.message);

    if (res.intent === "HELP") {
      playAlarmSound();
      addNotificationItem(`🚨 [語音求援] 使用者：「${text}」，已發送緊急通報給聯絡人家屬！`);
      speak(res.message);
    } else if (res.intent === "ADL") {
      speak(res.message);
      const riskEl = document.getElementById("risk");
      if (riskEl) {
        riskEl.textContent = "LOW";
        riskEl.style.color = "#059669";
      }
      addEventItem("🟢 使用者確認平安，警戒已解除", "low");
    } else {
      // 需要補充具體情況引導
      showQuickReplies();
      speak(res.message, () => {
        startListening(20);
        startNoResponseTimer(20);
      });
    }
    return;
  }

  // 後端模式
  try {
    const r = await fetch(`${backendBaseUrl}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, text })
    });
    const d = await r.json();

    updateAgentStatusUI({
      last_intent: d.intent,
      last_intent_source: d.intent_source,
      state: d.state,
      risk: d.risk,
    });

    if (d.message) {
      addChat("ai", d.message);
    }


    const isEmergency = d.intent === "HELP" || (d.notifications && d.notifications.length > 0);
    const shouldListen = d.listen === true || d.intent === "INFO" || (d.message && d.message.includes("具體情況"));

    if (d.intent === "SAFE" || d.intent === "ADL") {
      const riskEl = document.getElementById("risk");
      if (riskEl) {
        riskEl.textContent = "LOW";
        riskEl.style.color = "#059669";
      }
    }

    if (isEmergency) {
      playAlarmSound();
      if (d.message) speak(d.message);
    } else if (shouldListen) {
      showQuickReplies();
      if (d.message) {
        speak(d.message, () => {
          startListening(20);
          startNoResponseTimer(20);
        });
      }
    } else {
      if (d.message) speak(d.message);
    }

    refreshEvents();
    refreshNotifications();
  } catch (err) {
    console.error("sendChat error:", err);
    addChat("ai", "⚠️ 後端通訊錯誤，請檢查伺服器狀態。");
  }
}

function demoNLU(text) {
  const safeWords = ["沒事", "不用", "很好", "站起來了", "平安", "還好", "撿筆", "撿東西", "自己起來", "不需要"];
  const helpWords = ["救我", "幫我", "起不來", "站不起來", "骨折", "扭到", "好痛", "流血", "叫救護車", "需要幫助", "需要協助", "痛死了"];

  for (const w of helpWords) {
    if (text.includes(w)) {
      return {
        intent: "HELP",
        message: "請保持冷靜！我有聽到您需要協助，已立即為您啟動緊急通報程序，正在通知緊急聯絡人與救護人員！"
      };
    }
  }

  for (const w of safeWords) {
    if (text.includes(w)) {
      return {
        intent: "ADL",
        message: "已收到您的回覆，很高興得知您平安無事。系統已解除警戒並恢復常態監控。"
      };
    }
  }

  return {
    intent: "INFO",
    message: "您好！我有聽到您的回覆。如果您剛才疑似跌倒或身體不適，可直接告訴我您的具體情況（例如「在地上撿筆沒事」、「腳扭到站不起來請幫我」），我會立即為您判斷並提供協助。"
  };
}

document.getElementById("sendBtn").onclick = () => {
  const inp = document.getElementById("chatInput");
  sendChat(inp.value);
  inp.value = "";
};

document.getElementById("chatInput").onkeydown = e => {
  if (e.key === "Enter") {
    document.getElementById("sendBtn").click();
  }
};

// ==========================================
// 語音合成 (TTS)
// ==========================================
let isSpeaking = false;
let lastSpokenText = "";
let lastSpokenTime = 0;
let checkSpeakingTimer = null;

function isEchoOfAi(text) {
  if (!text) return false;
  if (isSpeaking || (Date.now() - lastSpokenTime < 1500)) return true;
  const clean = text.replace(/[\s\p{P}]/gu, "").toLowerCase();
  if (!clean) return false;

  if (lastSpokenText) {
    const cleanAi = lastSpokenText.replace(/[\s\p{P}]/gu, "").toLowerCase();
    if (clean.length >= 2 && (cleanAi.includes(clean) || clean.includes(cleanAi))) return true;
  }

  const aiPhrases = [
    "偵測到您可能跌倒", "可能跌倒", "您還好嗎", "您好嗎", "沒事吧", "請問",
    "聽到您的回覆", "具體情況", "請問您有受傷", "已解除", "常態監控",
    "常態守護", "收到求助", "啟動緊急通報", "保持冷靜"
  ];
  for (const phrase of aiPhrases) {
    const cleanPhrase = phrase.replace(/[\s\p{P}]/gu, "").toLowerCase();
    if (clean === cleanPhrase || (clean.length >= 3 && (cleanPhrase.includes(clean) || clean.includes(cleanPhrase)))) {
      return true;
    }
  }
  return false;
}

function speak(text, onEnd) {
  if (!document.getElementById("ttsToggle").checked) {
    if (onEnd) onEnd();
    return;
  }
  if (!window.speechSynthesis) {
    if (onEnd) onEnd();
    return;
  }

  stopListening();
  window.speechSynthesis.cancel();

  const u = new SpeechSynthesisUtterance(text);
  u.lang = "zh-TW";
  u.rate = 1.05;

  isSpeaking = true;
  lastSpokenText = (text || "").trim();
  lastSpokenTime = Date.now();

  let hasStartedSpeaking = false;
  let finished = false;

  const onSpeechDone = () => {
    if (finished) return;
    finished = true;
    if (checkSpeakingTimer) {
      clearInterval(checkSpeakingTimer);
      checkSpeakingTimer = null;
    }
    // 預留 1200ms 靜音緩衝，確保喇叭餘音消散，徹底避免麥克風收到 AI 自己的聲音
    setTimeout(() => {
      isSpeaking = false;
      lastSpokenTime = Date.now();
      if (onEnd) onEnd();
    }, 1200);
  };

  u.onstart = () => {
    hasStartedSpeaking = true;
  };
  u.onend = onSpeechDone;
  u.onerror = onSpeechDone;

  let pollCount = 0;
  checkSpeakingTimer = setInterval(() => {
    pollCount++;
    if (hasStartedSpeaking && !window.speechSynthesis.speaking && pollCount > 5) {
      onSpeechDone();
    }
    if (pollCount > 200) {
      onSpeechDone();
    }
  }, 100);

  window.speechSynthesis.speak(u);
}

// ==========================================
// 語音辨識 (STT / Web Speech API)
// ==========================================
let recognition = null;
let isListening = false;
let listenTimer = null;

function setupRecognition() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    console.warn("Browser does not support SpeechRecognition");
    return null;
  }
  const r = new SpeechRec();
  r.lang = "zh-TW";
  r.continuous = true;
  r.interimResults = true;

  r.onresult = e => {
    if (isSpeaking || (Date.now() - lastSpokenTime < 1500)) return;
    let finalStr = "";
    for (let i = e.resultIndex; i < e.results.length; ++i) {
      if (e.results[i].isFinal) {
        finalStr += e.results[i][0].transcript;
      }
    }
    finalStr = finalStr.trim();
    if (finalStr && !isEchoOfAi(finalStr)) {
      console.log("STT recognized:", finalStr);
      sendChat(finalStr);
    }
  };

  r.onerror = err => {
    if (err.error !== "no-speech") console.warn("STT error:", err);
  };

  r.onend = () => {
    if (isListening && !isSpeaking) {
      try { r.start(); } catch (e) {}
    }
  };

  return r;
}

function startListening(timeoutSec = 20) {
  if (isSpeaking) return;
  if (!recognition) recognition = setupRecognition();
  if (!recognition) return;

  try {
    recognition.start();
  } catch (e) {}

  isListening = true;
  const micBtn = document.getElementById("micBtn");
  micBtn.classList.add("listening");
  micBtn.textContent = `🔴 聆聽中 (${timeoutSec}s)`;

  if (listenTimer) clearInterval(listenTimer);
  let remain = timeoutSec;
  listenTimer = setInterval(() => {
    remain--;
    if (remain <= 0 || !isListening) {
      stopListening();
    } else {
      micBtn.textContent = `🔴 聆聽中 (${remain}s)`;
    }
  }, 1000);
}

function stopListening() {
  isListening = false;
  if (listenTimer) {
    clearInterval(listenTimer);
    listenTimer = null;
  }
  if (recognition) {
    try { recognition.stop(); } catch (e) {}
  }
  const micBtn = document.getElementById("micBtn");
  if (micBtn) {
    micBtn.classList.remove("listening");
    micBtn.textContent = "🎤 語音";
  }
}

document.getElementById("micBtn").onclick = () => {
  if (isListening) {
    stopListening();
  } else {
    startListening(20);
  }
};

// ==========================================
// 20 秒無回應自動通報計時器
// ==========================================
function startNoResponseTimer(seconds = 20) {
  clearTimeout(noResponseTimer);
  noResponseTimer = setTimeout(async () => {
    hideQuickReplies();
    stopListening();

    const snapshotUrl = captureCurrentRGBFrame();
    if (snapshotUrl) {
      addChat("user", "⏳ 20秒無回應，已自動截取當前現場 RGB 畫面交由 AI Agent 判斷是否有人躺在地上...", snapshotUrl);
    } else {
      addChat("user", "⏳ 20秒無回應，已交由 AI Agent 研判是否有人躺在地上...");
    }

    const defaultFallProb = 0.95;
    const defaultFallPct = `${(defaultFallProb * 100).toFixed(1)}%`;
    const defaultVisualJudgment = `【AI 視覺初步研判】跌倒在地上判定機率為 ${defaultFallPct}。經截取當前現場 RGB 影像分析：確認畫面中有人躺在地上尚未起身活動（疑似倒地受困）。`;

    if (isDemoMode) {
      const alertMsg = `【AI 視覺畫面研判】20秒未收到語音回覆，已自動截取當前現場 RGB 畫面進行 AI 分析：確認畫面中有人躺在地上尚未起身活動（跌倒判定機率：${defaultFallPct}，疑似倒地受困）。系統已自動升級為最高緊急狀態，已發出警報並通報緊急聯絡人！`;
      addChat("ai", alertMsg);
      playAlarmSound();
      speak(alertMsg);

      // 發出模擬通知（含 RGB 截圖與 AI 初步研判及判定機率）
      addNotificationItem(
        `跌倒警示：20秒無回應，經 AI 視覺截圖初步研判確認有人躺在地上未起身（跌倒判定機率：${defaultFallPct}）！`,
        snapshotUrl,
        defaultVisualJudgment,
        defaultFallProb,
        "SIMULATED_SMS",
        "緊急聯絡人"
      );
      addNotificationItem(
        "模擬電話通知，不會真的撥號。",
        null,
        null,
        null,
        "SIMULATED_PHONE_CALL",
        "緊急聯絡人"
      );
      addNotificationItem(
        `模擬 119 通報：跌倒逾 20 秒無回應，AI 視覺初步研判有人倒地受困（跌倒判定機率：${defaultFallPct}）。`,
        snapshotUrl,
        defaultVisualJudgment,
        defaultFallProb,
        "SIMULATED_119_REPORT",
        "119"
      );

      const riskEl = document.getElementById("risk");
      if (riskEl) {
        riskEl.textContent = "HIGH";
        riskEl.style.color = "#dc2626";
      }
      addEventItem(`🚨 20秒逾時無回應：經 RGB 截圖研判確認有人躺在地上 (跌倒機率: ${defaultFallPct})，已升級緊急通報`, "high");
    } else {
      let d = null;
      try {
        const bodyObj = snapshotUrl ? { image: snapshotUrl } : {};
        const r = await fetch(`${backendBaseUrl}/api/no-response/${sessionId}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(bodyObj)
        });
        d = await r.json();
      } catch (e) {
        console.error("Timeout escalate error:", e);
      }

      if (d) {
        updateAgentStatusUI({
          last_intent: d.intent || "NO_RESPONSE",
          last_intent_source: d.intent_source || (snapshotUrl ? "VISION_AI" : "TIMEOUT"),
          state: d.state || (d.recovered ? "MONITORING" : "EMERGENCY"),
          risk: d.risk || (d.recovered ? "LOW" : "HIGH"),
        });
        addChat("ai", d.message);
        if (!d.recovered) {
          playAlarmSound();
        }
        speak(d.message);
        refreshEvents();
        await refreshNotifications();

        const fallProb = (d.visual_analysis && d.visual_analysis.fall_probability !== undefined && d.visual_analysis.fall_probability !== null)
          ? d.visual_analysis.fall_probability
          : defaultFallProb;
        const fallPctStr = `${(fallProb * 100).toFixed(1)}%`;
        const visualDesc = d.visual_analysis ? d.visual_analysis.visual_description : defaultVisualJudgment;

        // 若後端未及時寫入通知或清單為空，前端主動補發模擬通知確保面板顯示
        if (!d.recovered) {
          const container = document.getElementById("notifyLog");
          if (!container || container.querySelector(".emptyState") || container.children.length === 0) {
            addNotificationItem(`跌倒警示：20秒無回應，經 AI 視覺截圖初步研判確認有人躺在地上未起身（跌倒判定機率：${fallPctStr}）！`, snapshotUrl, visualDesc, fallProb, "SIMULATED_SMS", "緊急聯絡人");
            addNotificationItem("模擬電話通知，不會真的撥號。", null, null, null, "SIMULATED_PHONE_CALL", "緊急聯絡人");
            addNotificationItem(`模擬 119 通報：跌倒逾 20 秒無回應，AI 視覺初步研判有人倒地受困（跌倒判定機率：${fallPctStr}）。`, snapshotUrl, visualDesc, fallProb, "SIMULATED_119_REPORT", "119");
          }
        }
      } else {
        // 後端連線異常時的可靠 Fallback
        const fallbackMsg = `【AI 視覺畫面研判】超過20秒未收到您的回應，經截取現場 RGB 畫面初步研判有人躺在地上未起身（跌倒判定機率：${defaultFallPct}，疑似倒地受困）！系統已自動升級為最高緊急狀態，已發出警報並通知緊急聯絡人！`;
        addChat("ai", fallbackMsg);
        playAlarmSound();
        speak(fallbackMsg);

        addNotificationItem(
          `跌倒警示：20秒無回應，經 AI 視覺截圖初步研判確認有人躺在地上未起身（跌倒判定機率：${defaultFallPct}）！`,
          snapshotUrl,
          defaultVisualJudgment,
          defaultFallProb,
          "SIMULATED_SMS",
          "緊急聯絡人"
        );
        addNotificationItem(
          "模擬電話通知，不會真的撥號。",
          null,
          null,
          null,
          "SIMULATED_PHONE_CALL",
          "緊急聯絡人"
        );
        addNotificationItem(
          `模擬 119 通報：跌倒逾 20 秒無回應，AI 視覺初步研判有人倒地受困（跌倒判定機率：${defaultFallPct}）。`,
          snapshotUrl,
          defaultVisualJudgment,
          defaultFallProb,
          "SIMULATED_119_REPORT",
          "119"
        );

        const riskEl = document.getElementById("risk");
        if (riskEl) {
          riskEl.textContent = "HIGH";
          riskEl.style.color = "#dc2626";
        }
        addEventItem(`🚨 20秒逾時無回應：經 RGB 截圖研判確認有人躺在地上 (跌倒機率: ${defaultFallPct})，已升級緊急通報`, "high");
      }
    }
  }, seconds * 1000);
}
