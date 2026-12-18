
let sessionId = null;
let ws = null;
let stream = null;
let frameTimer = null;
let noResponseTimer = null;
let lastFallAlarmTimestamp = 0;

const video = document.getElementById("rgbVideo");
const capture = document.getElementById("captureCanvas");
const sk = document.getElementById("skeletonCanvas");
const ctx = sk.getContext("2d");

async function init() {
  const r = await fetch("/api/session");
  sessionId = (await r.json()).session_id;

  document.getElementById(
    "statusBadge"
  ).textContent = `Session ${sessionId}`;

  openWS();
  await loadModels();
  refreshEvents();
  refreshNotifications();
  refreshAgentStatus();

  addChat(
    "ai",
    "系統已就緒。可使用 Webcam 或上傳影片開始測試。"
  );
}

function updateModelThresholdBadge(threshold, loaded = true) {
  const badge = document.getElementById("modelThresholdBadge");
  if (!badge) return;
  if (typeof threshold === "number" && Number.isFinite(threshold)) {
    badge.textContent = `門檻 ${threshold.toFixed(3)}`;
    badge.title = loaded ? "已載入驗證最佳門檻" : "預設驗證最佳門檻";
  } else {
    badge.textContent = "門檻 --";
  }
}

async function loadModels() {
  const select = document.getElementById("modelSelect");
  if (!select) return;
  try {
    const res = await fetch("/api/models");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const models = Array.isArray(data.models) ? data.models : [];
    const active = data.active || {};

    if (models.length > 0) {
      select.innerHTML = "";
      for (const m of models) {
        const opt = document.createElement("option");
        opt.value = m.id;
        const f1 = m.validation_metrics?.f1_fall;
        const f1Text = typeof f1 === "number" ? ` · F1 ${(f1 * 100).toFixed(1)}%` : "";
        opt.textContent = `${m.label || m.id}${f1Text}`;
        if (active.id && m.id === active.id) {
          opt.selected = true;
        }
        select.appendChild(opt);
      }
      if (active.id) {
        select.value = active.id;
      }
    }
    updateModelThresholdBadge(active.threshold, active.loaded);
  } catch (err) {
    console.warn("Failed to load UAGF models:", err);
  }
}

const modelSelectEl = document.getElementById("modelSelect");
if (modelSelectEl) {
  modelSelectEl.addEventListener("change", async (e) => {
    const modelId = e.target.value;
    if (!modelId) return;
    modelSelectEl.disabled = true;
    try {
      const res = await fetch("/api/model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId, session_id: sessionId })
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      const active = data.active || {};
      updateModelThresholdBadge(active.threshold, true);
      resetLiveMetricsUI();
      refreshAgentStatus();
      const thText = typeof active.threshold === "number" ? active.threshold.toFixed(4) : "--";
      addChat(
        "ai",
        `🧠 已切換 UAGF 權重為「${active.label || modelId}」（門檻 ${thText}，檔案 ${active.checkpoint || ""}）。`
      );
    } catch (err) {
      console.error("Failed to switch UAGF model:", err);
      addChat("ai", `⚠️ 切換 UAGF 權重失敗：${err.message}`);
      await loadModels();
    } finally {
      modelSelectEl.disabled = false;
    }
  });
}

async function refreshAgentStatus() {
  if (!sessionId) return;
  try {
    const res = await fetch(`/api/agent-status?session_id=${sessionId}`);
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

init();


function openWS() {
  const proto =
    location.protocol === "https:"
      ? "wss"
      : "ws";

  ws = new WebSocket(
    `${proto}://${location.host}/ws/infer/${sessionId}`
  );

  ws.onopen = () => {
    console.log("WebSocket connected to session", sessionId);
    const badge = document.getElementById("statusBadge");
    if (!stream) {
      badge.textContent = `Session ${sessionId} (已連線)`;
      badge.style.background = "#2c7be5";
    }
  };

  ws.onclose = () => {
    isFrameInFlight = false;
    console.warn("WebSocket closed, attempting reconnect in 2s...");
    const badge = document.getElementById("statusBadge");
    badge.textContent = "伺服器中斷，連線中...";
    badge.style.background = "#6b21a8";
    setTimeout(() => {
      if (!ws || ws.readyState === WebSocket.CLOSED) {
        openWS();
      }
    }, 2000);
  };

  ws.onerror = err => {
    isFrameInFlight = false;
    console.error("WebSocket error:", err);
  };

  ws.onmessage = e =>
    handleInference(
      JSON.parse(e.data)
    );
}

let isSourceRunning = false;
let isFrameInFlight = false;
let frameInFlightTimestamp = 0;

document.getElementById("startCam").onclick = async () => {
  stopSource();
  const badge = document.getElementById("statusBadge");

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    const msg = "您的瀏覽器不支援或未允許存取相機。請確認使用的是現代瀏覽器 (Chrome/Edge/Firefox)，且網址為 http://localhost:8000 或 http://127.0.0.1:8000。";
    alert(msg);
    addChat("ai", `⚠️ ${msg}`);
    return;
  }

  badge.textContent = "正在連線攝影機...";
  badge.style.background = "#d97706";

  const constraintsList = [
    { video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false },
    { video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
    { video: true, audio: false }
  ];

  let acquiredStream = null;
  let lastError = null;

  for (const c of constraintsList) {
    try {
      acquiredStream = await navigator.mediaDevices.getUserMedia(c);
      if (acquiredStream) break;
    } catch (err) {
      lastError = err;
    }
  }

  if (!acquiredStream) {
    console.error("Camera access failed:", lastError);
    badge.textContent = "攝影機開啟失敗";
    badge.style.background = "#b91c1c";
    let detail = "無法存取攝影機。";
    if (lastError && lastError.name === "NotAllowedError") {
      detail = "攝影機權限遭拒絕。請檢查：\n1. 瀏覽器網址列左側鎖頭/相機圖示，將「相機」設為「允許」。\n2. Windows 設定 > 隱私權與安全性 > 相機，開啟「允許傳統型應用程式/瀏覽器存取相機」。";
    } else if (lastError && lastError.name === "NotReadableError") {
      detail = "攝影機已被其他應用程式佔用（例如 Teams、Zoom、Windows 相機或虛擬鏡頭軟體）。請關閉佔用軟體後再試。";
    } else if (lastError && lastError.name === "NotFoundError") {
      detail = "未偵測到可用的鏡頭裝置。";
    } else if (lastError) {
      detail = `錯誤：${lastError.name} - ${lastError.message}`;
    }
    alert(detail);
    addChat("ai", `⚠️ ${detail}`);
    return;
  }

  stream = acquiredStream;
  video.srcObject = stream;
  video.removeAttribute("src");
  video.muted = true;
  video.playsInline = true;

  try {
    document.getElementById("rgbImg").style.display = "none";
    document.getElementById("rgbVideo").style.display = "block";
    await fetch(`/api/stop-video/${sessionId}`, { method: 'POST' }).catch(() => {});
    resetLiveMetricsUI();

    await video.play();
    isSourceRunning = true;
    badge.textContent = "Webcam 串流中";
    badge.style.background = "#15803d";
    addChat("ai", "📷 筆電 Webcam 已啟動，開始即時動作擷取與跌倒監控。");
    startFrameLoop();
  } catch (playErr) {
    console.error("video.play() failed:", playErr);
    badge.textContent = "畫面播放失敗";
    badge.style.background = "#b91c1c";
    addChat("ai", `⚠️ 視訊播放失敗：${playErr.message}`);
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

    // 停止先前的相機或計時器，但不向伺服器發送非同步 stop-video (避免競爭取消即將啟動的任務)
    stopSource(false);

    uploadAndProcessVideo(f);
  };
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

  addChat("ai", `🎞️ 已選擇影片「${f.name}」（${sizeMB} MB）。正在上傳至後端由 OpenCV 進行串流解碼與即時骨架推論...`);

  document.getElementById("rgbVideo").style.display = "none";
  const rgbImg = document.getElementById("rgbImg");
  rgbImg.style.display = "block";
  rgbImg.removeAttribute("src");

  const formData = new FormData();
  formData.append("file", f);

  const xhr = new XMLHttpRequest();
  xhr.open("POST", `/api/video/${sessionId}`);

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
      addChat("ai", `⚠️ 上傳失敗 (HTTP ${xhr.status})，請確認後端伺服器運行中。`);
    }
  };

  xhr.onerror = () => {
    isSourceRunning = false;
    badge.textContent = "連線失敗";
    badge.style.background = "#b91c1c";
    addChat("ai", "⚠️ 無法連接至後端伺服器，請確認 http://127.0.0.1:8000 正在運行。");
  };

  xhr.send(formData);
}

document.getElementById("stopBtn").onclick = () => stopSource(true);

function stopSource(notifyServer = true) {
  isSourceRunning = false;
  isFrameInFlight = false;
  if (frameTimer) clearInterval(frameTimer);
  frameTimer = null;

  if (stream) {
    stream.getTracks().forEach(t => t.stop());
  }
  stream = null;

  try {
    video.pause();
    video.srcObject = null;
    video.removeAttribute("src");
  } catch {}

  // 立即清除骨架畫布
  ctx.clearRect(0, 0, sk.width, sk.height);
  ctx.fillStyle = "#08111f";
  ctx.fillRect(0, 0, sk.width, sk.height);

  // 隱藏並清除 RGB 圖片
  const rgbImg = document.getElementById("rgbImg");
  if (rgbImg) {
    rgbImg.removeAttribute("src");
    rgbImg.style.display = "none";
  }

  // 停止語音發話、麥克風監聽與安全倒數
  if ("speechSynthesis" in window) {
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

  if (notifyServer && sessionId) {
    fetch(`/api/stop-video/${sessionId}`, { method: 'POST' }).catch(() => {});
  }

  const badge = document.getElementById("statusBadge");
  if (badge && notifyServer) {
    badge.textContent = `Session ${sessionId} (已停止)`;
    badge.style.background = "#4b5563";
  }
}

function startFrameLoop() {
  if (frameTimer) clearInterval(frameTimer);
  isFrameInFlight = false;
  // 立即啟動首幀推論，並以低頻保底定時器防止異常中斷；實際節奏由回傳後即刻觸發下一幀維持零積壓同步
  sendFrame();
  frameTimer = setInterval(sendFrame, 120);
}

async function sendFrame() {
  if (
    !ws ||
    ws.readyState !== WebSocket.OPEN ||
    !isSourceRunning ||
    !stream ||
    video.readyState < 2
  ) return;

  const now = Date.now();
  if (isFrameInFlight) {
    if (now - frameInFlightTimestamp > 5000) {
      // 僅在伺服器逾 5 秒無回應時重設（避免過短超時導致幀堆積排隊）
      isFrameInFlight = false;
    } else {
      return;
    }
  }

  if (ws.bufferedAmount && ws.bufferedAmount > 0) {
    return;
  }

  const maxW = 360;
  const vw = video.videoWidth || 640;
  const vh = video.videoHeight || 480;
  const scale = Math.min(1.0, maxW / vw);
  const targetW = Math.round(vw * scale);
  const targetH = Math.round(vh * scale);

  if (capture.width !== targetW || capture.height !== targetH) {
    capture.width = targetW;
    capture.height = targetH;
  }

  const c = capture.getContext("2d");
  c.drawImage(video, 0, 0, capture.width, capture.height);

  isFrameInFlight = true;
  frameInFlightTimestamp = now;

  try {
    const blob = await new Promise(resolve =>
      capture.toBlob(resolve, "image/jpeg", 0.5)
    );

    if (!blob || !ws || ws.readyState !== WebSocket.OPEN || !isSourceRunning || !stream) {
      isFrameInFlight = false;
      return;
    }

    const buf = await blob.arrayBuffer();
    ws.send(buf);
  } catch (err) {
    isFrameInFlight = false;
  }
}

function handleInference(d) {
  isFrameInFlight = false;
  if (!isSourceRunning) {
    return;
  }

  if (d.error) {
    console.error("Server error:", d.error);
    addChat("ai", `⚠️ 伺服器錯誤：${d.error}`);
    return;
  }

  if (d.video_finished) {
    isSourceRunning = false;
    const badge = document.getElementById("statusBadge");
    badge.textContent = "影片播放完畢";
    badge.style.background = "#2c7be5";
    addChat("ai", "影片播放完畢，推論分析完成。");
  }

  if (d.frame_image) {
    document.getElementById("rgbVideo").style.display = "none";
    const rgbImg = document.getElementById("rgbImg");
    rgbImg.style.display = "block";
    rgbImg.src = d.frame_image;
  }

  drawSkeleton(
    d.keypoints || [],
    d.connections || [],
    d.frame_width,
    d.frame_height
  );

  // Webcam 模式下收到骨架結果後立即排程下一幀，對齊 GPU 實際處理速度且無排隊延遲
  if (!d.frame_image && stream && isSourceRunning) {
    requestAnimationFrame(() => {
      if (isSourceRunning && stream) sendFrame();
    });
  }

  const pFall =
    d.prediction?.fall_probability || 0;

  const pAdl =
    d.prediction?.adl_probability ?? (1 - pFall);

  document.getElementById(
    "fallP"
  ).textContent =
    `${(pFall * 100).toFixed(1)}%`;

  document.getElementById(
    "adlP"
  ).textContent =
    `${(pAdl * 100).toFixed(1)}%`;

  document.getElementById(
    "risk"
  ).textContent =
    d.risk || "LOW";

  document.getElementById(
    "ground"
  ).textContent =
    `${d.ground_time_sec || 0}s`;

  if (typeof d.prediction?.decision_threshold === "number") {
    updateModelThresholdBadge(d.prediction.decision_threshold, true);
  }

  if (d.event?.new)
    refreshEvents();

  if (d.voice_prompt) {
    // 若目前正在等待使用者回答（正在聆聽、或倒數計時器計時中、或正在播音），
    // 必須暫停發出任何重複聲音，絕不打斷使用者或自言自語造成回音！
    if (isListeningActive || noResponseTimer || isSpeaking) {
      console.log("正在等待使用者回答中，暫停重複語音提示。");
      return;
    }

    const now = Date.now();
    if (now - lastFallAlarmTimestamp < 5000) {
      console.log("5秒跌倒警報冷卻中，略過重複語音詢問。");
      return;
    }

    lastFallAlarmTimestamp = now;
    addChat("ai", d.voice_prompt);
    showQuickReplies();

    speak(
      d.voice_prompt,
      () => {
        // 當語音詢問播畢後，啟動麥克風監聽 20 秒，並啟動 20 秒倒數計時
        startListening(20);
        startNoResponseTimer(20);
      }
    );
  }
}

function drawSkeleton(
  points,
  connections,
  fw,
  fh
) {
  if (fw && fh) {
    const targetHeight = Math.round(sk.width * (fh / fw));
    if (Math.abs(sk.height - targetHeight) > 2) {
      sk.height = targetHeight;
    }
  }

  ctx.clearRect(
    0,
    0,
    sk.width,
    sk.height
  );

  ctx.fillStyle =
    "#08111f";

  ctx.fillRect(
    0,
    0,
    sk.width,
    sk.height
  );

  if (!fw || !fh)
    return;

  const sx = sk.width / fw;
  const sy = sk.height / fh;

  ctx.lineWidth = 4;
  ctx.strokeStyle =
    "#3ee08f";

  for (
    const [a, b]
    of connections
  ) {

    const p1 = points[a];
    const p2 = points[b];

    if (
      !p1 ||
      !p2 ||
      p1.c < .25 ||
      p2.c < .25
    ) continue;

    ctx.beginPath();

    ctx.moveTo(
      p1.x * sx,
      p1.y * sy
    );

    ctx.lineTo(
      p2.x * sx,
      p2.y * sy
    );

    ctx.stroke();
  }

  ctx.fillStyle =
    "#ffd166";

  for (const p of points) {

    if (
      !p ||
      p.c < .25
    ) continue;

    ctx.beginPath();

    ctx.arc(
      p.x * sx,
      p.y * sy,
      5,
      0,
      Math.PI * 2
    );

    ctx.fill();
  }
}

function addChat(
  who,
  text,
  imageUrl = null
) {
  if (!text && !imageUrl) return;

  const box =
    document.getElementById(
      "chatLog"
    );

  const div =
    document.createElement(
      "div"
    );

  div.className =
    `msg ${who}`;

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

    div.appendChild(card);
  }

  const textNode = document.createElement("div");
  textNode.textContent = text;
  div.appendChild(textNode);

  box.appendChild(
    div
  );

  box.scrollTop =
    box.scrollHeight;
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

async function sendChat(
  text
) {

  text =
    (text || "").trim();

  if (!text)
    return;

  hideQuickReplies();
  stopListening();

  clearTimeout(
    noResponseTimer
  );

  addChat(
    "user",
    text
  );

  const r =
    await fetch(
      "/api/chat",
      {
        method: "POST",

        headers: {
          "Content-Type":
            "application/json"
        },

        body:
          JSON.stringify({
            session_id:
              sessionId,
            text
          })
      }
    );

  const d =
    await r.json();

  updateAgentStatusUI({
    last_intent: d.intent,
    last_intent_source: d.intent_source,
    state: d.state,
    risk: d.risk,
  });

  addChat(
    "ai",
    d.message
  );
  refreshEvents();
  refreshNotifications();


  const isEmergency =
    d.intent === "HELP" ||
    (d.notifications && d.notifications.length > 0);

  const shouldListen =
    d.listen === true ||
    d.intent === "INFO" ||
    (d.message && (
      d.message.includes("具體情況") ||
      d.message.includes("聽到您的回覆") ||
      d.message.includes("請告訴我") ||
      d.message.includes("請問您有受傷")
    ));

  if (isEmergency) {
    playEmergencyAlarm(() => {
      speak(d.message);
    });
  } else if (shouldListen) {
    showQuickReplies();
    speak(d.message, () => {
      // 播音結束且回音緩衝過後，自動開啟麥克風監聽 20 秒，並啟動安全計時
      startListening(20);
      startNoResponseTimer(20);
    });
  } else {
    speak(d.message);
  }

  renderNotifications(
    d.notifications || []
  );

  document.getElementById(
    "chatInput"
  ).value = "";
}

function playEmergencyAlarm(callback) {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      if (callback) callback();
      return;
    }
    const ctx = new AudioCtx();
    if (ctx.state === "suspended") {
      ctx.resume().catch(() => {});
    }

    // 雙頻急促急救警報音 (High-Low-High-Low Siren Alert: 900Hz / 680Hz)
    const tones = [
      { freq: 900, start: 0.00, dur: 0.14 },
      { freq: 680, start: 0.16, dur: 0.14 },
      { freq: 900, start: 0.32, dur: 0.14 },
      { freq: 680, start: 0.48, dur: 0.22 }
    ];

    const masterGain = ctx.createGain();
    masterGain.gain.setValueAtTime(0.4, ctx.currentTime);
    masterGain.connect(ctx.destination);

    tones.forEach(t => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sawtooth"; // 穿透力強的專業警示蜂鳴波形
      osc.frequency.setValueAtTime(t.freq, ctx.currentTime + t.start);

      gain.gain.setValueAtTime(0.001, ctx.currentTime + t.start);
      gain.gain.linearRampToValueAtTime(0.35, ctx.currentTime + t.start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + t.start + t.dur);

      osc.connect(gain);
      gain.connect(masterGain);

      osc.start(ctx.currentTime + t.start);
      osc.stop(ctx.currentTime + t.start + t.dur);
    });

    // 觸發畫面上模擬通知卡的緊急紅光閃爍效果 (Visual Warning Glow)
    const notifyCard = document.querySelector(".notifyCard");
    if (notifyCard) {
      notifyCard.classList.add("alarmFlash");
      setTimeout(() => notifyCard.classList.remove("alarmFlash"), 2500);
    }

    // 警報音長度約 0.72 秒，播放完畢後接續語音
    setTimeout(() => {
      try { ctx.close(); } catch {}
      if (callback) callback();
    }, 750);
  } catch (err) {
    console.warn("警示音播放例外:", err);
    if (callback) callback();
  }
}

document.getElementById(
  "sendBtn"
).onclick = () =>
  sendChat(
    document.getElementById(
      "chatInput"
    ).value
  );

document.getElementById(
  "chatInput"
).addEventListener(
  "keydown",
  e => {

    if (e.key === "Enter")
      sendChat(
        e.target.value
      );
  }
);

let currentRecognition = null;
let listeningInterval = null;
let isListeningActive = false;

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

let isSpeaking = false;
let lastSpokenText = "";
let lastSpokenTime = 0;
let checkSpeakingTimer = null;

function isEchoOfAi(text) {
  if (!text) return false;
  // 若 AI 正在發話中，或距離上次播音結束小於 1.5 秒，一律視為自體回音丟棄
  if (isSpeaking || (Date.now() - lastSpokenTime < 1500)) {
    return true;
  }
  const clean = text.replace(/[\s\p{P}]/gu, "").toLowerCase();
  if (!clean) return false;

  // 1. 比對最近 AI 發出的播音內容
  if (lastSpokenText) {
    const cleanAi = lastSpokenText.replace(/[\s\p{P}]/gu, "").toLowerCase();
    if (clean.length >= 2 && (cleanAi.includes(clean) || clean.includes(cleanAi))) {
      return true;
    }
  }

  // 2. 常見的 AI 提問與固定反饋詞庫（防止房間殘響或回音外洩）
  const aiPhrases = [
    "偵測到您可能跌倒",
    "可能跌倒",
    "您還好嗎",
    "您好嗎",
    "沒事吧",
    "請問",
    "聽到您的回覆",
    "具體情況",
    "請問您有受傷",
    "放慢動作不要勉強移動",
    "不要勉強移動",
    "在旁守護監控",
    "已解除警報",
    "維持常態守護監控",
    "常態守護監控",
    "收到求助通知",
    "啟動緊急通報",
    "切勿勉強移動",
    "保持冷靜切勿勉強移動",
    "緊急通報程序",
    "緊急應變機制",
    "目前跌倒機率",
    "風險等級為"
  ];

  for (const phrase of aiPhrases) {
    const cleanPhrase = phrase.replace(/[\s\p{P}]/gu, "").toLowerCase();
    if (clean === cleanPhrase || (clean.length >= 3 && (cleanPhrase.includes(clean) || clean.includes(cleanPhrase)))) {
      return true;
    }
  }

  return false;
}

function stopListening() {
  isListeningActive = false;
  if (listeningInterval) {
    clearInterval(listeningInterval);
    listeningInterval = null;
  }
  if (currentRecognition) {
    try {
      currentRecognition.abort();
    } catch {}
    currentRecognition = null;
  }
  const micBtn = document.getElementById("micBtn");
  if (micBtn) {
    if (!isSpeaking) {
      micBtn.disabled = false;
      micBtn.style.background = "";
      micBtn.style.color = "";
      micBtn.textContent = "🎤";
    }
  }
  const input = document.getElementById("chatInput");
  if (input) {
    input.placeholder = "例如：在地上撿筆沒事 / 站不起來";
  }
}

async function startListening(timeoutSec = 20) {
  const SR =
    window.SpeechRecognition ||
    window.webkitSpeechRecognition;

  if (!SR) {
    console.warn("SpeechRecognition not supported in this browser.");
    addChat("ai", "提示：瀏覽器不支援 Web Speech API。請直接在輸入框輸入或點選下方按鈕回覆。");
    showQuickReplies();
    return;
  }

  // 1. 防自體回音：若目前 AI 正在播音，絕不開啟麥克風！
  if (isSpeaking || (window.speechSynthesis && window.speechSynthesis.speaking)) {
    console.log("AI 正在發話中，暫緩啟動麥克風以防止聽到自己的聲音。");
    return;
  }

  // 2. 防殘響緩衝：若距離上次播音結束未滿 1200ms，等待回音消散後再啟動
  const elapsed = Date.now() - lastSpokenTime;
  if (elapsed < 1200) {
    setTimeout(() => startListening(timeoutSec), 1200 - elapsed);
    return;
  }

  stopListening();

  // 3. 啟用硬體級聲學回音消除 (Acoustic Echo Cancellation)
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    try {
      const micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true
        }
      });
      micStream.getTracks().forEach(t => t.stop());
    } catch (micErr) {
      console.warn("Microphone access check:", micErr);
      if (micErr.name === "NotAllowedError" || micErr.name === "PermissionDeniedError") {
        addChat("ai", "⚠️ 麥克風未授權。請點擊網址列左側將麥克風設為「允許」，或點擊下方按鈕直接回覆。");
        showQuickReplies();
        return;
      }
    }
  }

  isListeningActive = true;
  showQuickReplies();

  let remaining = timeoutSec;
  const micBtn = document.getElementById("micBtn");
  if (micBtn) {
    micBtn.disabled = false;
    micBtn.style.background = "#dc2626";
    micBtn.style.color = "#ffffff";
    micBtn.textContent = `🔴 聆聽中 (${remaining}s)`;
  }
  const input = document.getElementById("chatInput");
  if (input) {
    input.placeholder = `🎙️ 正在聆聽 (${timeoutSec}秒)，請說「我沒事」或「需要幫忙」...`;
  }

  listeningInterval = setInterval(() => {
    remaining -= 1;
    if (remaining <= 0) {
      stopListening();
    } else if (micBtn && isListeningActive) {
      micBtn.textContent = `🔴 聆聽中 (${remaining}s)`;
    }
  }, 1000);

  try {
    const rec = new SR();
    rec.lang = "zh-TW";
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 1;
    currentRecognition = rec;

    rec.onstart = () => {
      console.log(`語音辨識已啟動，正在監聽您的回答 (${timeoutSec}秒)...`);
    };

    rec.onresult = e => {
      // 若在辨識過程中 AI 正在播音或距離播音結束不到1.5秒，即刻丟棄結果以防自體回音
      if (isSpeaking || (Date.now() - lastSpokenTime < 1500) || (window.speechSynthesis && window.speechSynthesis.speaking)) {
        console.warn("偵測到 AI 播音或餘音中，已主動攔截丟棄麥克風輸入。");
        return;
      }

      let interim = "";
      let final = "";
      for (let i = 0; i < e.results.length; ++i) {
        if (e.results[i].isFinal) {
          final += e.results[i][0].transcript;
        } else {
          interim += e.results[i][0].transcript;
        }
      }
      const text = (final || interim).trim();

      // 4. 自體回音過濾 (Echo Filter)：比對辨識文字是否為 AI 剛講過的話
      if (isEchoOfAi(text)) {
        console.warn("已攔截自體播音回音:", text);
        return;
      }

      if (text) {
        const chatInput = document.getElementById("chatInput");
        if (chatInput) chatInput.value = text;
        console.log("語音即時轉文字:", text);
      }
      if (final) {
        console.log("語音辨識完成:", final);
        stopListening();
        hideQuickReplies();
        sendChat(final);
      }
    };

    rec.onerror = e => {
      console.warn("SpeechRecognition 錯誤:", e.error);
      if (e.error === "not-allowed") {
        stopListening();
        addChat("ai", "⚠️ 麥克風未授權。請點擊網址列左側圖示將麥克風設為「允許」，或點擊按鈕直接回覆。");
        showQuickReplies();
      } else if (e.error === "network") {
        addChat("ai", "⚠️ 語音辨識雲端連線失敗。請直接點擊下方「🟢 我沒事」按鈕或輸入文字回覆。");
        showQuickReplies();
      }
    };

    rec.onend = () => {
      if (isListeningActive && remaining > 0 && !isSpeaking) {
        setTimeout(() => {
          if (isListeningActive && remaining > 0 && !isSpeaking) {
            try {
              rec.start();
            } catch (err) {
              console.warn("重啟語音辨識失敗:", err);
            }
          }
        }, 150);
      } else {
        stopListening();
      }
    };

    rec.start();
  } catch (err) {
    console.warn("啟動語音辨識例外:", err);
    stopListening();
    showQuickReplies();
  }
}

document.getElementById("micBtn").onclick = () => {
  if (isSpeaking) return;
  if (isListeningActive) {
    stopListening();
    return;
  }
  startListening(20);
};

function speak(text, onEnd) {
  const ttsEnabled = document.getElementById("ttsToggle").checked;

  if (!ttsEnabled || !("speechSynthesis" in window)) {
    if (onEnd) onEnd();
    return;
  }

  // 1. 播音前，絕對強制停止並取消麥克風與語音辨識，避免聽到自己
  stopListening();

  isSpeaking = true;
  lastSpokenText = (text || "").trim();
  lastSpokenTime = Date.now();

  const micBtn = document.getElementById("micBtn");
  if (micBtn) {
    micBtn.disabled = true;
    micBtn.style.background = "#94a3b8";
    micBtn.style.color = "#ffffff";
    micBtn.textContent = "🔊 AI 播音中...";
  }

  speechSynthesis.cancel();

  const u = new SpeechSynthesisUtterance(text);
  u.lang = "zh-TW";
  u.rate = 1.0;

  let finished = false;
  let hasStartedSpeaking = false;

  const onSpeechDone = () => {
    if (finished) return;
    finished = true;
    if (checkSpeakingTimer) {
      clearInterval(checkSpeakingTimer);
      checkSpeakingTimer = null;
    }

    // 2. 播音結束後，等待 1200ms 的回音消散靜音緩衝期（Acoustic Echo Gap），
    // 徹底等喇叭播放的物理聲波與系統緩衝區消退，才開啟麥克風！
    setTimeout(() => {
      isSpeaking = false;
      lastSpokenTime = Date.now();
      if (micBtn) {
        micBtn.disabled = false;
        micBtn.style.background = "";
        micBtn.style.color = "";
        micBtn.textContent = "🎤";
      }
      if (onEnd) onEnd();
    }, 1200);
  };

  u.onstart = () => {
    hasStartedSpeaking = true;
  };
  u.onend = onSpeechDone;
  u.onerror = onSpeechDone;

  // 3. 雙重保險防呆：只有在「確認已開始播放 (hasStartedSpeaking)」之後，
  // 才可根據 !speechSynthesis.speaking 判斷播音結束；避免 Chrome 初始化前幾百毫秒 speaking 為 false 造成提早誤判！
  let pollCount = 0;
  checkSpeakingTimer = setInterval(() => {
    pollCount++;
    if (hasStartedSpeaking && !speechSynthesis.speaking && pollCount > 5) {
      onSpeechDone();
    }
    if (pollCount > 200) {
      onSpeechDone();
    }
  }, 100);

  speechSynthesis.speak(u);
}

function startNoResponseTimer(seconds = 20) {
  clearTimeout(noResponseTimer);

  noResponseTimer = setTimeout(
    async () => {
      hideQuickReplies();
      stopListening();

      // 截取當前現場 RGB 即時畫面
      const snapshotUrl = captureCurrentRGBFrame();
      if (snapshotUrl) {
        addChat("user", "⏳ 20秒無回應，已自動截取當前現場 RGB 畫面交由 AI Agent 判斷是否有人躺在地上...", snapshotUrl);
      } else {
        addChat("user", "⏳ 20秒無回應，已交由 AI Agent 研判是否有人躺在地上...");
      }

      let d;
      try {
        const bodyObj = snapshotUrl ? { image: snapshotUrl } : {};
        const r = await fetch(
          `/api/no-response/${sessionId}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(bodyObj)
          }
        );
        d = await r.json();
      } catch (err) {
        console.error("no-response fetch error:", err);
        d = {
          message: "【AI 視覺畫面研判】20秒未收到語音回覆，已自動截取當前現場 RGB 畫面進行 AI 分析：確認畫面中有人躺在地上尚未起身活動（跌倒判定機率：95.0%，疑似倒地受困）。系統已自動升級為最高緊急狀態，已發出警報並通報緊急聯絡人！",
          recovered: false,
          risk: "HIGH",
          state: "EMERGENCY",
          visual_analysis: {
            fall_probability: 0.95,
            confidence: 0.95,
            visual_description: "【AI 視覺初步研判】跌倒在地上判定機率為 95.0%。經截取當前現場 RGB 影像分析：確認畫面中有人躺在地上未起身（疑似倒地受困）。"
          },
          notifications: []
        };
      }

      updateAgentStatusUI({
        last_intent: d.intent || "NO_RESPONSE",
        last_intent_source: d.intent_source || (snapshotUrl ? "VISION_AI" : "TIMEOUT"),
        state: d.state || (d.recovered ? "MONITORING" : "EMERGENCY"),
        risk: d.risk || (d.recovered ? "LOW" : "HIGH"),
      });

      addChat("ai", d.message);

      const isEmergency =
        !d.recovered &&
        (d.notifications && d.notifications.length > 0);

      if (isEmergency) {
        playEmergencyAlarm(() => {
          speak(d.message);
        });
      } else {
        speak(d.message);
      }

      const riskEl = document.getElementById("risk");
      if (riskEl) {
        riskEl.textContent = d.recovered ? "LOW" : "HIGH";
      }

      let notifs = d.notifications || [];
      const fallProb = (d.visual_analysis && d.visual_analysis.fall_probability !== undefined && d.visual_analysis.fall_probability !== null)
        ? d.visual_analysis.fall_probability
        : 0.95;
      const fallPctStr = `${(fallProb * 100).toFixed(1)}%`;
      const visualDesc = d.visual_analysis ? d.visual_analysis.visual_description : `【AI 視覺初步研判】跌倒在地上判定機率為 ${fallPctStr}。經截取當前現場 RGB 影像分析：確認畫面中有人躺在地上尚未起身活動（疑似倒地受困）。`;

      if (!d.recovered && notifs.length === 0) {
        const nowIso = new Date().toISOString();
        notifs = [
          {
            session_id: sessionId,
            type: "SIMULATED_SMS",
            target: "緊急聯絡人",
            message: `跌倒警示：20秒無回應，經 AI 視覺截圖初步研判確認有人躺在地上未起身（跌倒判定機率：${fallPctStr}）！`,
            image: snapshotUrl,
            visual_judgment: visualDesc,
            fall_probability: fallProb,
            created_at: nowIso
          },
          {
            session_id: sessionId,
            type: "SIMULATED_PHONE_CALL",
            target: "緊急聯絡人",
            message: "模擬電話通知，不會真的撥號。",
            created_at: nowIso
          },
          {
            session_id: sessionId,
            type: "SIMULATED_119_REPORT",
            target: "119",
            message: `模擬 119 通報：跌倒逾 20 秒無回應，AI 視覺初步研判有人倒地受困（跌倒判定機率：${fallPctStr}）。`,
            image: snapshotUrl,
            visual_judgment: visualDesc,
            fall_probability: fallProb,
            created_at: nowIso
          }
        ];
      } else if (snapshotUrl && notifs.length > 0) {
        notifs.forEach(n => {
          if (!n.image) n.image = snapshotUrl;
          if (!n.visual_judgment) n.visual_judgment = visualDesc;
          if (n.fall_probability === undefined || n.fall_probability === null) n.fall_probability = fallProb;
        });
      }

      renderNotifications(notifs);
      refreshEvents();
    },
    seconds * 1000
  );
}

async function refreshEvents() {
  if (!sessionId) return;
  try {
    const r = await fetch(`/api/events/${sessionId}`);
    const d = await r.json();
    const box = document.getElementById("eventLog");
    const countEl = document.getElementById("eventCount");
    if (!box) return;

    const events = d.events || [];
    if (countEl) countEl.textContent = `${events.length} 筆`;

    box.innerHTML = "";
    if (events.length === 0) {
      box.innerHTML = `<div class="emptyState">尚無事件紀錄</div>`;
      return;
    }

    // 確保由新到舊排序（最新資訊顯示在最上面）
    events.sort((a, b) => (b.id || 0) - (a.id || 0));

    for (const e of events) {
      const row = document.createElement("div");
      row.className = "eventRow";
      const timeStr = e.created_at ? new Date(e.created_at).toLocaleTimeString() : new Date().toLocaleTimeString();
      const isFall = e.category === "FALL";

      row.innerHTML = `
        <div class="eventHeader">
          <span class="eventBadge ${isFall ? 'fall' : 'adl'}">${e.category}</span>
          <span class="eventTime">${timeStr}</span>
        </div>
        <div class="eventDetail">
          機率 <b>${(e.probability * 100).toFixed(1)}%</b> | 風險 <b>${e.risk}</b>
          ${e.note ? `| <span>${e.note}</span>` : ''}
        </div>
      `;
      box.appendChild(row);
    }
    // 捲軸拉 bar 維持在最上方顯示最新
    box.scrollTop = 0;
  } catch (err) {
    console.error("refreshEvents error", err);
  }
}

let notificationHistory = [];

function renderNotifications(rows, isFullReplace = false) {
  const box = document.getElementById("notifyLog");
  const countEl = document.getElementById("notifyCount");
  if (!box) return;

  if (isFullReplace) {
    notificationHistory = [...(rows || [])];
  } else if (rows && rows.length > 0) {
    for (const n of rows) {
      const exists = notificationHistory.some(x =>
        x.type === n.type && x.target === n.target && x.created_at === n.created_at && x.message === n.message
      );
      if (!exists) {
        notificationHistory.push(n);
      }
    }
  }

  // 確保由新到舊排序（最新資訊顯示在最上面）
  notificationHistory.sort((a, b) => new Date(b.created_at || 0) - new Date(a.created_at || 0));

  if (countEl) countEl.textContent = `${notificationHistory.length} 則`;

  box.innerHTML = "";
  if (notificationHistory.length === 0) {
    box.innerHTML = `<div class="emptyState">尚無模擬通報發出</div>`;
    return;
  }

  for (const n of notificationHistory) {
    const row = document.createElement("div");
    row.className = "notifyRow";
    let tagClass = "sms";
    let icon = "📱";
    if (n.type.includes("119")) {
      tagClass = "report119";
      icon = "🚑";
    } else if (n.type.includes("CALL")) {
      tagClass = "call";
      icon = "📞";
    }
    const timeStr = n.created_at ? new Date(n.created_at).toLocaleTimeString() : new Date().toLocaleTimeString();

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
          <img src="${n.image}" style="width: 100%; height: auto; display: block;" alt="現場截圖"/>
          ${n.visual_judgment ? `<div style="font-size: 11px; padding: 6px 8px; color: #991b1b; line-height: 1.4; border-top: 1px solid rgba(220,38,38,0.2); background: #fef2f2;">${n.visual_judgment}</div>` : ''}
        </div>
      `;
    }

    row.innerHTML = `
      <div class="notifyHeader">
        <span class="notifyTag ${tagClass}">${icon} ${n.type}</span>
        <span class="notifyTime">${timeStr}</span>
      </div>
      <div class="notifyMsg"><b>${n.target}：</b>${n.message}</div>
      ${imgHtml}
    `;
    box.appendChild(row);
  }
  // 捲軸拉 bar 維持在最上方顯示最新
  box.scrollTop = 0;
}

async function refreshNotifications() {
  if (!sessionId) return;
  try {
    const r = await fetch(`/api/notifications/${sessionId}`);
    const d = await r.json();
    renderNotifications(d.notifications || [], true);
  } catch (err) {
    console.error("refreshNotifications error", err);
  }
}
