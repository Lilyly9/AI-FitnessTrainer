import { loadStudent, predictStudent } from "./student.js";

const $ = (id) => document.getElementById(id);
const video = $("webcam"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const chart = $("angleChart"), chartCtx = chart.getContext("2d");
const startButton = $("startButton"), resetButton = $("resetButton"), exerciseSelect = $("exercise");
const state = { stream: null, landmarker: null, running: false, lastVideoTime: -1,
  reps: 0, phase: "up", history: [], values: { knee: 180, elbow: 180 }, lastRepAt: 0,
  studentModel: null, studentFrames: [], studentFrameSkip: 0, studentVotes: [] };

const exerciseNames = { squat: "深蹲", curl: "二头弯举", pushup: "俯卧撑", lunge: "弓步蹲" };
const modelExerciseNames = {
  squats: "深蹲", pushups: "俯卧撑", dumbbell_shoulder_press: "哑铃肩推",
  lunges: "弓步蹲", dumbbell_rows: "哑铃划船", situps: "仰卧起坐",
  tricep_extensions: "肱三头肌伸展", bicep_curls: "二头弯举",
  lateral_shoulder_raises: "侧平举", jumping_jacks: "开合跳",
};
let FilesetResolver, PoseLandmarker, DrawingUtils, connections;

function angle(a, b, c) {
  if (!a || !b || !c) return null;
  const ba = [a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0)];
  const bc = [c.x - b.x, c.y - b.y, (c.z || 0) - (b.z || 0)];
  const dot = ba.reduce((sum, x, i) => sum + x * bc[i], 0);
  const mag = Math.hypot(...ba) * Math.hypot(...bc);
  return mag ? Math.acos(Math.max(-1, Math.min(1, dot / mag))) * 180 / Math.PI : null;
}

function jointAngles(points) {
  const pair = (indices) => indices.map((idx) => points[idx]);
  const knees = [angle(...pair([23, 25, 27])), angle(...pair([24, 26, 28]))].filter(Number.isFinite);
  const elbows = [angle(...pair([11, 13, 15])), angle(...pair([12, 14, 16]))].filter(Number.isFinite);
  const mid = (a, b) => ({ x: (points[a].x + points[b].x) / 2, y: (points[a].y + points[b].y) / 2 });
  const shoulder = mid(11, 12), ankle = mid(27, 28);
  const torsoTilt = Math.atan2(Math.abs(shoulder.x - ankle.x), Math.abs(shoulder.y - ankle.y)) * 180 / Math.PI;
  return {
    knee: knees.length ? knees.reduce((a, b) => a + b, 0) / knees.length : 180,
    elbow: elbows.length ? elbows.reduce((a, b) => a + b, 0) / elbows.length : 180,
    torsoTilt,
  };
}

function detectedExercise() {
  const requested = exerciseSelect.value;
  if (requested !== "auto") return requested;
  const recent = state.history.slice(-100);
  if (recent.length < 24) return null;
  const range = (key) => Math.max(...recent.map((v) => v[key])) - Math.min(...recent.map((v) => v[key]));
  const kneeRange = range("knee"), elbowRange = range("elbow");
  if (kneeRange > 36 && Math.min(...recent.map((v) => v.knee)) < 145) return "squat";
  if (elbowRange > 38 && recent.reduce((sum, v) => sum + v.torsoTilt, 0) / recent.length > 48) return "pushup";
  if (elbowRange > 42) return "curl";
  return null;
}

function thresholds(exercise) {
  switch (exercise) {
    case "curl": return { low: 75, high: 145, angle: "elbow" };
    case "pushup": return { low: 95, high: 155, angle: "elbow" };
    case "lunge": return { low: 105, high: 158, angle: "knee" };
    default: return { low: 105, high: 158, angle: "knee" };
  }
}

function updateCounter(values, exercise) {
  const t = thresholds(exercise), current = values[t.angle], now = performance.now();
  if (current < t.low && state.phase === "up") state.phase = "down";
  if (current > t.high && state.phase === "down") {
    if (now - state.lastRepAt > 650) {
      state.reps += 1;
      state.lastRepAt = now;
      $("repCount").textContent = String(state.reps).padStart(2, "0");
      $("trackingPill").textContent = "动作完成";
      window.setTimeout(() => { if (state.running) $("trackingPill").textContent = "追踪中"; }, 800);
    }
    state.phase = "up";
  }
  const range = Math.max(0, Math.min(100, ((t.high - current) / (t.high - t.low)) * 100));
  $("rangeBar").style.width = `${range}%`;
  $("rangeText").textContent = current < t.low ? "动作到位" : current > t.high ? "准备动作" : "动作进行中";
}

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
  }
}

function drawPose(points) {
  resizeCanvas();
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.save();
  ctx.scale(-1, 1);
  ctx.translate(-w, 0);
  ctx.scale(w, h);
  const draw = new DrawingUtils(ctx);
  draw.drawConnectors(points, connections, { color: "#c8f36c", lineWidth: 3 });
  draw.drawLandmarks(points, { color: "#f2f6ed", fillColor: "#79e0bc", lineWidth: 1, radius: 0.005 });
  ctx.restore();
}

function drawChart() {
  const rect = chart.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  chart.width = Math.round(rect.width * dpr); chart.height = Math.round(rect.height * dpr);
  const w = chart.width, h = chart.height;
  chartCtx.clearRect(0, 0, w, h);
  const pad = 10 * dpr, history = state.history.slice(-160);
  chartCtx.strokeStyle = "#ffffff16"; chartCtx.lineWidth = 1;
  for (let i = 0; i < 4; i++) { const y = pad + (h - 2 * pad) * i / 3; chartCtx.beginPath(); chartCtx.moveTo(pad, y); chartCtx.lineTo(w - pad, y); chartCtx.stroke(); }
  const series = [["knee", "#c8f36c"], ["elbow", "#79e0bc"]];
  for (const [key, color] of series) {
    chartCtx.strokeStyle = color; chartCtx.lineWidth = 2 * dpr; chartCtx.beginPath();
    history.forEach((point, index) => {
      const x = pad + (w - 2 * pad) * index / Math.max(1, history.length - 1);
      const y = pad + (h - 2 * pad) * (1 - Math.max(0, Math.min(180, point[key])) / 180);
      index ? chartCtx.lineTo(x, y) : chartCtx.moveTo(x, y);
    });
    chartCtx.stroke();
  }
}

function showAngles(values) {
  state.values = values;
  state.history.push(values);
  if (state.history.length > 240) state.history.shift();
  $("kneeAngle").textContent = `${Math.round(values.knee)}°`;
  $("elbowAngle").textContent = `${Math.round(values.elbow)}°`;
  const exercise = detectedExercise();
  $("repLabel").textContent = exercise ? exerciseNames[exercise] : "等待识别";
  if (exercise) updateCounter(values, exercise);
  else { $("rangeBar").style.width = "0%"; $("rangeText").textContent = "等待有效动作"; state.phase = "up"; }
  drawChart();
}

function modelPose(points) {
  const mid = (a, b) => ({ x: (points[a].x + points[b].x) / 2, y: (points[a].y + points[b].y) / 2 });
  const joints = [points[0], mid(11, 12), points[12], points[14], points[16],
    points[11], points[13], points[15], points[24]];
  return joints.flatMap((point) => [point.x, point.y]);
}

function updateStudent(points) {
  state.studentFrames.push(modelPose(points));
  if (state.studentFrames.length > 64) state.studentFrames.shift();
  state.studentFrameSkip = (state.studentFrameSkip + 1) % 6;
  if (state.studentFrames.length < 64 || state.studentFrameSkip) return;
  const prediction = predictStudent(state.studentModel, state.studentFrames);
  if (!prediction) return;
  state.studentVotes.push(prediction);
  if (state.studentVotes.length > 9) state.studentVotes.shift();
  const counts = new Map();
  for (const vote of state.studentVotes) counts.set(vote.index, (counts.get(vote.index) || 0) + 1);
  const winner = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0];
  const label = state.studentModel.classes[winner];
  const confidence = state.studentVotes.filter((vote) => vote.index === winner)
    .reduce((sum, vote) => sum + vote.confidence, 0) / counts.get(winner);
  $("studentPrediction").textContent = modelExerciseNames[label] || label;
  $("studentConfidence").textContent = `视觉学生 · ${Math.round(confidence * 100)}% · 平滑投票`;
}

function renderLoop() {
  if (!state.running) return;
  if (video.readyState >= 2 && video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = video.currentTime;
    const result = state.landmarker.detectForVideo(video, performance.now());
    if (result.landmarks?.length) {
      $("placeholder").hidden = true;
      drawPose(result.landmarks[0]);
      updateStudent(result.landmarks[0]);
      showAngles(jointAngles(result.landmarks[0]));
      $("cameraTagText").textContent = "姿态已锁定";
      $("trackingPill").textContent = "追踪中";
      $("trackingPill").classList.add("active");
    } else {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      $("cameraTagText").textContent = "未检测到人体";
      $("trackingPill").textContent = "寻找人体";
    }
  }
  requestAnimationFrame(renderLoop);
}

async function start() {
  startButton.disabled = true;
  startButton.textContent = "正在加载姿态模型…";
  $("cameraHelp").textContent = "正在加载本地姿态引擎与模型。";
  try {
    ({ FilesetResolver, PoseLandmarker, DrawingUtils } = await import(
      "./vendor/mediapipe/vision_bundle.mjs"));
    state.studentModel = await loadStudent();
    connections = PoseLandmarker.POSE_CONNECTIONS;
    const vision = await FilesetResolver.forVisionTasks("./vendor/mediapipe/wasm");
    state.landmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "./models/pose_landmarker_lite.task", delegate: "CPU" },
      runningMode: "VIDEO", numPoses: 1, minPoseDetectionConfidence: 0.55,
      minPosePresenceConfidence: 0.55, minTrackingConfidence: 0.55,
    });
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    video.srcObject = state.stream;
    await video.play();
    state.running = true;
    startButton.textContent = "停止摄像头";
    startButton.disabled = false;
    startButton.dataset.running = "true";
    resetButton.disabled = false;
    $("sessionText").textContent = "姿态追踪已启动";
    document.querySelector(".session-status .status-dot").classList.add("active");
    $("cameraHelp").textContent = "画面仅在本机浏览器处理，不会上传。";
    renderLoop();
  } catch (error) {
    startButton.disabled = false;
    startButton.textContent = "启动摄像头";
    const message = error.name === "NotAllowedError" ? "请允许浏览器访问摄像头后重试。" :
      error.name === "NotFoundError" ? "没有找到可用摄像头。" : `启动失败：${error.message}`;
    $("cameraHelp").textContent = message;
    $("sessionText").textContent = "需要检查摄像头或网络";
  }
}

function stop() {
  state.running = false;
  state.stream?.getTracks().forEach((track) => track.stop());
  state.stream = null; video.srcObject = null;
  state.studentFrames = []; state.studentVotes = [];
  $("studentPrediction").textContent = "等待姿态";
  $("studentConfidence").textContent = "视觉学生待机";
  state.landmarker?.close(); state.landmarker = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("placeholder").hidden = false;
  $("cameraTagText").textContent = "等待相机";
  $("trackingPill").textContent = "待机";
  $("trackingPill").classList.remove("active");
  $("sessionText").textContent = "摄像头未启动";
  document.querySelector(".session-status .status-dot").classList.remove("active");
  startButton.textContent = "启动摄像头";
  startButton.dataset.running = "false";
  resetButton.disabled = true;
}

function reset() {
  state.reps = 0; state.phase = "up"; state.lastRepAt = 0; state.history = [];
  state.studentFrames = []; state.studentVotes = [];
  $("studentPrediction").textContent = "等待姿态";
  $("studentConfidence").textContent = "视觉学生等待新窗口";
  $("repCount").textContent = "00"; $("rangeBar").style.width = "0%";
  $("rangeText").textContent = "等待动作"; drawChart();
}

startButton.addEventListener("click", () => startButton.dataset.running === "true" ? stop() : start());
resetButton.addEventListener("click", reset);
exerciseSelect.addEventListener("change", () => { state.phase = "up"; $("repLabel").textContent = exerciseSelect.value === "auto" ? "等待识别" : exerciseNames[exerciseSelect.value]; });
window.addEventListener("resize", drawChart);

fetch("./metrics.json").then((response) => response.ok ? response.json() : null).then((data) => {
  if (!data?.models) return;
  $("teacherAccuracy").innerHTML = `${(data.models.imu_pose_teacher.accuracy * 100).toFixed(1)}<span>%</span>`;
  $("studentAccuracy").textContent = `${(data.models.pose_student_distilled.accuracy * 100).toFixed(1)}%`;
  $("poseBaselineAccuracy").textContent = `${(data.models.pose_student_supervised.accuracy * 100).toFixed(1)}%`;
  const gain = (data.models.pose_student_distilled.accuracy - data.models.pose_student_supervised.accuracy) * 100;
  $("studentGain").textContent = `蒸馏增益：${gain >= 0 ? "+" : ""}${gain.toFixed(1)} 个百分点（同架构）`;
  $("summaryBaseline").textContent = `姿态摘要 MLP ${(data.models.pose_summary_supervised.accuracy * 100).toFixed(1)}%`;
  $("datasetCounts").textContent = `${data.train_bouts} 条训练 / ${data.test_bouts} 条留出测试`;
  $("datasetSessions").textContent = `${data.train_sessions.join(", ")} 训练 / ${data.test_sessions.join(", ")} 留出`;
  $("sessionScores").textContent = `分 session 学生准确率：${Object.entries(data.per_test_session)
    .map(([session, result]) => `${session} ${(result.models.pose_student_distilled.accuracy * 100).toFixed(1)}%`)
    .join(" · ")}`;
}).catch(() => {});
drawChart();
