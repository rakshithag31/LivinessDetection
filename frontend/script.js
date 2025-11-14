// frontend/script.js
// Uses face-api.js to detect landmarks and simple heuristics for actions.

const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const instructionEl = document.getElementById('instruction');
const progressEl = document.getElementById('progress');
const resultEl = document.getElementById('result');
const logArea = document.getElementById('logArea');
const startBtn = document.getElementById('startBtn');
const resetBtn = document.getElementById('resetBtn');

let canvas, ctx;
let running = false;
let modelsLoaded = false;

const ACTIONS = ['turn_left','turn_right','look_up','look_down','blink'];
let sequence = [];
let performed = [];
let currentAction = null;
let actionStartTime = 0;
const ACTION_TIMEOUT = 7000; // ms
const POLL_INTERVAL = 100; // ms

// thresholds (tweak for your camera)
const HEAD_X_THRESHOLD = 0.06; // fraction of face width
const HEAD_Y_THRESHOLD = 0.06;
const BLINK_EAR_THRESHOLD = 0.22; // eye aspect ratio threshold
const BLINK_CONSEC_FRAMES = 2;

// utility: log
function log(msg) {
  logArea.textContent = `${new Date().toLocaleTimeString()} - ${msg}\n` + logArea.textContent;
}

// eye aspect ratio helper using landmarks
function eyeAspectRatio(eyePoints) {
  // points: array of {x,y}, 6 points for one eye
  // formula: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
  function dist(a,b){ return Math.hypot(a.x-b.x, a.y-b.y); }
  const A = dist(eyePoints[1], eyePoints[5]);
  const B = dist(eyePoints[2], eyePoints[4]);
  const C = dist(eyePoints[0], eyePoints[3]);
  if (C === 0) return 1.0;
  return (A + B) / (2.0 * C);
}

// convert relative point to absolute on video dims
function relToAbs(point, dims) {
  return { x: point.x * dims.width, y: point.y * dims.height };
}

// prepare sequence randomly
function prepareSequence() {
  // shuffle copy of ACTIONS
  const arr = [...ACTIONS];
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  // choose first 4 actions to keep test short
  sequence = arr.slice(0, 4);
  log(`Sequence prepared: ${sequence.join(', ')}`);
}

// start video
async function startVideo() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert('No getUserMedia support in this browser.');
    throw new Error('No camera');
  }
  const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
  video.srcObject = stream;
  return new Promise((resolve) => {
    video.onloadedmetadata = () => {
      video.play();
      resolve();
    };
  });
}

// load face-api models
async function loadModels() {
  // Check if faceapi is available
  if (typeof faceapi === 'undefined') {
    throw new Error('faceapi is not defined - library not loaded');
  }
  
  // small models for speed
  const MODEL_URL = 'https://cdn.jsdelivr.net/npm/face-api.js/models';
  instructionEl.textContent = 'Loading models…';
  await Promise.all([
    faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
    faceapi.nets.faceLandmark68TinyNet.loadFromUri(MODEL_URL),
    faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL).catch(()=>{}),
  ]);
  modelsLoaded = true;
  instructionEl.textContent = 'Models loaded. Click "Start Test".';
  log('Models loaded successfully');
}

async function init() {
  canvas = overlay;
  ctx = canvas.getContext('2d');
  await loadModels();
  await startVideo();
  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);
  runLoop();
}

function resizeCanvas() {
  const rect = video.getBoundingClientRect();
  canvas.width = rect.width;
  canvas.height = rect.height;
}

// main loop for drawing and detection (runs even when not testing)
async function runLoop() {
  setInterval(async () => {
    if (video.readyState < 2 || typeof faceapi === 'undefined') return;
    const dims = { width: video.videoWidth, height: video.videoHeight };
    canvas.width = dims.width;
    canvas.height = dims.height;
    const detection = await faceapi.detectSingleFace(video, new faceapi.TinyFaceDetectorOptions()).withFaceLandmarks(true);
    ctx.clearRect(0,0,canvas.width,canvas.height);
    if (detection) {
      const resized = faceapi.resizeResults(detection, { width: canvas.width, height: canvas.height });
      faceapi.draw.drawDetections(canvas, resized);
      // draw landmarks
      faceapi.draw.drawFaceLandmarks(canvas, resized);
      if (running) {
        analyzeFrame(resized);
      }
    } else {
      if (running) {
        progressEl.textContent = 'No face detected';
      }
    }
  }, POLL_INTERVAL);
}

// analyze a single detection for active action
let blinkFrames = 0;
function analyzeFrame(detection) {
  const dims = { width: canvas.width, height: canvas.height };
  const landmarks = detection.landmarks;
  const nose = landmarks.getNose(); // array of points
  const noseTip = nose[3]; // approx tip
  const leftEye = landmarks.getLeftEye(); // 6 points
  const rightEye = landmarks.getRightEye();

  // compute bounding box extremes for relative size
  const leftMost = Math.min(...landmarks.positions.map(p => p.x));
  const rightMost = Math.max(...landmarks.positions.map(p => p.x));
  const topMost = Math.min(...landmarks.positions.map(p => p.y));
  const bottomMost = Math.max(...landmarks.positions.map(p => p.y));
  const faceWidth = rightMost - leftMost;
  const faceHeight = bottomMost - topMost;

  // normalize nose relative to face center
  const faceCenterX = (leftMost + rightMost) / 2;
  const faceCenterY = (topMost + bottomMost) / 2;
  const noseRelX = (noseTip.x - faceCenterX) / (faceWidth || 1);
  const noseRelY = (noseTip.y - faceCenterY) / (faceHeight || 1);

  // blink detection (EAR average)
  const leftEAR = eyeAspectRatio(leftEye);
  const rightEAR = eyeAspectRatio(rightEye);
  const ear = (leftEAR + rightEAR) / 2;
  const isBlinking = ear < BLINK_EAR_THRESHOLD;
  if (isBlinking) blinkFrames++; else blinkFrames = 0;

  // check required action
  if (!currentAction) {
    if (sequence.length === performed.length) {
      // done
      finish(true);
      return;
    }
    currentAction = sequence[performed.length];
    actionStartTime = performance.now();
    instructionEl.textContent = `Please: ${prettyAction(currentAction)}`;
    progressEl.textContent = 'Waiting for action...';
    log(`Please perform: ${currentAction}`);
    return;
  }

  // timeout check
  if (performance.now() - actionStartTime > ACTION_TIMEOUT) {
    // fail this action
    log(`Timeout for action ${currentAction}`);
    progressEl.textContent = `Timeout waiting for ${prettyAction(currentAction)} — Failed`;
    // mark as failed and abort
    finish(false, `${currentAction} timeout`);
    return;
  }

  // heuristics for each action
  let detected = false;
  if (currentAction === 'turn_left') {
    // noseRelX < -threshold
    detected = noseRelX < -HEAD_X_THRESHOLD;
    if (detected) progressEl.textContent = 'Left turn detected';
  } else if (currentAction === 'turn_right') {
    detected = noseRelX > HEAD_X_THRESHOLD;
    if (detected) progressEl.textContent = 'Right turn detected';
  } else if (currentAction === 'look_up') {
    detected = noseRelY < -HEAD_Y_THRESHOLD;
    if (detected) progressEl.textContent = 'Up detected';
  } else if (currentAction === 'look_down') {
    detected = noseRelY > HEAD_Y_THRESHOLD;
    if (detected) progressEl.textContent = 'Down detected';
  } else if (currentAction === 'blink') {
    detected = blinkFrames >= BLINK_CONSEC_FRAMES;
    if (detected) progressEl.textContent = 'Blink detected';
  }

  if (detected) {
    performed.push(currentAction);
    log(`Action passed: ${currentAction}`);
    currentAction = null;
    // small delay before next
    setTimeout(()=> {
      // move to next in next loop tick
    }, 500);
  } else {
    // update progress with hints
    progressEl.textContent = `Try to ${prettyAction(currentAction)} — waiting... (ear ${ear.toFixed(2)})`;
  }
}

function prettyAction(act) {
  switch(act) {
    case 'turn_left': return 'Turn head LEFT';
    case 'turn_right': return 'Turn head RIGHT';
    case 'look_up': return 'Look UP';
    case 'look_down': return 'Look DOWN';
    case 'blink': return 'Blink once';
    default: return act;
  }
}

async function finish(success, notes=null) {
  running = false;
  if (success) {
    resultEl.classList.remove('hidden');
    resultEl.textContent = '✅ Liveness Confirmed';
    resultEl.style.color = 'green';
    instructionEl.textContent = 'Test complete.';
    log('Liveness confirmed — sending result to server');
  } else {
    resultEl.classList.remove('hidden');
    resultEl.textContent = '❌ Liveness Failed';
    resultEl.style.color = 'red';
    instructionEl.textContent = 'Test failed.';
    log('Liveness failed: ' + notes);
  }

  // send to backend
  const payload = {
    user_id: null,
    actions_required: sequence,
    actions_performed: performed,
    success,
    notes
  };

  try {
    const resp = await fetch('http://localhost:8000/verify', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(payload)
    });
    const data = await resp.json();
    log('Server response: ' + JSON.stringify(data));
  } catch (e) {
    log('Failed to send to server: ' + e.message);
  }
}

startBtn.addEventListener('click', async () => {
  if (!modelsLoaded) {
    alert('Models still loading or initialization not done. Please wait.');
    return;
  }
  prepareSequence();
  performed = [];
  currentAction = null;
  resultEl.classList.add('hidden');
  running = true;
  instructionEl.textContent = 'Follow the instructions';
});

resetBtn.addEventListener('click', () => {
  running = false;
  sequence = [];
  performed = [];
  currentAction = null;
  instructionEl.textContent = 'Reset. Click Start Test to begin.';
  progressEl.textContent = '';
  resultEl.classList.add('hidden');
  log('Reset test');
});

// initialize on load
window.addEventListener('load', async () => {
  try {
    // Wait a bit for face-api.js to load
    let attempts = 0;
    while (typeof faceapi === 'undefined' && attempts < 50) {
      await new Promise(resolve => setTimeout(resolve, 100));
      attempts++;
    }
    
    if (typeof faceapi === 'undefined') {
      throw new Error('faceapi library failed to load from CDN');
    }
    
    await init();
  } catch (e) {
    instructionEl.textContent = 'Error initializing: ' + e.message;
    log('Init error: ' + e.message);
  }
});
