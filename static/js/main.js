/* ============================================
   Face Sentiment Detector — Main JS
   ============================================ */

// ── Emotion config ──────────────────────────
const EMOTIONS = {
  happy:     { emoji: '😊', label: 'Happy',     color: '#4caf50' },
  surprised: { emoji: '😮', label: 'Surprised', color: '#8bc34a' },
  neutral:   { emoji: '😐', label: 'Neutral',   color: '#9e9e9e' },
  sad:       { emoji: '😢', label: 'Sad',       color: '#2196f3' },
  angry:     { emoji: '😠', label: 'Angry',     color: '#f44336' },
  fearful:   { emoji: '😨', label: 'Fearful',   color: '#9c27b0' },
  disgusted: { emoji: '🤢', label: 'Disgusted', color: '#795548' },
};

// ── State ───────────────────────────────────
const S = {
  mode: 'emotion',      // 'emotion' | 'voting'
  modeOverride: 'auto', // 'auto' | 'emotion' | 'voting'
  emotion: 'neutral',
  emotionOverride: null,
  expressions: {},
  handsUp: 0,           // live count: 0, 1, or 2
  handRaised: false,    // any hand raised?
  handTimer: null,
  handLowerTimer: null,
  faceDetected: false,
  running: false,
  frameCount: 0,
  fps: 0,
  fpsLast: 0,
};

const HAND_RAISE_DELAY = 1500; // ms before auto-switching to voting
const HAND_LOWER_DELAY = 3000; // ms after all hands lower → back to emotion

// ── DOM refs ────────────────────────────────
const video   = document.getElementById('video');
const overlay = document.getElementById('overlay');
const ctx     = overlay.getContext('2d');

// ── Init ────────────────────────────────────
async function init() {
  setStatus('Loading AI models…');
  buildConfBars();

  try {
    const LOCAL  = '/static/models';
    const REMOTE = 'https://raw.githubusercontent.com/justadudewhohacks/face-api.js/master/weights';
    const tryLoad = async (net, url) => {
      try { await net.loadFromUri(url); }
      catch { await net.loadFromUri(REMOTE); }
    };

    setStatus('Loading face detector…');
    await tryLoad(faceapi.nets.tinyFaceDetector, LOCAL);
    setStatus('Loading landmark model…');
    await tryLoad(faceapi.nets.faceLandmark68TinyNet, LOCAL);
    setStatus('Loading expression model…');
    await tryLoad(faceapi.nets.faceExpressionNet, LOCAL);

    setStatus('Requesting camera…');
    await startCamera();

    S.running = true;
    setStatus('Running');
  } catch (err) {
    setStatus('Error: ' + err.message);
    console.error(err);
  }
}

// ── Camera & detection loop ──────────────────
async function startCamera() {
  const hands = new Hands({
    locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}`,
  });
  hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 0,
    minDetectionConfidence: 0.65,
    minTrackingConfidence: 0.5,
  });
  hands.onResults(onHandResults);

  const cam = new Camera(video, {
    onFrame: async () => {
      S.frameCount++;
      await hands.send({ image: video });
      if (S.frameCount % 3 === 0 && S.running) await detectFace();

      const now = performance.now();
      if (S.fpsLast) {
        const inst = 1000 / (now - S.fpsLast);
        S.fps = Math.round(S.fps * 0.8 + inst * 0.2);
        document.getElementById('fps').textContent = S.fps;
      }
      S.fpsLast = now;
    },
    width: 640, height: 480,
  });
  await cam.start();
}

async function detectFace() {
  if (!video.videoWidth) return;
  try {
    const opts = new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.5 });
    const dets = await faceapi
      .detectAllFaces(video, opts)
      .withFaceLandmarks(true)
      .withFaceExpressions();

    const dw = video.clientWidth  || 480;
    const dh = video.clientHeight || 360;
    faceapi.matchDimensions(overlay, { width: dw, height: dh });
    const resized = faceapi.resizeResults(dets, { width: dw, height: dh });

    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (dets.length > 0) {
      S.faceDetected = true;
      drawDetectionBox(resized[0].detection.box);

      const expr = dets[0].expressions;
      S.expressions = { ...expr };
      const dom = dominant(expr);
      if (dom !== S.emotion) { S.emotion = dom; animateEmoji(); }
      setFaceStatus(true, dom);
    } else {
      S.faceDetected = false;
      setFaceStatus(false);
    }

    if (S.mode === 'emotion') updateEmotionDisplay();
  } catch (_) {}
}

function drawDetectionBox(box) {
  const { x, y, width: w, height: h } = box;
  ctx.save();
  ctx.strokeStyle = 'rgba(99,255,180,0.7)';
  ctx.lineWidth = 2;
  ctx.shadowColor = 'rgba(99,255,180,0.4)';
  ctx.shadowBlur = 8;
  const t = 12;
  [[x,y],[x+w,y],[x+w,y+h],[x,y+h]].forEach(([cx,cy], i) => {
    const [dx1,dy1,dx2,dy2] = [[t,0,0,t],[-t,0,0,t],[-t,0,0,-t],[t,0,0,-t]][i];
    ctx.beginPath();
    ctx.moveTo(cx,cy); ctx.lineTo(cx+dx1,cy+dy1);
    ctx.moveTo(cx,cy); ctx.lineTo(cx+dx2,cy+dy2);
    ctx.stroke();
  });
  ctx.restore();
}

function dominant(expr) {
  return Object.entries(expr).sort((a,b) => b[1]-a[1])[0][0];
}

// ── Hand detection ───────────────────────────
function onHandResults(results) {
  const lms = results.multiHandLandmarks || [];
  let count = 0;

  for (const lm of lms) {
    const wrist   = lm[0];
    const idxTip  = lm[8];
    const midTip  = lm[12];
    const ringTip = lm[16];
    // Raised: wrist in upper 60%, 2+ fingertips clearly above wrist
    if (wrist.y < 0.6) {
      const tipsUp = [idxTip, midTip, ringTip].filter(t => t.y < wrist.y - 0.05).length;
      if (tipsUp >= 2) count++;
    }
  }

  const anyRaised = count > 0;
  S.handsUp = count;

  // Update live vote display if already in voting mode
  if (S.mode === 'voting') updateVoteDisplay();

  // Update status bar
  document.getElementById('handSt').textContent =
    count === 0 ? 'Hand: —' : count === 1 ? 'Hand: ✋ 1 raised' : 'Hands: 🙌 2 raised';

  // Trigger mode auto-switch
  manageHandRaise(anyRaised);
}

function manageHandRaise(anyRaised) {
  const badge = document.getElementById('handBadge');
  const cdBar = document.getElementById('votingCd');

  if (anyRaised && !S.handRaised) {
    S.handRaised = true;
    badge.classList.add('show');

    if (S.modeOverride === 'auto' && S.mode !== 'voting') {
      let remaining = HAND_RAISE_DELAY / 1000;
      cdBar.textContent = `🗳️ Switching to voting in ${remaining.toFixed(1)}s…`;
      cdBar.classList.add('show');

      const tick = setInterval(() => {
        remaining -= 0.1;
        cdBar.textContent = `🗳️ Switching in ${remaining.toFixed(1)}s…`;
      }, 100);

      S.handTimer = setTimeout(() => {
        clearInterval(tick);
        cdBar.classList.remove('show');
        if (S.handRaised && S.modeOverride === 'auto') switchMode('voting');
      }, HAND_RAISE_DELAY);
    }
  } else if (!anyRaised && S.handRaised) {
    S.handRaised = false;
    badge.classList.remove('show');
    cdBar.classList.remove('show');
    if (S.handTimer)      { clearTimeout(S.handTimer);      S.handTimer = null; }
    if (S.handLowerTimer) { clearTimeout(S.handLowerTimer); S.handLowerTimer = null; }

    if (S.mode === 'voting' && S.modeOverride === 'auto') {
      S.handLowerTimer = setTimeout(() => {
        if (!S.handRaised && S.modeOverride === 'auto') switchMode('emotion');
      }, HAND_LOWER_DELAY);
    }
  }
}

// ── Mode management ──────────────────────────
function switchMode(mode) {
  S.mode = mode;
  const emotionSec = document.getElementById('emotionSec');
  const votingSec  = document.getElementById('votingSec');
  const badge      = document.querySelector('.mode-badge');

  if (mode === 'voting') {
    emotionSec.classList.add('hidden');
    votingSec.classList.remove('hidden');
    votingSec.classList.add('fade-in');
    badge.textContent = '🗳️ VOTING MODE';
    badge.className = 'mode-badge voting-mode';
    updateVoteDisplay();
  } else {
    votingSec.classList.add('hidden');
    emotionSec.classList.remove('hidden');
    emotionSec.classList.add('fade-in');
    badge.textContent = '😊 EMOTION MODE';
    badge.className = 'mode-badge emotion-mode';
  }
}

function setModeOverride(m) {
  S.modeOverride = m;
  document.querySelectorAll('.mode-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === m));
  if (m !== 'auto') switchMode(m);
}

// ── Emotion display ──────────────────────────
function updateEmotionDisplay() {
  const em  = S.emotionOverride || S.emotion;
  const cfg = EMOTIONS[em] || EMOTIONS.neutral;
  const emojiEl = document.getElementById('mainEmoji');
  const nameEl  = document.getElementById('emoName');
  if (emojiEl.textContent !== cfg.emoji) emojiEl.textContent = cfg.emoji;
  nameEl.textContent = cfg.label.toUpperCase();
  nameEl.style.color = cfg.color;
  updateConfBars();
}

let emojiPopTimeout = null;
function animateEmoji() {
  const el = document.getElementById('mainEmoji');
  el.classList.remove('pop');
  void el.offsetWidth;
  el.classList.add('pop');
  clearTimeout(emojiPopTimeout);
  emojiPopTimeout = setTimeout(() => el.classList.remove('pop'), 350);
}

function buildConfBars() {
  document.getElementById('confBars').innerHTML =
    Object.entries(EMOTIONS).map(([k, e]) => `
      <div class="conf-row">
        <div class="conf-lbl">${e.emoji} ${e.label}</div>
        <div class="conf-track"><div class="conf-fill" id="cf-${k}" style="background:${e.color};width:0%"></div></div>
        <div class="conf-val" id="cv-${k}">0%</div>
      </div>`).join('');
}

function updateConfBars() {
  const expr = S.emotionOverride ? fakeExpr(S.emotionOverride) : S.expressions;
  Object.keys(EMOTIONS).forEach(k => {
    const v = Math.round((expr[k] || 0) * 100);
    const f = document.getElementById(`cf-${k}`);
    const t = document.getElementById(`cv-${k}`);
    if (f) f.style.width = v + '%';
    if (t) t.textContent = v + '%';
  });
}

function fakeExpr(em) {
  const r = {}; Object.keys(EMOTIONS).forEach(k => r[k] = 0); r[em] = 1; return r;
}

// ── Voting display (hand count only) ─────────
function updateVoteDisplay() {
  const n = S.handsUp; // 0, 1, or 2
  const emojiEl = document.getElementById('voteEmoji');
  const countEl = document.getElementById('voteCount');
  const labelEl = document.getElementById('voteLabel');
  const pip1    = document.getElementById('pip1');
  const pip2    = document.getElementById('pip2');

  const STATES = {
    0: { emoji: '🤚', label: 'No hands raised',  countColor: false },
    1: { emoji: '✋', label: '1 Hand Raised',     countColor: true  },
    2: { emoji: '🙌', label: '2 Hands Raised',    countColor: true  },
  };
  const state = STATES[n] || STATES[0];

  emojiEl.textContent  = state.emoji;
  countEl.textContent  = n;
  countEl.className    = 'hand-number' + (n === 0 ? ' zero' : '');
  labelEl.textContent  = state.label;
  labelEl.className    = 'hand-label' + (n > 0 ? ' active' : '');

  pip1.className = 'pip' + (n >= 1 ? ' on' : '');
  pip2.className = 'pip' + (n >= 2 ? ' on' : '');
}

// ── Override buttons ─────────────────────────
document.querySelectorAll('.emo-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const em = btn.dataset.emotion;
    document.querySelectorAll('.emo-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    S.emotionOverride = em === 'clear' ? null : em;
    if (em !== 'clear') animateEmoji();
    if (S.mode === 'emotion') updateEmotionDisplay();
  });
});

function resetHistory() {
  // Nothing to reset in voting mode now — hand count is always live
}

// ── Status helpers ───────────────────────────
function setStatus(msg) {
  document.getElementById('statusMsg').textContent = msg;
}

function setFaceStatus(on, em) {
  const dot = document.getElementById('faceDot');
  const txt = document.getElementById('faceTxt');
  dot.classList.toggle('on', on);
  txt.textContent = on
    ? `Face detected — ${(EMOTIONS[em] || EMOTIONS.neutral).label}`
    : 'No face detected';
}

// ── Start ────────────────────────────────────
window.addEventListener('DOMContentLoaded', init);
