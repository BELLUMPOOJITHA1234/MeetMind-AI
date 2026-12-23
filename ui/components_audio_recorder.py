"""Bidirectional live microphone recorder component for MeetMind AI (Phase 6).

Built on ``st.components.v2.component`` (Streamlit 1.69+):
- Anchors initialization state on the inner ``.mm-rec-card`` element (ShadowRoot-safe).
- Captures ALL input channels in ``AudioWorkletNode`` (with ``ScriptProcessorNode``
  fallback) so mono mics wired on channel 1 (Right) are never dropped.
- Runs a parallel ``MediaRecorder`` check on the same ``MediaStream`` to detect
  Windows/Edge Web Audio vs MediaRecorder discrepancies; if Web Audio captures
  only zeros while MediaRecorder captures valid bytes, sends the real
  MediaRecorder audio back to Python for PyAV signal verification.
- Emits detailed temporary 7-stage diagnostics JSON covering device ID/label,
  track state/muted/enabled, AudioContext state/rate, worklet callbacks &
  per-channel peaks, AnalyserNode Float32 peak/RMS, merged PCM, encoded WAV,
  and MediaRecorder byte count so the exact zeroing stage is immediately visible.
"""

import base64
from typing import Any

import streamlit as st

_COMPONENT_HTML = """
<div class="mm-rec-card">
  <div class="mm-rec-head">
    <div>
      <div class="mm-rec-title">🎙️ Live Microphone Capture</div>
      <div class="mm-rec-sub">AudioWorklet multi-channel PCM + parallel MediaRecorder cross-check</div>
    </div>
    <div class="mm-badges">
      <span id="permBadge" class="mm-badge mm-badge-neutral">Mic: Checking…</span>
      <span id="stateBadge" class="mm-badge mm-badge-neutral"><span class="mm-dot"></span><span id="stateText">Idle</span></span>
    </div>
  </div>

  <div class="mm-row">
    <label class="mm-label" for="micSelect">Microphone Device</label>
    <div class="mm-device-bar">
      <select id="micSelect" class="mm-select">
        <option value="">Default Browser Microphone</option>
      </select>
      <button id="btnRefresh" type="button" class="mm-btn mm-btn-ghost">Refresh</button>
      <button id="btnProbe" type="button" class="mm-btn mm-btn-navy">🔍 Test All Mics</button>
    </div>
  </div>

  <div id="probeResults" class="mm-probe" style="display:none;"></div>

  <div class="mm-opts">
    <label class="mm-check"><input type="checkbox" id="chkSimple" /> Plain <code>{audio: true}</code> constraints</label>
    <label class="mm-check"><input type="checkbox" id="chkEcho" /> Echo Cancellation</label>
    <label class="mm-check"><input type="checkbox" id="chkNoise" /> Noise Suppression</label>
    <label class="mm-check"><input type="checkbox" id="chkGain" checked /> Auto Gain Control</label>
  </div>

  <div class="mm-controls">
    <button id="btnStart" type="button" class="mm-btn mm-btn-primary">● Start Recording</button>
    <button id="btnStop" type="button" class="mm-btn mm-btn-danger" disabled>■ Stop Recording</button>
    <button id="btnRetry" type="button" class="mm-btn mm-btn-ghost" disabled>↺ Retry</button>
    <div class="mm-timer" id="timerLabel">00:00</div>
  </div>

  <div class="mm-meter-wrap">
    <div class="mm-meter-meta">
      <span>Live Input Signal Level (Float32)</span>
      <span id="peakLabel">Peak: 0.00% &bull; Max: 0.00%</span>
    </div>
    <div class="mm-meter-track">
      <div id="meterBar" class="mm-meter-fill"></div>
    </div>
  </div>

  <div id="diagBox" class="mm-diag">
    Click <strong>🔍 Test All Mics</strong> to inspect every microphone device, or click <strong>Start Recording</strong>.
  </div>

  <details id="rawDiagWrap" class="mm-raw-diag" style="display:none;">
    <summary>Show Raw JS Pipeline Diagnostics (JSON)</summary>
    <pre id="rawDiagPre"></pre>
  </details>

  <div id="resultWrap" class="mm-result" style="display:none;">
    <audio id="localPlayback" controls class="mm-audio"></audio>
    <div class="mm-result-actions">
      <a id="downloadLink" download="meetmind_live_meeting.wav" class="mm-btn mm-btn-navy">⬇ Download Backup</a>
      <span id="sendHint" class="mm-hint"></span>
    </div>
  </div>
</div>
"""

_COMPONENT_CSS = """
.mm-rec-card {
  font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 14px;
  padding: 16px 18px;
  color: #0F172A;
  box-shadow: 0 2px 10px -4px rgba(15, 23, 42, 0.08);
}
.mm-rec-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 12px;
}
.mm-rec-title { font-size: 15px; font-weight: 800; color: #0F172A; }
.mm-rec-sub { font-size: 12px; color: #64748B; margin-top: 2px; }
.mm-badges { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.mm-badge {
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 11px; font-weight: 700; padding: 4px 10px; border-radius: 999px;
}
.mm-badge-neutral { background: #F1F5F9; color: #334155; }
.mm-badge-ok { background: #DCFCE7; color: #166534; }
.mm-badge-warn { background: #FEF3C7; color: #92400E; }
.mm-badge-err { background: #FEE2E2; color: #991B1B; }
.mm-dot {
  width: 8px; height: 8px; border-radius: 50%; background: currentColor; display: inline-block;
}
.mm-pulse { animation: mmPulse 1s infinite; }
@keyframes mmPulse {
  0% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.35; transform: scale(0.85); }
  100% { opacity: 1; transform: scale(1); }
}
.mm-row { margin-bottom: 10px; }
.mm-label { display: block; font-size: 12px; font-weight: 600; color: #475569; margin-bottom: 4px; }
.mm-device-bar { display: flex; gap: 8px; flex-wrap: wrap; }
.mm-select {
  flex: 1; min-width: 200px; padding: 7px 10px; border: 1px solid #CBD5E1;
  border-radius: 8px; font-size: 12px; background: #F8FAFC; color: #0F172A;
}
.mm-probe {
  font-size: 12px; background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 9px;
  padding: 8px 11px; margin-bottom: 10px; line-height: 1.5;
}
.mm-opts {
  display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: #334155; margin-bottom: 12px;
}
.mm-check { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }
.mm-controls { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
.mm-btn {
  padding: 8px 13px; border-radius: 9px; font-size: 12px; font-weight: 700;
  border: 1px solid transparent; cursor: pointer; text-decoration: none;
  display: inline-flex; align-items: center; gap: 5px; transition: opacity 0.15s ease;
}
.mm-btn:disabled { opacity: 0.45; cursor: not-allowed; }
.mm-btn-primary { background: #1D4ED8; color: #FFFFFF; }
.mm-btn-danger { background: #DC2626; color: #FFFFFF; }
.mm-btn-navy { background: #0F172A; color: #FFFFFF; }
.mm-btn-ghost { background: #FFFFFF; color: #0F172A; border-color: #CBD5E1; }
.mm-timer {
  margin-left: auto; font-size: 18px; font-weight: 800; color: #0F172A;
  font-variant-numeric: tabular-nums; background: #F1F5F9; padding: 5px 12px; border-radius: 8px;
}
.mm-meter-wrap { margin-bottom: 10px; }
.mm-meter-meta {
  display: flex; justify-content: space-between; font-size: 11px; font-weight: 600;
  color: #475569; margin-bottom: 4px;
}
.mm-meter-track {
  width: 100%; height: 14px; background: #E2E8F0; border-radius: 999px; overflow: hidden;
}
.mm-meter-fill {
  width: 0%; height: 100%; background: #16A34A; border-radius: 999px; transition: width 0.06s linear;
}
.mm-diag {
  font-size: 12px; color: #334155; background: #F8FAFC; border: 1px solid #E2E8F0;
  border-radius: 9px; padding: 8px 11px; line-height: 1.5;
}
.mm-raw-diag {
  margin-top: 8px; font-size: 11px; background: #0F172A; color: #E2E8F0;
  border-radius: 9px; padding: 8px 10px;
}
.mm-raw-diag summary { cursor: pointer; font-weight: 700; color: #93C5FD; }
.mm-raw-diag pre {
  margin: 6px 0 0 0; white-space: pre-wrap; word-break: break-word; font-size: 10.5px; line-height: 1.4;
}
.mm-result { margin-top: 10px; padding-top: 10px; border-top: 1px solid #E2E8F0; }
.mm-audio { width: 100%; margin-bottom: 8px; }
.mm-result-actions { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.mm-hint { font-size: 11px; color: #475569; }
"""

_COMPONENT_JS = """
export default function(component) {
  const host = component && component.parentElement;
  if (!host) return;

  // IMPORTANT: With isolate_styles=True, parentElement is a ShadowRoot,
  // which has NO `.dataset` property! Always anchor state on the inner card element.
  const card = (host.querySelector && host.querySelector(".mm-rec-card")) || null;
  if (!card) return;

  if (card.dataset && card.dataset.mmInit === "1") {
    if (typeof card._mmSetTrigger === "function") {
      card._mmSetTrigger(component.setTriggerValue);
    }
    return;
  }
  if (card.dataset) card.dataset.mmInit = "1";

  let triggerFn = typeof component.setTriggerValue === "function" ? component.setTriggerValue : null;
  card._mmSetTrigger = (fn) => {
    if (typeof fn === "function") triggerFn = fn;
  };

  const $ = (id) => (host.getElementById ? host.getElementById(id) : card.querySelector("#" + id));
  const permBadge = $("permBadge");
  const stateBadge = $("stateBadge");
  const stateText = $("stateText");
  const micSelect = $("micSelect");
  const btnRefresh = $("btnRefresh");
  const btnProbe = $("btnProbe");
  const probeResults = $("probeResults");
  const chkSimple = $("chkSimple");
  const chkEcho = $("chkEcho");
  const chkNoise = $("chkNoise");
  const chkGain = $("chkGain");
  const btnStart = $("btnStart");
  const btnStop = $("btnStop");
  const btnRetry = $("btnRetry");
  const timerLabel = $("timerLabel");
  const meterBar = $("meterBar");
  const peakLabel = $("peakLabel");
  const diagBox = $("diagBox");
  const rawDiagWrap = $("rawDiagWrap");
  const rawDiagPre = $("rawDiagPre");
  const resultWrap = $("resultWrap");
  const localPlayback = $("localPlayback");
  const downloadLink = $("downloadLink");
  const sendHint = $("sendHint");

  const MAX_INLINE_BYTES = 18 * 1024 * 1024;
  const WORKLET_CODE = `
    class MeetMindCaptureProcessor extends AudioWorkletProcessor {
      process(inputs) {
        const input = inputs[0];
        if (!input || input.length === 0) return true;
        // Copy ALL input channels so right-channel-only mono mics are never dropped
        const channels = [];
        for (let ch = 0; ch < input.length; ch++) {
          if (input[ch] && input[ch].length > 0) {
            channels.push(new Float32Array(input[ch]));
          }
        }
        if (channels.length > 0) {
          this.port.postMessage(channels);
        }
        return true;
      }
    }
    registerProcessor("meetmind-capture-processor", MeetMindCaptureProcessor);
  `;

  let stream = null;
  let audioCtx = null;
  let sourceNode = null;
  let captureNode = null;
  let analyserNode = null;
  let silentGain = null;
  let workletUrl = null;
  let mediaRecorder = null;
  let mrChunks = [];
  let mrMime = "";
  let captureEngine = "AudioWorklet";
  let workletError = null;
  let perChannelChunks = [];
  let perChannelPeaks = [];
  let callbackCount = 0;
  let analyserReads = 0;
  let analyserPeak = 0;
  let analyserRmsMax = 0;
  let analyserNonZero = 0;
  let actualSampleRate = 48000;
  let audioCtxStateBeforeResume = "";
  let audioCtxStateAfterResume = "";
  let trackSnapshot = {};
  let constraintsUsed = {};
  let rafId = null;
  let timerId = null;
  let silenceWarnShown = false;
  let startedAt = 0;
  let isRecording = false;
  let maxPeak = 0;
  let lastObjectUrl = null;
  let activeTrackLabel = "";

  function setBadge(el, cls, text) {
    if (!el) return;
    el.className = "mm-badge " + cls;
    el.textContent = text;
  }

  function setState(label, cls, pulse) {
    if (!stateBadge || !stateText) return;
    stateBadge.className = "mm-badge " + cls;
    stateText.textContent = label;
    const dot = stateBadge.querySelector(".mm-dot");
    if (dot) dot.className = pulse ? "mm-dot mm-pulse" : "mm-dot";
  }

  function escHtml(text) {
    return String(text || "").replace(/[&<>"']/g, (ch) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
    ));
  }

  function emitRecording(payload) {
    if (typeof triggerFn === "function") {
      try {
        triggerFn("recording", payload);
      } catch (err) {
        if (sendHint) sendHint.textContent = "Could not send audio to Python: " + err.message;
      }
    }
  }

  function formatTime(sec) {
    const s = Math.max(0, Math.floor(sec));
    return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
  }

  function pickRecorderMime() {
    const list = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/ogg"];
    for (const m of list) {
      if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(m)) return m;
    }
    return "";
  }

  function pushMultiChannel(channels) {
    for (let ch = 0; ch < channels.length; ch++) {
      if (!perChannelChunks[ch]) {
        perChannelChunks[ch] = [];
        perChannelPeaks[ch] = 0;
      }
      const arr = channels[ch];
      perChannelChunks[ch].push(arr);
      for (let i = 0; i < arr.length; i++) {
        const v = Math.abs(arr[i]);
        if (v > perChannelPeaks[ch]) perChannelPeaks[ch] = v;
      }
    }
    callbackCount++;
  }

  function mergeChunks(chunks) {
    let totalLen = 0;
    for (const c of chunks) totalLen += c.length;
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    return merged;
  }

  function computeFloatStats(samples) {
    let peak = 0;
    let nonzero = 0;
    let sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      const s = Number.isFinite(samples[i]) ? samples[i] : 0;
      if (s !== 0) nonzero++;
      const a = Math.abs(s);
      if (a > peak) peak = a;
      sumSq += s * s;
    }
    const rms = samples.length ? Math.sqrt(sumSq / samples.length) : 0;
    return { total: samples.length, nonzero, peak, rms };
  }

  function encodeWav16BitMono(samples, sampleRate) {
    const dataLen = samples.length * 2;
    const buffer = new ArrayBuffer(44 + dataLen);
    const view = new DataView(buffer);
    const writeStr = (pos, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + dataLen, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, dataLen, true);
    let idx = 44;
    let peak = 0;
    let nonzero = 0;
    let sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      const raw = Number.isFinite(samples[i]) ? samples[i] : 0;
      const s = Math.max(-1, Math.min(1, raw));
      const intVal = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
      view.setInt16(idx, intVal, true);
      idx += 2;
      if (intVal !== 0) nonzero++;
      const a = Math.abs(s);
      if (a > peak) peak = a;
      sumSq += s * s;
    }
    const rms = samples.length ? Math.sqrt(sumSq / samples.length) : 0;
    return { buffer, peak, rms, nonzero, totalSamples: samples.length };
  }

  function arrayBufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    const chunk = 0x8000;
    let binary = "";
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
  }

  async function checkPermission() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setBadge(permBadge, "mm-badge-err", "Mic: Unsupported");
      diagBox.textContent = "This browser context does not support microphone capture. Use Edge/Chrome on localhost (desktop) or HTTPS (mobile).";
      btnStart.disabled = true;
      btnProbe.disabled = true;
      return;
    }
    try {
      if (navigator.permissions && navigator.permissions.query) {
        const res = await navigator.permissions.query({ name: "microphone" });
        const apply = (state) => {
          if (state === "granted") setBadge(permBadge, "mm-badge-ok", "Mic: Permitted");
          else if (state === "denied") setBadge(permBadge, "mm-badge-err", "Mic: Denied");
          else setBadge(permBadge, "mm-badge-warn", "Mic: Will Prompt");
        };
        apply(res.state);
        res.onchange = () => apply(res.state);
      } else {
        setBadge(permBadge, "mm-badge-warn", "Mic: Ready");
      }
    } catch {
      setBadge(permBadge, "mm-badge-warn", "Mic: Ready");
    }
  }

  async function loadDevices() {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
      const devices = await navigator.mediaDevices.enumerateDevices();
      const mics = devices.filter((d) => d.kind === "audioinput");
      const prev = micSelect.value;
      micSelect.innerHTML = '<option value="">Default Browser Microphone</option>';
      mics.forEach((d, idx) => {
        const opt = document.createElement("option");
        opt.value = d.deviceId;
        opt.textContent = d.label || ("Microphone " + (idx + 1) + " (grant permission to see name)");
        micSelect.appendChild(opt);
      });
      if (prev && Array.from(micSelect.options).some((o) => o.value === prev)) {
        micSelect.value = prev;
      }
      return mics;
    } catch (err) {
      diagBox.textContent = "Could not list microphones: " + err.message;
      return [];
    }
  }

  function cleanupAudioGraph() {
    if (timerId) { clearInterval(timerId); timerId = null; }
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    if (captureNode) {
      try {
        if (captureNode.port) captureNode.port.onmessage = null;
        captureNode.onaudioprocess = null;
        captureNode.disconnect();
      } catch {}
      captureNode = null;
    }
    if (analyserNode) { try { analyserNode.disconnect(); } catch {} analyserNode = null; }
    if (sourceNode) { try { sourceNode.disconnect(); } catch {} sourceNode = null; }
    if (silentGain) { try { silentGain.disconnect(); } catch {} silentGain = null; }
    if (workletUrl) { try { URL.revokeObjectURL(workletUrl); } catch {} workletUrl = null; }
    if (stream) { stream.getTracks().forEach((t) => { t.onended = null; t.stop(); }); stream = null; }
    if (audioCtx) { audioCtx.close().catch(() => {}); audioCtx = null; }
  }

  async function stopMediaRecorderSafely() {
    if (!mediaRecorder || mediaRecorder.state === "inactive") {
      return new Blob(mrChunks, { type: mrMime || "audio/webm" });
    }
    return new Promise((resolve) => {
      const done = () => resolve(new Blob(mrChunks, { type: mediaRecorder.mimeType || mrMime || "audio/webm" }));
      mediaRecorder.addEventListener("stop", done, { once: true });
      try { mediaRecorder.stop(); } catch { done(); }
      setTimeout(done, 800);
    });
  }

  async function probeAllMicrophones() {
    if (isRecording) return;
    btnProbe.disabled = true;
    btnStart.disabled = true;
    probeResults.style.display = "block";
    probeResults.innerHTML = "<strong>Probing microphones…</strong> Speak normally while each mic is tested.";

    try {
      const permStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      permStream.getTracks().forEach((t) => t.stop());
      setBadge(permBadge, "mm-badge-ok", "Mic: Permitted");
    } catch (err) {
      probeResults.innerHTML = "<span style='color:#991B1B;font-weight:700;'>Microphone permission denied/unavailable: " + escHtml(err.name + " — " + err.message) + "</span>";
      btnProbe.disabled = false;
      btnStart.disabled = false;
      return;
    }

    const mics = await loadDevices();
    if (mics.length === 0) {
      probeResults.innerHTML = "<span style='color:#991B1B;font-weight:700;'>No microphone devices detected.</span>";
      btnProbe.disabled = false;
      btnStart.disabled = false;
      return;
    }

    const lines = [];
    let bestDeviceId = "";
    let bestPeak = 0;

    for (let i = 0; i < mics.length; i++) {
      const mic = mics[i];
      const label = mic.label || ("Microphone " + (i + 1));
      const shortId = mic.deviceId ? mic.deviceId.slice(0, 12) + "…" : "default";
      probeResults.innerHTML = "<strong>Testing (" + (i + 1) + "/" + mics.length + "):</strong> " + escHtml(label) + " — speak now…";
      let pStream = null;
      let pCtx = null;
      try {
        pStream = await navigator.mediaDevices.getUserMedia({
          audio: mic.deviceId ? { deviceId: { exact: mic.deviceId } } : true
        });
        const track = pStream.getAudioTracks()[0];
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        pCtx = new AudioCtx();
        await pCtx.resume();
        const src = pCtx.createMediaStreamSource(pStream);
        const an = pCtx.createAnalyser();
        an.fftSize = 1024;
        src.connect(an);
        const fbuf = new Float32Array(an.fftSize);
        let peak = 0;
        let nz = 0;
        const endAt = Date.now() + 1000;
        while (Date.now() < endAt) {
          an.getFloatTimeDomainData(fbuf);
          for (let j = 0; j < fbuf.length; j++) {
            const v = Math.abs(fbuf[j]);
            if (v > 0) nz++;
            if (v > peak) peak = v;
          }
          await new Promise((r) => setTimeout(r, 40));
        }
        const pct = (peak * 100).toFixed(2);
        const muted = Boolean(track && track.muted);
        if (peak > bestPeak) {
          bestPeak = peak;
          bestDeviceId = mic.deviceId;
        }
        const status = peak >= 0.005
          ? "<span style='color:#166534;font-weight:700;'>AUDIBLE (" + pct + "%, nz=" + nz + ")</span>"
          : "<span style='color:#991B1B;font-weight:700;'>SILENT (" + pct + "%, nz=" + nz + ")</span>";
        lines.push("• <strong>" + escHtml(label) + "</strong> [<code>" + shortId + "</code>] — " + status + (muted ? " [Muted]" : ""));
      } catch (err) {
        lines.push("• <strong>" + escHtml(label) + "</strong> — <span style='color:#991B1B;'>Error: " + escHtml(err.name) + "</span>");
      } finally {
        if (pStream) pStream.getTracks().forEach((t) => t.stop());
        if (pCtx) pCtx.close().catch(() => {});
      }
    }

    if (bestPeak >= 0.005 && bestDeviceId) {
      micSelect.value = bestDeviceId;
      lines.push("<div style='margin-top:6px;color:#166534;font-weight:700;'>Auto-selected the loudest working microphone above! Click Start Recording.</div>");
    } else {
      lines.push("<div style='margin-top:6px;color:#991B1B;font-weight:700;'>ALL microphones returned 0% / silent to Edge! Check Windows Sound Control Panel → Recording → Enhancements/Exclusive mode, hardware Fn mic-mute LED, and Edge://settings/content/microphone.</div>");
    }
    probeResults.innerHTML = lines.join("<br>");
    btnProbe.disabled = false;
    btnStart.disabled = false;
  }

  async function finalizeRecording(interrupted) {
    if (!isRecording) return;
    isRecording = false;

    const mrBlob = await stopMediaRecorderSafely();
    const mrActualMime = (mrBlob && mrBlob.type) || mrMime || "audio/webm";
    const mrBytes = mrBlob ? mrBlob.size : 0;
    mediaRecorder = null;

    cleanupAudioGraph();

    btnStart.disabled = false;
    btnStop.disabled = true;
    btnRetry.disabled = false;
    btnProbe.disabled = false;

    // Select the loudest captured channel (guards right-channel-only mics!)
    let bestCh = 0;
    let bestChPeak = -1;
    for (let ch = 0; ch < perChannelPeaks.length; ch++) {
      if ((perChannelPeaks[ch] || 0) > bestChPeak) {
        bestChPeak = perChannelPeaks[ch] || 0;
        bestCh = ch;
      }
    }
    const chosenChunks = perChannelChunks[bestCh] || [];
    const merged = mergeChunks(chosenChunks);
    const mergedStats = computeFloatStats(merged);
    const durSec = actualSampleRate > 0 ? merged.length / actualSampleRate : 0;
    const encoded = encodeWav16BitMono(merged, actualSampleRate);
    const wavBlob = new Blob([encoded.buffer], { type: "audio/wav" });

    const diagnostics = {
      selected_device_id: micSelect.value || "(default)",
      track: trackSnapshot,
      constraints_used: constraintsUsed,
      audio_context: {
        state_before_resume: audioCtxStateBeforeResume,
        state_after_resume: audioCtxStateAfterResume,
        sample_rate: actualSampleRate,
      },
      capture: {
        engine: captureEngine,
        worklet_error: workletError,
        callbacks_executed: callbackCount,
        input_channels_seen: perChannelChunks.length,
        chosen_channel: bestCh,
        per_channel_peaks: perChannelPeaks.map((p) => Number(p.toFixed(6))),
      },
      analyser_float32: {
        reads: analyserReads,
        peak: Number(analyserPeak.toFixed(6)),
        rms_max: Number(analyserRmsMax.toFixed(6)),
        nonzero_reads: analyserNonZero,
      },
      merged_pcm_float32: {
        total_samples: mergedStats.total,
        nonzero_samples: mergedStats.nonzero,
        peak: Number(mergedStats.peak.toFixed(6)),
        rms: Number(mergedStats.rms.toFixed(6)),
      },
      encoded_wav_int16: {
        bytes: wavBlob.size,
        duration_seconds: Number(durSec.toFixed(2)),
        total_samples: encoded.totalSamples,
        nonzero_samples: encoded.nonzero,
        peak: Number(encoded.peak.toFixed(6)),
        rms: Number(encoded.rms.toFixed(6)),
      },
      parallel_media_recorder: {
        mime: mrActualMime,
        bytes: mrBytes,
        chunks: mrChunks.length,
      },
      interrupted: Boolean(interrupted),
    };

    rawDiagWrap.style.display = "block";
    rawDiagPre.textContent = JSON.stringify(diagnostics, null, 2);

    const isDigitalZero = encoded.nonzero === 0;
    const isSilent = isDigitalZero || encoded.peak < 0.002;
    const useMediaRecorderFallback = isDigitalZero && mrBytes > 1000;

    const outputBlob = useMediaRecorderFallback ? mrBlob : wavBlob;
    const outputExt = useMediaRecorderFallback ? (mrActualMime.includes("ogg") ? "ogg" : "webm") : "wav";
    const outputMime = useMediaRecorderFallback ? mrActualMime : "audio/wav";
    const filename = "meetmind_live_" + new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19) + "." + outputExt;

    if (lastObjectUrl) URL.revokeObjectURL(lastObjectUrl);
    lastObjectUrl = URL.createObjectURL(outputBlob);
    localPlayback.src = lastObjectUrl;
    downloadLink.href = lastObjectUrl;
    downloadLink.download = filename;
    resultWrap.style.display = "block";

    const sizeKb = Math.round(outputBlob.size / 1024);
    if (useMediaRecorderFallback) {
      setState("Checking MediaRecorder…", "mm-badge-warn", false);
      diagBox.innerHTML =
        "<strong>Web Audio PCM was 0%,</strong> so MeetMind sent the parallel <strong>MediaRecorder (" +
        escHtml(outputMime) + ", " + sizeKb + " KB)</strong> capture to Python for PyAV verification below.";
    } else if (isSilent) {
      setState("Silent Capture", "mm-badge-err", false);
      diagBox.innerHTML =
        "<strong>Silent capture verified at EVERY stage</strong> — Analyser peak: <strong>" +
        (analyserPeak * 100).toFixed(3) + "%</strong>, Worklet callbacks: <strong>" + callbackCount +
        "</strong>, WAV non-zero: <strong>" + encoded.nonzero + "/" + encoded.totalSamples.toLocaleString() +
        "</strong>. Raw MediaStream from Edge contains zeros! Expand <em>Raw JS Pipeline Diagnostics</em> below or run <strong>🔍 Test All Mics</strong>.";
    } else if (interrupted) {
      setState("Interrupted — Saved", "mm-badge-warn", false);
      diagBox.innerHTML =
        "Microphone stream interrupted, but <strong>" + durSec.toFixed(1) +
        "s (" + sizeKb + " KB)</strong> was preserved (Peak: <strong>" + (encoded.peak * 100).toFixed(1) + "%</strong>).";
    } else {
      setState("Speech Captured", "mm-badge-ok", false);
      diagBox.innerHTML =
        "<strong>Audible speech captured!</strong> Engine: " + captureEngine +
        " (Ch " + bestCh + ") &bull; Duration: <strong>" + durSec.toFixed(1) +
        "s</strong> &bull; Rate: <strong>" + actualSampleRate + " Hz</strong> &bull; Peak: <strong>" +
        (encoded.peak * 100).toFixed(1) + "%</strong> &bull; Mic: " + escHtml(activeTrackLabel || "Default");
    }

    if (outputBlob.size > MAX_INLINE_BYTES) {
      sendHint.textContent = "Recording exceeds 18 MB direct transfer — click Download Backup and upload under 'Upload Audio File'.";
      emitRecording({
        too_large: true,
        size_bytes: outputBlob.size,
        duration_seconds: Number(durSec.toFixed(2)),
        sample_rate: actualSampleRate,
        peak_ratio: Number(encoded.peak.toFixed(5)),
        is_silent: isSilent,
        is_digital_zero: isDigitalZero,
        interrupted: Boolean(interrupted),
        diagnostics,
      });
      return;
    }

    const buf = await outputBlob.arrayBuffer();
    sendHint.textContent = "Sent " + sizeKb + " KB (" + outputMime + ") directly to MeetMind AI below.";
    emitRecording({
      base64: arrayBufferToBase64(buf),
      filename,
      mime_type: outputMime,
      size_bytes: outputBlob.size,
      duration_seconds: Number(durSec.toFixed(2)),
      sample_rate: actualSampleRate,
      peak_ratio: Number(encoded.peak.toFixed(5)),
      rms_ratio: Number(encoded.rms.toFixed(5)),
      nonzero_samples: encoded.nonzero,
      total_samples: encoded.totalSamples,
      is_silent: isSilent,
      is_digital_zero: isDigitalZero,
      track_label: activeTrackLabel,
      capture_engine: useMediaRecorderFallback ? "MediaRecorderFallback" : captureEngine,
      interrupted: Boolean(interrupted),
      diagnostics,
    });
  }

  btnRefresh.addEventListener("click", loadDevices);
  btnProbe.addEventListener("click", probeAllMicrophones);

  btnStart.addEventListener("click", async () => {
    if (isRecording) return;
    perChannelChunks = [];
    perChannelPeaks = [];
    mrChunks = [];
    callbackCount = 0;
    analyserReads = 0;
    analyserPeak = 0;
    analyserRmsMax = 0;
    analyserNonZero = 0;
    workletError = null;
    maxPeak = 0;
    silenceWarnShown = false;
    resultWrap.style.display = "none";
    rawDiagWrap.style.display = "none";
    timerLabel.textContent = "00:00";
    meterBar.style.width = "0%";
    peakLabel.textContent = "Peak: 0.00% • Max: 0.00%";

    try {
      setState("Requesting Mic…", "mm-badge-warn", true);
      if (chkSimple.checked) {
        constraintsUsed = micSelect.value
          ? { audio: { deviceId: { exact: micSelect.value } } }
          : { audio: true };
      } else {
        constraintsUsed = {
          audio: {
            echoCancellation: chkEcho.checked,
            noiseSuppression: chkNoise.checked,
            autoGainControl: chkGain.checked,
          }
        };
        if (micSelect.value) {
          constraintsUsed.audio.deviceId = { exact: micSelect.value };
        }
      }

      stream = await navigator.mediaDevices.getUserMedia(constraintsUsed);
      setBadge(permBadge, "mm-badge-ok", "Mic: Permitted");
      await loadDevices();

      const track = stream.getAudioTracks()[0];
      if (!track) throw new Error("No audio track returned by microphone.");
      activeTrackLabel = track.label || "Default Microphone";
      const settings = track.getSettings ? track.getSettings() : {};
      trackSnapshot = {
        label: activeTrackLabel,
        deviceId: settings.deviceId ? String(settings.deviceId).slice(0, 24) : "(default)",
        readyState: track.readyState,
        enabled: track.enabled,
        muted: Boolean(track.muted),
        sampleRate: settings.sampleRate || null,
        channelCount: settings.channelCount || null,
        echoCancellation: settings.echoCancellation,
        noiseSuppression: settings.noiseSuppression,
        autoGainControl: settings.autoGainControl,
      };
      track.onended = () => finalizeRecording(true);

      // Start parallel MediaRecorder on the exact same MediaStream for cross-checking
      mrMime = pickRecorderMime();
      try {
        mediaRecorder = mrMime ? new MediaRecorder(stream, { mimeType: mrMime }) : new MediaRecorder(stream);
        mediaRecorder.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) mrChunks.push(ev.data);
        };
        mediaRecorder.start(250);
      } catch {
        mediaRecorder = null;
      }

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioCtx();
      audioCtxStateBeforeResume = audioCtx.state;
      if (audioCtx.state === "suspended") await audioCtx.resume();
      audioCtxStateAfterResume = audioCtx.state;
      actualSampleRate = audioCtx.sampleRate || settings.sampleRate || 48000;

      sourceNode = audioCtx.createMediaStreamSource(stream);
      analyserNode = audioCtx.createAnalyser();
      analyserNode.fftSize = 1024;
      silentGain = audioCtx.createGain();
      silentGain.gain.value = 0;

      captureEngine = "ScriptProcessor";
      if (audioCtx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
        try {
          workletUrl = URL.createObjectURL(new Blob([WORKLET_CODE], { type: "application/javascript" }));
          await audioCtx.audioWorklet.addModule(workletUrl);
          const workletNode = new AudioWorkletNode(audioCtx, "meetmind-capture-processor", {
            numberOfInputs: 1,
            numberOfOutputs: 1,
          });
          workletNode.port.onmessage = (ev) => {
            if (isRecording && Array.isArray(ev.data)) {
              pushMultiChannel(ev.data);
            }
          };
          captureNode = workletNode;
          captureEngine = "AudioWorklet";
        } catch (err) {
          workletError = err && err.message ? err.message : String(err);
          captureNode = null;
        }
      }
      if (!captureNode) {
        const sp = audioCtx.createScriptProcessor(4096, 2, 1);
        sp.onaudioprocess = (ev) => {
          if (!isRecording) return;
          const chs = [];
          for (let ch = 0; ch < ev.inputBuffer.numberOfChannels; ch++) {
            chs.push(new Float32Array(ev.inputBuffer.getChannelData(ch)));
          }
          pushMultiChannel(chs);
        };
        captureNode = sp;
      }

      sourceNode.connect(analyserNode);
      sourceNode.connect(captureNode);
      captureNode.connect(silentGain);
      silentGain.connect(audioCtx.destination);

      const floatMeterData = new Float32Array(analyserNode.fftSize);
      const updateMeter = () => {
        if (!isRecording || !analyserNode) return;
        analyserNode.getFloatTimeDomainData(floatMeterData);
        analyserReads++;
        let peak = 0;
        let sumSq = 0;
        let anyNz = false;
        for (let i = 0; i < floatMeterData.length; i++) {
          const val = floatMeterData[i];
          if (val !== 0) anyNz = true;
          const v = Math.abs(val);
          if (v > peak) peak = v;
          sumSq += val * val;
        }
        const rms = Math.sqrt(sumSq / floatMeterData.length);
        if (anyNz) analyserNonZero++;
        if (peak > analyserPeak) analyserPeak = peak;
        if (rms > analyserRmsMax) analyserRmsMax = rms;
        if (peak > maxPeak) maxPeak = peak;
        const pct = Math.min(100, peak * 100);
        const maxPct = Math.min(100, maxPeak * 100);
        meterBar.style.width = pct.toFixed(1) + "%";
        meterBar.style.background = pct >= 1.5 ? "#16A34A" : "#D97706";
        peakLabel.textContent = "Peak: " + pct.toFixed(2) + "% • Max: " + maxPct.toFixed(2) + "%";

        const elapsed = (Date.now() - startedAt) / 1000;
        if (!silenceWarnShown && elapsed > 2.5 && maxPeak < 0.002) {
          silenceWarnShown = true;
          diagBox.innerHTML +=
            "<br><span style='color:#B91C1C;font-weight:700;'>Still hearing 0.00% after 2.5s — keep talking or click Stop to inspect full stage-by-stage diagnostics.</span>";
        }
        rafId = requestAnimationFrame(updateMeter);
      };

      isRecording = true;
      startedAt = Date.now();
      timerId = setInterval(() => {
        timerLabel.textContent = formatTime((Date.now() - startedAt) / 1000);
      }, 250);
      updateMeter();

      btnStart.disabled = true;
      btnStop.disabled = false;
      btnRetry.disabled = true;
      btnProbe.disabled = true;
      setState("Recording", "mm-badge-err", true);
      diagBox.innerHTML =
        "<strong>Active Mic:</strong> " + escHtml(activeTrackLabel) +
        " &bull; <strong>Engine:</strong> " + captureEngine +
        " &bull; <strong>AudioCtx:</strong> " + audioCtx.state +
        " &bull; <strong>Muted:</strong> " + Boolean(track.muted) +
        " &bull; <strong>Ch:</strong> " + (settings.channelCount || "?") +
        " &bull; <strong>Rate:</strong> " + actualSampleRate + " Hz";
    } catch (err) {
      cleanupAudioGraph();
      isRecording = false;
      btnStart.disabled = false;
      btnStop.disabled = true;
      btnProbe.disabled = false;
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        setBadge(permBadge, "mm-badge-err", "Mic: Denied");
        setState("Permission Denied", "mm-badge-err", false);
        diagBox.textContent = "Microphone access was denied. Allow Microphone in Edge site settings, then click Start Recording again.";
      } else {
        setState("Error", "mm-badge-err", false);
        diagBox.textContent = "Could not start recording: " + err.name + " — " + err.message;
      }
    }
  });

  btnStop.addEventListener("click", () => finalizeRecording(false));
  btnRetry.addEventListener("click", () => {
    perChannelChunks = [];
    perChannelPeaks = [];
    mrChunks = [];
    callbackCount = 0;
    maxPeak = 0;
    silenceWarnShown = false;
    resultWrap.style.display = "none";
    rawDiagWrap.style.display = "none";
    timerLabel.textContent = "00:00";
    meterBar.style.width = "0%";
    peakLabel.textContent = "Peak: 0.00% • Max: 0.00%";
    setState("Idle", "mm-badge-neutral", false);
    btnRetry.disabled = true;
    diagBox.textContent = "Ready to retry. Try 'Plain {audio: true}' or '🔍 Test All Mics', then Start Recording.";
  });

  checkPermission();
  loadDevices();
}
"""

_RECORDER_COMPONENT = st.components.v2.component(
    "meetmind_live_mic_recorder",
    html=_COMPONENT_HTML,
    css=_COMPONENT_CSS,
    js=_COMPONENT_JS,
    isolate_styles=True,
)


def decode_recorder_payload(payload: Any) -> dict[str, Any] | None:
    """Safely validate and base64-decode a payload returned by the JS recorder component."""
    if not isinstance(payload, dict):
        return None

    diagnostics = payload.get("diagnostics") if isinstance(payload.get("diagnostics"), dict) else None

    if payload.get("too_large"):
        return {
            "too_large": True,
            "size_bytes": int(payload.get("size_bytes") or 0),
            "duration_seconds": payload.get("duration_seconds"),
            "is_silent": bool(payload.get("is_silent")),
            "interrupted": bool(payload.get("interrupted")),
            "diagnostics": diagnostics,
        }

    b64 = payload.get("base64")
    if not b64 or not isinstance(b64, str):
        return None

    try:
        audio_bytes = base64.b64decode(b64, validate=True)
    except Exception:
        return None

    if not audio_bytes:
        return None

    return {
        "audio_bytes": audio_bytes,
        "filename": str(payload.get("filename") or "meetmind_live_meeting.wav"),
        "mime_type": str(payload.get("mime_type") or "audio/wav"),
        "duration_seconds": payload.get("duration_seconds"),
        "sample_rate": payload.get("sample_rate"),
        "track_label": payload.get("track_label"),
        "capture_engine": payload.get("capture_engine"),
        "interrupted": bool(payload.get("interrupted")),
        "diagnostics": diagnostics,
    }


def mount_live_mic_recorder(key: str = "live_mic_bidi_recorder") -> dict[str, Any] | None:
    """Mount the bidirectional live microphone recorder and return decoded payload."""
    result = _RECORDER_COMPONENT(key=key, on_recording_change=lambda: None)
    payload = getattr(result, "recording", None)
    if payload is None and isinstance(result, dict):
        payload = result.get("recording")
    return decode_recorder_payload(payload)
