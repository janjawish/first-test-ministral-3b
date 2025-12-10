import {
  AutoProcessor,
  AutoModelForImageTextToText,
  RawImage,
  TextStreamer,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

const MODEL_ID = "mistralai/Ministral-3-3B-Instruct-2512-ONNX"; // ONNX vision + texte 
const MAX_NEW_TOKENS = 96;

// État global minimal
let processor = null;
let model = null;
let isLoaded = false;
let isLoading = false;
let loadPromise = null;
let inferenceLock = false;
let canvas = null;
let runningLoop = false;
let captionCount = 0;

// DOM refs
const videoEl = document.getElementById("camera");
const subtitleEl = document.getElementById("subtitle-text");
const webgpuStatusEl = document.getElementById("webgpu-status");
const modelStatusEl = document.getElementById("model-status");
const captionCounterEl = document.getElementById("caption-counter");
const ttftEl = document.getElementById("stat-ttft");
const tpsEl = document.getElementById("stat-tps");
const logEl = document.getElementById("log");
const startButton = document.getElementById("start-button");
const loopButton = document.getElementById("toggle-loop-button");
const styleSelect = document.getElementById("style-select");

/* Utils */

function setSubtitle(text) {
  subtitleEl.textContent = text || "";
}

function appendLog(text) {
  const entry = document.createElement("div");
  entry.className = "log-entry";
  const badge = document.createElement("span");
  badge.textContent = "CAPTION";
  const content = document.createElement("span");
  content.textContent = text;
  entry.appendChild(badge);
  entry.appendChild(content);
  logEl.prepend(entry);
}

function sleep(ms) {
  return new Promise((res) => setTimeout(res, ms));
}

/* WebGPU check */

if (!navigator.gpu) {
  webgpuStatusEl.textContent = "GPU: NOT SUPPORTED";
  webgpuStatusEl.style.color = "#ff3366";
} else {
  webgpuStatusEl.textContent = "GPU: OK";
  webgpuStatusEl.style.color = "#32ff8b";
}

/* Camera */

async function initCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 540 } },
      audio: false,
    });
    videoEl.srcObject = stream;
    await videoEl.play();
  } catch (err) {
    console.error("Erreur caméra:", err);
    setSubtitle("Erreur caméra: autorise l'accès à la webcam dans le navigateur.");
    throw err;
  }
}

/* Prompt en fonction du style */

function buildSystemPrompt(style) {
  if (style === "announcer") {
    return "Tu es un speaker d'intro de jeu d'arcade, tu annonces ce que tu vois comme une cinématique. Une seule phrase courte, épique et claire en français.";
  }

  if (style === "chill") {
    return "Tu décris calmement ce que tu vois, comme si tu commentais une scène IRL. Une phrase courte, simple, précise en français.";
  }

  // style = caster
  return "Tu es un caster d'e-sport dans une salle d'arcade. Tu commentes ce que tu vois en une seule phrase courte, fun, mais compréhensible, en français.";
}

/* Chargement du modèle */

async function loadModel(onProgress) {
  if (isLoaded) {
    onProgress?.("Modèle déjà chargé", 100);
    return;
  }
  if (loadPromise) return loadPromise;

  isLoading = true;
  modelStatusEl.textContent = "MODEL: loading…";

  const progressMap = new Map();

  loadPromise = (async () => {
    try {
      onProgress?.("Chargement du processor…", 0);
      processor = await AutoProcessor.from_pretrained(MODEL_ID);

      if (processor.image_processor) {
        processor.image_processor.size = { longest_edge: 480 };
      }

      onProgress?.("Chargement du modèle (WebGPU)…", 5);

      model = await AutoModelForImageTextToText.from_pretrained(MODEL_ID, {
        dtype: {
          embed_tokens: "fp16",
          vision_encoder: "q4",
          decoder_model_merged: "q4f16",
        },
        device: "webgpu",
        progress_callback: (info) => {
          if (info.status === "progress" && info.file.endsWith(".onnx_data")) {
            progressMap.set(info.file, info.loaded / info.total);
            const total = Array.from(progressMap.values()).reduce(
              (a, b) => a + b,
              0
            );
            const percentage = Math.min(100, (total / 3) * 100);
            onProgress?.("Téléchargement des poids…", percentage);
          }
        },
      });

      isLoaded = true;
      onProgress?.("Prêt à jouer !", 100);
      modelStatusEl.textContent = "MODEL: ready";
      modelStatusEl.style.color = "#32ff8b";
    } catch (err) {
      console.error("Erreur de chargement du modèle:", err);
      modelStatusEl.textContent = "MODEL: error";
      modelStatusEl.style.color = "#ff3366";
      onProgress?.("Erreur: " + (err?.message || String(err)), 0);
      throw err;
    } finally {
      isLoading = false;
      loadPromise = null;
    }
  })();

  return loadPromise;
}

/* Inference sur une frame */

async function runInferenceOnce(instruction, { onTextUpdate, onStatsUpdate } = {}) {
  if (inferenceLock) {
    return "";
  }
  if (!processor || !model) {
    throw new Error("Modèle non chargé");
  }

  inferenceLock = true;

  try {
    canvas ||= document.createElement("canvas");
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    canvas.width = videoEl.videoWidth || 640;
    canvas.height = videoEl.videoHeight || 360;
    ctx.drawImage(videoEl, 0, 0);
    const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const rawImg = new RawImage(frame.data, frame.width, frame.height, 4);

    const style = styleSelect.value;
    const systemPrompt = buildSystemPrompt(style);

    const messages = [
      { role: "system", content: systemPrompt },
      { role: "user", content: `[IMG] ${instruction}` },
    ];

    const prompt = processor.apply_chat_template(messages);
    const inputs = await processor(rawImg, prompt, { add_special_tokens: false });

    let streamed = "";
    let decodeStart;
    let numTokens = 0;
    const start = performance.now();

    const streamer = new TextStreamer(processor.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk) => {
        if (!streamed) {
          const ttft = performance.now() - start;
          onStatsUpdate?.({ ttft });
          ttftEl.textContent = `${ttft.toFixed(0)} ms`;
        }
        streamed += chunk;
        onTextUpdate?.(streamed.trim());
      },
      token_callback_function: () => {
        decodeStart ??= performance.now();
        numTokens++;
        const elapsed = (performance.now() - decodeStart) / 1000;
        if (elapsed > 0) {
          const tps = numTokens / elapsed;
          onStatsUpdate?.({ tps });
          tpsEl.textContent = tps.toFixed(2);
        }
      },
    });

    await model.generate({
      ...inputs,
      max_new_tokens: MAX_NEW_TOKENS,
      do_sample: false,
      streamer,
      repetition_penalty: 1.2,
    });

    const finalText = streamed.trim();
    if (finalText) {
      captionCount += 1;
      captionCounterEl.textContent = `CAPTIONS: ${captionCount}`;
      appendLog(finalText);
    }
    return finalText;
  } finally {
    inferenceLock = false;
  }
}

/* Boucle d’arcade */

async function captionLoop() {
  if (!runningLoop) return;

  try {
    await runInferenceOnce("Décris la scène comme si c'était un jeu d’arcade.", {
      onTextUpdate: (text) => {
        setSubtitle(text || "…");
      },
      onStatsUpdate: () => {},
    });
  } catch (err) {
    console.error("Erreur inference:", err);
    setSubtitle("Erreur inference. Regarde la console.");
  }

  if (runningLoop) {
    await sleep(2500);
    captionLoop();
  }
}

/* Wiring UI */

startButton.addEventListener("click", async () => {
  try {
    startButton.disabled = true;
    startButton.textContent = "LOADING…";
    setSubtitle("Initialisation caméra + modèle…");

    await initCamera();

    await loadModel((msg, pct) => {
      setSubtitle(`${msg} (${pct.toFixed(0)}%)`);
    });

    setSubtitle("Appuie sur LOOP pour lancer le mode arcade !");
    startButton.textContent = "READY";
    loopButton.disabled = false;
  } catch (err) {
    console.error(err);
    setSubtitle("Impossible de démarrer. Détails dans la console.");
    startButton.disabled = false;
    startButton.textContent = "TRY AGAIN";
  }
});

loopButton.addEventListener("click", () => {
  runningLoop = !runningLoop;
  if (runningLoop) {
    loopButton.textContent = "LOOP: ON";
    loopButton.classList.remove("secondary");
    loopButton.classList.add("primary");
    captionLoop();
  } else {
    loopButton.textContent = "LOOP: OFF";
    loopButton.classList.remove("primary");
    loopButton.classList.add("secondary");
  }
});
