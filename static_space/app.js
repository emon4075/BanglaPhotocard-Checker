(() => {
  "use strict";

  const HF_USERNAME = "emon4075";
  const IMAGE_SIZE = 224;
  const RESIZE_SHORT = 255; // int(224 * 1.14), matches bfc_common.build_transforms
  const IMAGENET_MEAN = [0.485, 0.456, 0.406];
  const IMAGENET_STD = [0.229, 0.224, 0.225];
  const CACHE_NAME = "banglafakecard-onnx-v1";
  const TOTAL_CHECKPOINTS = 18;
  const MAX_SESSIONS = 3;

  if (typeof ort !== "undefined") {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
  }

  const FOLD_OUTLETS = {
    0: "KK, BK, ST, BS",
    1: "DS, DES, IT, GV",
    2: "PA, PU, RT, XX",
    3: "JM, JO, JG",
    4: "CH, CB, SM, MB",
  };

  const MODEL_DISPLAY = {
    densenet121: "DenseNet-121",
    resnet50: "ResNet-50",
    swin_tiny: "Swin-Tiny",
    efficientnet_b3: "EfficientNet-B3",
    efficientnet_b0: "EfficientNet-B0",
    deit_small: "DeiT-Small",
    vit_b16: "ViT-B/16",
    convnext_tiny: "ConvNeXt-Tiny",
  };

  const HOSTED_MODELS = new Set(["densenet121", "resnet50", "swin_tiny", "efficientnet_b0"]);

  const ARCH = {
    densenet121: {
      repo: `${HF_USERNAME}/banglafakecard-densenet121`,
      label: "DenseNet-121",
      family: "CNN",
      paramsM: 6.96,
      gflops: 2.87,
      onnxMb: 26.9,
      outlet_disjoint: {
        rank: 1, folds: [0, 1, 2, 3, 4], macroF1: 0.697, macroF1Sd: 0.149,
        balAcc: 0.706, auc: 0.765, ci: "[0.558, 0.820]",
        t1: "71.5%", t2: "75.9%", t3: "29.8%",
        summary: "Leads outlet-disjoint macro-F1 at 0.697 with 6.96M parameters, clearing the 0.682 colour-histogram baseline. Fold scores vary across splits (0.470 on Fold 1 up to 0.886 on Fold 4), and recall on unbranded Tier-3 cards is 29.8%.",
      },
      random: {
        rank: 1, folds: [0], acc: "97.1%", macroF1: "0.9712", auc: "0.9943", gap: "26.8 pt",
        summary: "Highest accuracy under the 70/15/15 random split at 97.1%. About 26.8 percentage points of that score come from outlet mastheads and image resolution cues that do not carry over to unseen outlets.",
      },
    },
    resnet50: {
      repo: `${HF_USERNAME}/banglafakecard-resnet50`,
      label: "ResNet-50",
      family: "CNN",
      paramsM: 23.51,
      gflops: 4.11,
      onnxMb: 89.6,
      outlet_disjoint: {
        rank: 2, folds: [0, 1, 2, 3, 4], macroF1: 0.695, macroF1Sd: 0.048,
        balAcc: 0.700, auc: 0.792, ci: "[0.564, 0.811]",
        t1: "65.9%", t2: "83.0%", t3: "25.5%",
        summary: "Matches DenseNet-121 in macro-F1 (0.695, p = 0.966) with the lowest cross-fold standard deviation (0.048) and highest ROC-AUC (0.792). It catches 83.0% of branded fakes (Tier 2), though authentic recall is 65.9% and unbranded recall is 25.5%.",
      },
    },
    swin_tiny: {
      repo: `${HF_USERNAME}/banglafakecard-swin-tiny`,
      label: "Swin-Tiny",
      family: "Vision Transformer",
      paramsM: 27.52,
      gflops: 4.51,
      onnxMb: 107.6,
      outlet_disjoint: {
        rank: 3, folds: [0, 1, 2, 3, 4], macroF1: 0.677, macroF1Sd: 0.134,
        balAcc: 0.687, auc: 0.756, ci: "[0.564, 0.782]",
        t1: "75.7%", t2: "67.1%", t3: "33.0%",
        summary: "Strongest vision transformer in the benchmark, reaching 75.7% recall on authentic cards (Tier 1) and 33.0% on unbranded fakes (Tier 3). Its 0.677 macro-F1 sits just below the 0.682 colour-histogram baseline.",
      },
      random: {
        rank: 3, folds: [0], acc: "95.6%", macroF1: "0.9560", auc: "0.9945", gap: "27.0 pt",
        summary: "Reaches the highest random-split ROC-AUC (0.9945) and ties ResNet-50 at 95.60% accuracy and macro-F1. Its accuracy drops 27.0 points on held-out outlets.",
      },
    },
    efficientnet_b0: {
      repo: `${HF_USERNAME}/banglafakecard-efficientnet-b0`,
      label: "EfficientNet-B0",
      family: "CNN",
      paramsM: 4.01,
      gflops: 0.40,
      onnxMb: 15.3,
      random: {
        rank: 2, folds: [0], acc: "96.3%", macroF1: "0.9628", auc: "0.9944", gap: "30.9 pt",
        summary: "Lightest model in the suite at 4.01M parameters (15.3 MB ONNX), reaching 96.3% accuracy on seen outlets. On unseen outlets its score drops 30.9 points to 0.639 macro-F1.",
      },
    },
  };

  const MODE_OPTIONS = {
    outlet_disjoint: [
      { key: "densenet121", text: "DenseNet-121 (0.697 F1)" },
      { key: "resnet50", text: "ResNet-50 (0.695 F1)" },
      { key: "swin_tiny", text: "Swin-Tiny (0.677 F1)" },
      { key: "top3_consensus", text: "Top-3 consensus (15 folds)" },
    ],
    random: [
      { key: "densenet121", text: "DenseNet-121 (97.1% acc)" },
      { key: "efficientnet_b0", text: "EfficientNet-B0 (96.3% acc)" },
      { key: "swin_tiny", text: "Swin-Tiny (95.6% acc)" },
      { key: "top3_consensus", text: "Top-3 consensus (3 models)" },
    ],
    compare: [
      { key: "compare_all", text: "Top-3 OD vs. Random (18 ckpts)" },
    ],
  };

  const DECISION_GUIDE = [
    {
      Goal: "Card from a new or unfamiliar news outlet",
      Protocol: "Outlet-disjoint",
      Model: "DenseNet-121 (5-fold) or Top-3 consensus",
      Rationale: "Trained with parody-pair holdouts and ResolutionJitter; clears the 0.682 colour-histogram baseline.",
    },
    {
      Goal: "Low cross-fold variance or ranking by ROC-AUC",
      Protocol: "Outlet-disjoint",
      Model: "ResNet-50 (5-fold)",
      Rationale: "Lowest fold SD (0.048) and highest ROC-AUC (0.792); tied with DenseNet-121 in macro-F1 (p = 0.966).",
    },
    {
      Goal: "Comparing Vision Transformer vs. CNN behavior",
      Protocol: "Outlet-disjoint",
      Model: "Swin-Tiny (5-fold)",
      Rationale: "Top transformer (0.677 F1) with the highest authentic recall (75.7%) among the hosted top-3.",
    },
    {
      Goal: "Card from the 19 BanglaFakeCard outlets",
      Protocol: "Random split",
      Model: "DenseNet-121 or EfficientNet-B0",
      Rationale: "Reaches 96.3%–97.1% accuracy, though 26.8–30.9 points rely on outlet masthead and resolution shortcuts.",
    },
    {
      Goal: "Measuring how random splits inflate confidence",
      Protocol: "Compare both",
      Model: "All top-3 models",
      Rationale: "Scores the same image under both regimes side by side and reports P(Fake) divergence.",
    },
  ];

  const sessionPool = new Map();
  let currentImageEl = null;
  let currentFileLabel = "";
  let isBusy = false;
  let lastRunSignature = null;
  let lastRunDesc = "";

  const $ = (id) => document.getElementById(id);

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatMb(bytesOrMb, alreadyMb = false) {
    const mb = alreadyMb ? bytesOrMb : bytesOrMb / (1024 * 1024);
    if (mb >= 1000) return `${(mb / 1024).toFixed(2)} GB`;
    return `${mb.toFixed(mb >= 100 ? 0 : 1)} MB`;
  }

  function syncThemeButton() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    $("theme-icon-moon").style.display = isDark ? "none" : "inline";
    $("theme-icon-sun").style.display = isDark ? "inline" : "none";
    $("theme-label").textContent = isDark ? "Light" : "Dark";
    $("theme-toggle").setAttribute("aria-pressed", isDark ? "true" : "false");
  }

  function toggleTheme() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const next = isDark ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("bfc-theme", next);
    } catch (_) {}
    syncThemeButton();
  }

  async function refreshCacheSummary() {
    if (!("caches" in window)) return;
    try {
      const cache = await caches.open(CACHE_NAME);
      const keys = await cache.keys();
      const count = keys.length;
      $("runtime-badge").textContent = `WASM · Cache ${count}/${TOTAL_CHECKPOINTS}`;
      $("cache-summary").textContent = `Browser cache: ${count} / ${TOTAL_CHECKPOINTS} checkpoints`;
      $("clear-cache-btn").style.display = count > 0 ? "inline" : "none";
    } catch (_) {}
  }

  async function clearWeightCache() {
    if (!("caches" in window) || isBusy) return;
    try {
      await caches.delete(CACHE_NAME);
      for (const sess of sessionPool.values()) {
        if (sess && typeof sess.release === "function") await sess.release();
      }
      sessionPool.clear();
      await refreshCacheSummary();
      setStatus("Cleared cached ONNX checkpoints from browser storage.");
    } catch (err) {
      setStatus(`Could not clear cache: ${err.message || err}`, { isError: true });
    }
  }

  function setStatus(msg, opts = {}) {
    const { isError = false, progress = null, pctText = "", indeterminate = false } = opts;
    const bar = $("status-bar");
    const txt = $("status-text");
    const pct = $("status-pct");
    const track = $("progress-track");
    const fill = $("progress-fill");

    if (!msg) {
      bar.className = "status-bar";
      txt.textContent = "";
      pct.textContent = "";
      track.style.display = "none";
      fill.style.width = "0%";
      fill.className = "progress-fill";
      return;
    }

    bar.className = isError ? "status-bar visible error" : "status-bar visible";
    txt.textContent = msg;
    pct.textContent = pctText;

    if (progress !== null || indeterminate) {
      track.style.display = "block";
      if (indeterminate) {
        fill.className = "progress-fill indeterminate";
      } else {
        fill.className = "progress-fill";
        fill.style.width = `${Math.max(0, Math.min(100, progress))}%`;
      }
    } else {
      track.style.display = "none";
      fill.className = "progress-fill";
      fill.style.width = "0%";
    }
  }

  function getSelectedMode() {
    const checked = document.querySelector('input[name="mode"]:checked');
    return checked ? checked.value : "outlet_disjoint";
  }

  function getCurrentConfigSignature() {
    const mode = getSelectedMode();
    const arch = $("arch-select").value;
    const fold = $("fold-select").value;
    return `${mode}|${arch}|${mode === "outlet_disjoint" && arch !== "top3_consensus" ? fold : "all"}`;
  }

  function updateStaleBanner() {
    const banner = $("stale-banner");
    if (!currentImageEl || !lastRunSignature) {
      banner.style.display = "none";
      return;
    }
    if (getCurrentConfigSignature() !== lastRunSignature) {
      banner.innerHTML = `Displayed result is from <strong>${escapeHtml(lastRunDesc)}</strong>. Click <strong>Run inference</strong> to score with the current selection.`;
      banner.style.display = "block";
    } else {
      banner.style.display = "none";
    }
  }

  function renderProtocolInfo(mode) {
    const tag = $("protocol-tag");
    const brief = $("protocol-brief");
    const guide = $("protocol-guide");

    if (mode === "outlet_disjoint") {
      tag.textContent = "Recommended for unseen outlets";
      brief.textContent = "5-fold CV holding out complete parody pairs with ResolutionJitter.";
      guide.innerHTML = `<div class="note-label">Protocol notes</div><p>Training holds out entire news outlets and their parody pairs (such as Kaler Kontho and Baler Kontho) from each test fold, and applies <code>ResolutionJitter</code> to curb scale shortcuts. On unseen outlets, top backbones reach <code>0.677–0.697</code> macro-F1 (near the <code>0.682</code> colour-histogram baseline), and unbranded Tier-3 recall drops to <code>25.5%–33.0%</code>.</p>`;
    } else if (mode === "random") {
      tag.textContent = "19 seen BanglaFakeCard outlets";
      brief.textContent = "70/15/15 stratified split; sensitive to masthead and image-size cues.";
      guide.innerHTML = `<div class="note-label">Protocol notes</div><p>Trained on a 70/15/15 random split where all 19 dataset outlets appear in both training and test sets. Accuracy reaches <code>95.6%–97.1%</code> largely via outlet mastheads and image dimensions (a zero-pixel metadata classifier reaches <code>91.8%–93.8%</code>). Use this regime for seen outlets or to inspect shortcut inflation.</p>`;
    } else {
      tag.textContent = "Side-by-side protocol audit";
      brief.textContent = "Runs top-3 outlet-disjoint (15 folds) alongside top-3 random-split (3 models).";
      guide.innerHTML = `<div class="note-label">Protocol notes</div><p>Scores the same uploaded photocard with both the outlet-disjoint top-3 (DenseNet-121, ResNet-50, Swin-Tiny; 5 folds each) and the random-split top-3 (DenseNet-121, EfficientNet-B0, Swin-Tiny) to expose how random splits shift predicted probability.</p>`;
    }
  }

  function renderSpecsAndNotes(mode, archKey) {
    const grid = $("spec-grid");
    const card = $("arch-card");
    const foldChoice = $("fold-select").value;

    let cells = [];
    let noteHtml = "";

    if (mode === "compare") {
      const totalMb = (ARCH.densenet121.onnxMb + ARCH.resnet50.onnxMb + ARCH.swin_tiny.onnxMb) * 5
        + ARCH.densenet121.onnxMb + ARCH.efficientnet_b0.onnxMb + ARCH.swin_tiny.onnxMb;
      cells = [
        { k: "Ensembles", v: "6 models" },
        { k: "Checkpoints", v: "18 ONNX" },
        { k: "Regimes", v: "OD vs Rnd" },
        { k: "Max fetch", v: formatMb(totalMb, true) },
      ];
      noteHtml = `<div class="note-label">Comparison scope</div><p>Compares the outlet-disjoint top-3 (DenseNet-121, ResNet-50, Swin-Tiny) against the random-split top-3 (DenseNet-121, EfficientNet-B0, Swin-Tiny). ResNet-50 ties Swin-Tiny at <code>95.60%</code> random-split accuracy (<code>0.9933</code> vs. <code>0.9945</code> AUC).</p>`;
    } else if (archKey === "top3_consensus") {
      if (mode === "outlet_disjoint") {
        const totalMb = (ARCH.densenet121.onnxMb + ARCH.resnet50.onnxMb + ARCH.swin_tiny.onnxMb) * 5;
        cells = [
          { k: "Backbones", v: "3 (CNN+ViT)" },
          { k: "Checkpoints", v: "15 folds" },
          { k: "Aggregation", v: "Mean prob." },
          { k: "Max fetch", v: formatMb(totalMb, true) },
        ];
        noteHtml = `<div class="note-label">Consensus ensemble</div><p>Soft-voting average of all 5-fold outlet-disjoint ensembles across DenseNet-121, ResNet-50, and Swin-Tiny to damp single-backbone variance on unfamiliar outlets.</p>`;
      } else {
        const totalMb = ARCH.densenet121.onnxMb + ARCH.efficientnet_b0.onnxMb + ARCH.swin_tiny.onnxMb;
        cells = [
          { k: "Backbones", v: "3 models" },
          { k: "Split", v: "70/15/15" },
          { k: "Aggregation", v: "Mean prob." },
          { k: "Max fetch", v: formatMb(totalMb, true) },
        ];
        noteHtml = `<div class="note-label">Consensus ensemble</div><p>Averages DenseNet-121, EfficientNet-B0, and Swin-Tiny trained on the 70/15/15 random split.</p>`;
      }
    } else {
      const spec = ARCH[archKey];
      const p = spec[mode];
      if (mode === "outlet_disjoint") {
        const nFolds = foldChoice === "ensemble" ? 5 : 1;
        cells = [
          { k: "Macro-F1", v: `${p.macroF1.toFixed(3)} ± ${p.macroF1Sd.toFixed(3)}` },
          { k: "ROC-AUC", v: p.auc.toFixed(3) },
          { k: "Params", v: `${spec.paramsM.toFixed(2)}M` },
          { k: "Weights", v: `${formatMb(spec.onnxMb * nFolds, true)}${nFolds > 1 ? " (5×)" : ""}` },
        ];
        noteHtml = `<div class="note-label">${escapeHtml(spec.label)} (${escapeHtml(spec.family)})</div><p>${escapeHtml(p.summary)} 95% outlet-bootstrap CI: <code>${p.ci}</code>; Tier-1 / Tier-2 / Tier-3 recall: <code>${p.t1}</code> / <code>${p.t2}</code> / <code>${p.t3}</code>.</p>`;
      } else {
        cells = [
          { k: "Accuracy", v: p.acc },
          { k: "ROC-AUC", v: p.auc },
          { k: "Gap vs OD", v: `−${p.gap}` },
          { k: "Weights", v: formatMb(spec.onnxMb, true) },
        ];
        noteHtml = `<div class="note-label">${escapeHtml(spec.label)} (${escapeHtml(spec.family)})</div><p>${escapeHtml(p.summary)}</p>`;
      }
    }

    grid.innerHTML = cells.map((c) => `
      <div class="spec-cell">
        <div class="spec-key">${escapeHtml(c.k)}</div>
        <div class="spec-val">${escapeHtml(c.v)}</div>
      </div>`).join("");
    card.innerHTML = noteHtml;
  }

  function updateControls() {
    const mode = getSelectedMode();
    const select = $("arch-select");
    const opts = MODE_OPTIONS[mode];
    select.innerHTML = opts.map((o) => `<option value="${o.key}">${escapeHtml(o.text)}</option>`).join("");
    select.disabled = mode === "compare";

    const archKey = select.value;
    const showFold = mode === "outlet_disjoint" && archKey !== "top3_consensus";
    $("fold-wrap").style.display = showFold ? "flex" : "none";
    $("controls-row").className = showFold ? "controls-row with-fold" : "controls-row";

    renderProtocolInfo(mode);
    renderSpecsAndNotes(mode, archKey);
    updateStaleBanner();
  }

  function preprocessImage(imgEl) {
    const w = imgEl.naturalWidth || imgEl.width;
    const h = imgEl.naturalHeight || imgEl.height;
    let newW, newH;
    if (w <= h) {
      newW = RESIZE_SHORT;
      newH = Math.round((RESIZE_SHORT * h) / w);
    } else {
      newH = RESIZE_SHORT;
      newW = Math.round((RESIZE_SHORT * w) / h);
    }

    const resizeCanvas = document.createElement("canvas");
    resizeCanvas.width = newW;
    resizeCanvas.height = newH;
    const rCtx = resizeCanvas.getContext("2d");
    rCtx.imageSmoothingEnabled = true;
    rCtx.imageSmoothingQuality = "high";
    rCtx.drawImage(imgEl, 0, 0, newW, newH);

    const sx = Math.floor((newW - IMAGE_SIZE) / 2);
    const sy = Math.floor((newH - IMAGE_SIZE) / 2);
    const cropData = rCtx.getImageData(sx, sy, IMAGE_SIZE, IMAGE_SIZE).data;

    const planeSize = IMAGE_SIZE * IMAGE_SIZE;
    const floatData = new Float32Array(3 * planeSize);
    for (let i = 0; i < planeSize; i++) {
      const r = cropData[i * 4] / 255.0;
      const g = cropData[i * 4 + 1] / 255.0;
      const b = cropData[i * 4 + 2] / 255.0;
      floatData[i] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      floatData[planeSize + i] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      floatData[2 * planeSize + i] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }
    return new ort.Tensor("float32", floatData, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
  }

  async function fetchOnnxBytes(url, labelText, stepPrefix) {
    let cache = null;
    if ("caches" in window) {
      try {
        cache = await caches.open(CACHE_NAME);
        const cached = await cache.match(url);
        if (cached) {
          setStatus(`${stepPrefix}Loading cached ${labelText}`, { indeterminate: true, pctText: "cache" });
          return await cached.arrayBuffer();
        }
      } catch (err) {
        console.warn("CacheStorage read fallback:", err);
        cache = null;
      }
    }

    setStatus(`${stepPrefix}Fetching ${labelText} from Hub`, { indeterminate: true });
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);

    const total = Number(resp.headers.get("Content-Length") || 0);
    let bytes;

    if (resp.body && typeof resp.body.getReader === "function") {
      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        if (total > 0) {
          const pct = (received / total) * 100;
          setStatus(`${stepPrefix}Downloading ${labelText}`, {
            progress: pct,
            pctText: `${formatMb(received)} / ${formatMb(total)}`,
          });
        } else {
          setStatus(`${stepPrefix}Downloading ${labelText}`, {
            indeterminate: true,
            pctText: formatMb(received),
          });
        }
      }
      bytes = new Uint8Array(received);
      let offset = 0;
      for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.byteLength;
      }
    } else {
      const buf = await resp.arrayBuffer();
      bytes = new Uint8Array(buf);
    }

    if (cache) {
      try {
        await cache.put(
          url,
          new Response(bytes, { status: 200, headers: { "Content-Type": "application/octet-stream" } })
        );
        refreshCacheSummary();
      } catch (err) {
        console.warn("CacheStorage write skipped:", err);
      }
    }
    return bytes.buffer;
  }

  async function getSession(archKey, protocol, fold, stepPrefix) {
    const key = `${archKey}/${protocol}/fold${fold}`;
    if (sessionPool.has(key)) {
      const sess = sessionPool.get(key);
      sessionPool.delete(key);
      sessionPool.set(key, sess);
      return sess;
    }
    const url = `https://huggingface.co/${ARCH[archKey].repo}/resolve/main/${protocol}/fold${fold}/model.onnx`;
    const bytes = await fetchOnnxBytes(url, `${ARCH[archKey].label} (fold ${fold})`, stepPrefix);
    setStatus(`${stepPrefix}Initializing WASM session: ${ARCH[archKey].label} fold ${fold}`, { indeterminate: true });
    const sess = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });

    if (sessionPool.size >= MAX_SESSIONS) {
      const oldestKey = sessionPool.keys().next().value;
      const oldestSess = sessionPool.get(oldestKey);
      sessionPool.delete(oldestKey);
      if (oldestSess && typeof oldestSess.release === "function") {
        await oldestSess.release();
      }
    }
    sessionPool.set(key, sess);
    return sess;
  }

  function softmax2(l0, l1) {
    const m = Math.max(l0, l1);
    const e0 = Math.exp(l0 - m);
    const e1 = Math.exp(l1 - m);
    const s = e0 + e1;
    return [e0 / s, e1 / s];
  }

  async function scoreModel(archKey, protocol, fold, inputTensor, stepIdx, stepTotal) {
    const prefix = stepTotal > 1 ? `[${stepIdx}/${stepTotal}] ` : "";
    const sess = await getSession(archKey, protocol, fold, prefix);
    setStatus(`${prefix}Running ${ARCH[archKey].label} (${protocol}, fold ${fold})`, {
      progress: (stepIdx / stepTotal) * 100,
      pctText: `${stepIdx}/${stepTotal}`,
    });
    const out = await sess.run({ input: inputTensor });
    const logits = out.logits.data;
    return softmax2(logits[0], logits[1]);
  }

  function mean(arr) {
    return arr.reduce((a, b) => a + b, 0) / arr.length;
  }

  function std(arr) {
    const m = mean(arr);
    return Math.sqrt(arr.reduce((acc, v) => acc + (v - m) ** 2, 0) / arr.length);
  }

  function verdictPanelHtml({ kicker, pReal, pFake, subtitle, sdFake = null, elapsedMs = null }) {
    const isFake = pFake >= 0.5;
    const conf = Math.max(pReal, pFake);
    const margin = Math.abs(pFake - pReal);
    const strength = margin >= 0.5 ? "High confidence" : margin >= 0.2 ? "Moderate" : "Borderline";
    const confClass = margin >= 0.5 ? "conf-tag high" : "conf-tag";
    const realPct = (pReal * 100).toFixed(1);
    const fakePct = (pFake * 100).toFixed(1);

    const footParts = [];
    if (sdFake !== null) footParts.push(`SD ±${(sdFake * 100).toFixed(1)}%`);
    if (elapsedMs !== null) footParts.push(`${Math.round(elapsedMs)} ms (WASM)`);
    footParts.push(subtitle);

    return `
      <div class="verdict-panel ${isFake ? "fake" : "real"}">
        <div class="verdict-meta-row">
          <span class="verdict-kicker">${escapeHtml(kicker)}</span>
          <span class="${confClass}">${strength}</span>
        </div>
        <div class="verdict-headline">
          <span class="verdict-label">${isFake ? "Fabricated (Fake)" : "Authentic (Real)"}</span>
          <span class="verdict-score">${(conf * 100).toFixed(1)}%</span>
        </div>
        <div class="split-prob">
          <div class="split-prob-labels">
            <span>Authentic ${realPct}%</span>
            <span>Fabricated ${fakePct}%</span>
          </div>
          <div class="split-bar" aria-label="Probability split: ${realPct}% authentic, ${fakePct}% fabricated">
            <div class="split-bar-real" style="width:${realPct}%"></div>
            <div class="split-bar-fake" style="width:${fakePct}%"></div>
            <div class="split-midline" title="50% decision threshold"></div>
          </div>
        </div>
        <div class="verdict-foot">
          <span>${escapeHtml(footParts.join(" · "))}</span>
        </div>
      </div>`;
  }

  function resolutionDiagnosticsHtml(imgEl) {
    const w = imgEl.naturalWidth || imgEl.width;
    const h = imgEl.naturalHeight || imgEl.height;
    const minSide = Math.min(w, h);
    const aspect = (w / Math.max(h, 1)).toFixed(2);

    // Map short side [150..900] onto [0..100%] aligned with 478 (44%) and 526 (55%)
    let pinPct;
    if (minSide <= 478) {
      pinPct = Math.max(2, Math.min(44, ((minSide - 150) / (478 - 150)) * 44));
    } else if (minSide <= 526) {
      pinPct = 44 + ((minSide - 478) / (526 - 478)) * 11;
    } else {
      pinPct = Math.min(98, 55 + ((minSide - 526) / (950 - 526)) * 43);
    }

    let bandNote;
    if (minSide < 478) {
      bandNote = `Short side (${minSide} px) sits inside the low-resolution band where authentic cards cluster in BanglaFakeCard (206–526 px; zero fake cards fall below 478 px). Outlet-disjoint models train with ResolutionJitter to reduce scale reliance.`;
    } else if (minSide <= 526) {
      bandNote = `Short side (${minSide} px) sits inside the 478–526 px overlap zone populated by both authentic and fabricated outlets in BanglaFakeCard.`;
    } else {
      bandNote = `Short side (${minSide} px) exceeds 526 px, a range dominated by fabricated outlets in BanglaFakeCard. Outlet-disjoint training applies ResolutionJitter to limit resampling cues.`;
    }

    return `
      <div class="diag-panel">
        <div class="diag-top">
          <span class="diag-title">Resolution &amp; preprocessing diagnostic</span>
          <span class="diag-dims">${w} × ${h} px (aspect ${aspect}) → ${RESIZE_SHORT} px short → ${IMAGE_SIZE}² crop</span>
        </div>
        <div class="scale-visual">
          <div class="scale-track" aria-hidden="true">
            <div class="scale-band-real"></div>
            <div class="scale-band-overlap"></div>
            <div class="scale-band-fake"></div>
            <div class="scale-pin" style="left:${pinPct.toFixed(1)}%" title="Uploaded short side: ${minSide} px"></div>
          </div>
          <div class="scale-labels">
            <span>&lt;478 px (Real)</span>
            <span>478–526 (Overlap)</span>
            <span>&gt;526 px (Fake)</span>
          </div>
        </div>
        <p class="diag-note">${bandNote}</p>
      </div>`;
  }

  function renderBreakdownTable(rows) {
    const container = $("breakdown-table");
    const cols = Object.keys(rows[0]);
    const numCols = new Set(["P(Real)", "P(Fake)", "Folds", "Fold spread"]);

    const head = cols.map((c) => `<th class="${numCols.has(c) ? "num" : ""}">${escapeHtml(c)}</th>`).join("");
    const body = rows.map((r) => {
      const cells = cols.map((c) => {
        if (c === "Vote") {
          const isFake = String(r[c]).toLowerCase() === "fake";
          return `<td><span class="vote-tag ${isFake ? "fake" : "real"}">${escapeHtml(r[c])}</span></td>`;
        }
        if (c === "P(Fake)") {
          const val = Number(r[c]);
          const pct = Math.max(0, Math.min(100, val * 100));
          return `
            <td class="num">
              <span class="bar-cell">
                <span class="mini-track"><span class="mini-fill ${val >= 0.5 ? "fake" : "real"}" style="width:${pct.toFixed(1)}%"></span></span>
                <span>${val.toFixed(4)}</span>
              </span>
            </td>`;
        }
        if (c === "Held-out outlets" || c === "Fold") {
          return `<td class="mono">${escapeHtml(r[c])}</td>`;
        }
        if (numCols.has(c)) {
          return `<td class="num">${escapeHtml(r[c])}</td>`;
        }
        return `<td>${escapeHtml(r[c])}</td>`;
      }).join("");
      return `<tr>${cells}</tr>`;
    }).join("");

    container.innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }

  async function runPrediction() {
    if (!currentImageEl) {
      setStatus("Upload or paste an image before running inference.", { isError: true });
      return;
    }
    if (isBusy) return;
    isBusy = true;
    $("predict-btn").disabled = true;
    $("predict-btn").textContent = "Running…";

    const t0 = performance.now();

    try {
      const mode = getSelectedMode();
      const archKey = $("arch-select").value;
      const foldChoice = $("fold-select").value;
      const inputTensor = preprocessImage(currentImageEl);

      if (mode === "compare") {
        const rows = [];
        const odFakes = [];
        const rndFakes = [];
        const totalSteps = 18;
        let step = 0;

        for (const aKey of ["densenet121", "resnet50", "swin_tiny"]) {
          const foldFakes = [];
          for (let f = 0; f < 5; f++) {
            step += 1;
            const [, pFake] = await scoreModel(aKey, "outlet_disjoint", f, inputTensor, step, totalSteps);
            foldFakes.push(pFake);
          }
          const mFake = mean(foldFakes);
          const sFake = std(foldFakes);
          odFakes.push(mFake);
          rows.push({
            Protocol: "Outlet-disjoint (5-fold)",
            Architecture: ARCH[aKey].label,
            "P(Real)": (1 - mFake).toFixed(4),
            "P(Fake)": mFake.toFixed(4),
            Vote: mFake >= 0.5 ? "Fake" : "Real",
            "Fold spread": `±${sFake.toFixed(3)}`,
          });
        }

        for (const aKey of ["densenet121", "efficientnet_b0", "swin_tiny"]) {
          step += 1;
          const [pReal, pFake] = await scoreModel(aKey, "random", 0, inputTensor, step, totalSteps);
          rndFakes.push(pFake);
          rows.push({
            Protocol: "Random split (70/15/15)",
            Architecture: ARCH[aKey].label,
            "P(Real)": pReal.toFixed(4),
            "P(Fake)": pFake.toFixed(4),
            Vote: pFake >= 0.5 ? "Fake" : "Real",
            "Fold spread": "Single split",
          });
        }

        const elapsed = performance.now() - t0;
        const odMean = mean(odFakes);
        const rndMean = mean(rndFakes);
        const delta = Math.abs(odMean - rndMean);

        $("verdict-area").innerHTML = `
          <div class="verdict-grid">
            ${verdictPanelHtml({
              kicker: "Outlet-disjoint · Top-3 consensus",
              pReal: 1 - odMean,
              pFake: odMean,
              subtitle: "Unseen-outlet regime",
              sdFake: std(odFakes),
            })}
            ${verdictPanelHtml({
              kicker: "Random split · Top-3 consensus",
              pReal: 1 - rndMean,
              pFake: rndMean,
              subtitle: "Seen-outlet ceiling",
              sdFake: std(rndFakes),
            })}
          </div>
          <div class="delta-strip">
            Protocol divergence Δ P(Fake): <strong>${(delta * 100).toFixed(1)} pp</strong> (${Math.round(elapsed)} ms total). A large spread indicates random-split models are relying on familiar masthead layouts or image dimensions.
          </div>`;

        $("breakdown-meta").textContent = "6 ensembles · 18 checkpoints";
        $("breakdown-section").style.display = "flex";
        renderBreakdownTable(rows);
        lastRunDesc = "Compare both (all top-3 models)";
      } else if (archKey === "top3_consensus") {
        const members = mode === "outlet_disjoint"
          ? ["densenet121", "resnet50", "swin_tiny"]
          : ["densenet121", "efficientnet_b0", "swin_tiny"];
        const totalSteps = members.reduce((acc, m) => acc + ARCH[m][mode].folds.length, 0);
        let step = 0;
        const rows = [];
        const mFakes = [];

        for (const mKey of members) {
          const folds = ARCH[mKey][mode].folds;
          const foldFakes = [];
          for (const f of folds) {
            step += 1;
            const [, pFake] = await scoreModel(mKey, mode, f, inputTensor, step, totalSteps);
            foldFakes.push(pFake);
          }
          const mFake = mean(foldFakes);
          mFakes.push(mFake);
          rows.push({
            Architecture: ARCH[mKey].label,
            Folds: folds.length,
            "P(Real)": (1 - mFake).toFixed(4),
            "P(Fake)": mFake.toFixed(4),
            Vote: mFake >= 0.5 ? "Fake" : "Real",
            "Fold spread": folds.length > 1 ? `±${std(foldFakes).toFixed(3)}` : "Single split",
          });
        }

        const elapsed = performance.now() - t0;
        const mFake = mean(mFakes);
        const modeTitle = mode === "outlet_disjoint" ? "Outlet-disjoint" : "Random split";
        $("verdict-area").innerHTML = verdictPanelHtml({
          kicker: `${modeTitle} · Top-3 consensus`,
          pReal: 1 - mFake,
          pFake: mFake,
          subtitle: members.map((m) => ARCH[m].label).join(" + "),
          sdFake: std(mFakes),
          elapsedMs: elapsed,
        });
        $("breakdown-meta").textContent = `${totalSteps} checkpoints averaged`;
        $("breakdown-section").style.display = "flex";
        renderBreakdownTable(rows);
        lastRunDesc = `Top-3 consensus (${modeTitle})`;
      } else {
        const spec = ARCH[archKey];
        const folds = mode === "outlet_disjoint" && foldChoice !== "ensemble"
          ? [Number(foldChoice)]
          : spec[mode].folds;
        const rows = [];
        const fakes = [];

        for (let i = 0; i < folds.length; i++) {
          const f = folds[i];
          const [pReal, pFake] = await scoreModel(archKey, mode, f, inputTensor, i + 1, folds.length);
          fakes.push(pFake);
          rows.push({
            Fold: `Fold ${f}`,
            "Held-out outlets": mode === "outlet_disjoint" ? FOLD_OUTLETS[f] : "30% stratified test",
            "P(Real)": pReal.toFixed(4),
            "P(Fake)": pFake.toFixed(4),
            Vote: pFake >= 0.5 ? "Fake" : "Real",
          });
        }

        const elapsed = performance.now() - t0;
        const mFake = mean(fakes);
        const modeTag = mode === "outlet_disjoint" ? "Outlet-disjoint" : "Random split";
        const foldTag = folds.length > 1 ? `${folds.length}-fold ensemble` : `Fold ${folds[0]}`;
        $("verdict-area").innerHTML = verdictPanelHtml({
          kicker: `${modeTag} · ${spec.label} · ${foldTag}`,
          pReal: 1 - mFake,
          pFake: mFake,
          subtitle: spec.repo,
          sdFake: folds.length > 1 ? std(fakes) : null,
          elapsedMs: elapsed,
        });
        $("breakdown-meta").textContent = `${folds.length} ${folds.length === 1 ? "checkpoint" : "folds"}`;
        $("breakdown-section").style.display = "flex";
        renderBreakdownTable(rows);
        lastRunDesc = `${spec.label} (${modeTag}, ${foldTag})`;
      }

      lastRunSignature = getCurrentConfigSignature();
      updateStaleBanner();
      $("resolution-area").innerHTML = resolutionDiagnosticsHtml(currentImageEl);
      setStatus(`Completed in ${Math.round(performance.now() - t0)} ms (WebAssembly).`);
    } catch (err) {
      console.error(err);
      setStatus(`Inference failed: ${err.message || err}`, { isError: true });
    } finally {
      isBusy = false;
      $("predict-btn").disabled = false;
      $("predict-btn").textContent = "Run inference";
    }
  }

  function loadImageFromSrc(src, label = "Clipboard image") {
    const img = new Image();
    img.onload = () => {
      currentImageEl = img;
      currentFileLabel = label;
      lastRunSignature = null;
      const prev = $("preview-img");
      prev.src = src;
      prev.style.display = "block";
      $("dropzone-hint").style.display = "none";
      $("dropzone").classList.add("has-image");
      $("file-meta").textContent = `${currentFileLabel} · ${img.naturalWidth} × ${img.naturalHeight} px`;
      $("file-bar").style.display = "flex";
      $("resolution-area").innerHTML = resolutionDiagnosticsHtml(img);
      runPrediction();
    };
    img.onerror = () => setStatus("Could not decode the selected image.", { isError: true });
    img.src = src;
  }

  function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setStatus("Choose a valid PNG, JPG, or WebP image.", { isError: true });
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => loadImageFromSrc(e.target.result, file.name || "Uploaded image");
    reader.readAsDataURL(file);
  }

  function clearImage() {
    currentImageEl = null;
    currentFileLabel = "";
    lastRunSignature = null;
    lastRunDesc = "";
    $("file-input").value = "";
    $("preview-img").style.display = "none";
    $("preview-img").src = "";
    $("dropzone-hint").style.display = "flex";
    $("dropzone").classList.remove("has-image");
    $("file-bar").style.display = "none";
    $("stale-banner").style.display = "none";
    $("breakdown-section").style.display = "none";
    $("breakdown-table").innerHTML = "";
    $("resolution-area").innerHTML = "";
    $("verdict-area").innerHTML = `
      <div class="empty-state">
        <div class="empty-kicker">Ready for input</div>
        <p class="empty-title">Upload or paste a Bengali news photocard to score it.</p>
        <p class="empty-copy">
          On first run, ONNX weights are fetched directly from Hugging Face Hub and cached in your browser via CacheStorage. Subsequent checks reuse cached weights offline.
        </p>
        <dl class="mode-index">
          <div class="mode-index-row">
            <dt>Outlet-disjoint</dt>
            <dd>5-fold CV holding out complete parody pairs with <code>ResolutionJitter</code> (0.677–0.697 F1).</dd>
          </div>
          <div class="mode-index-row">
            <dt>Random split</dt>
            <dd>70/15/15 split across the 19 BanglaFakeCard outlets (95.6%–97.1% acc; masthead &amp; scale shortcuts).</dd>
          </div>
          <div class="mode-index-row">
            <dt>Compare both</dt>
            <dd>Scores all top-3 models under both protocols side by side to measure shortcut divergence.</dd>
          </div>
        </dl>
      </div>`;
    setStatus("");
  }

  /* Publication-formatted Benchmark Tables */
  function modelCellHtml(key, rank = null) {
    const name = MODEL_DISPLAY[key] || key;
    const rankPrefix = rank !== null ? `<span class="rank-num">${rank}</span>` : "";
    const hosted = HOSTED_MODELS.has(key) ? `<span class="hosted-tag">Hosted</span>` : "";
    return `${rankPrefix}${escapeHtml(name)}${hosted}`;
  }

  function renderDecisionGuide() {
    const head = `<tr><th>Testing goal</th><th>Protocol</th><th>Recommended setup</th><th>Rationale</th></tr>`;
    const body = DECISION_GUIDE.map((r) => `
      <tr>
        <td class="wrap">${escapeHtml(r.Goal)}</td>
        <td class="mono">${escapeHtml(r.Protocol)}</td>
        <td>${escapeHtml(r.Model)}</td>
        <td class="wrap">${escapeHtml(r.Rationale)}</td>
      </tr>`).join("");
    $("decision-guide-table").innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
  }

  function renderTable1(rows) {
    const head = `<tr>
      <th>Model</th>
      <th class="num">Macro-F1</th>
      <th class="num">Bal. Acc.</th>
      <th class="num">ROC-AUC</th>
      <th class="num">Accuracy</th>
    </tr>`;
    const body = rows.map((r, idx) => {
      const f1Pct = Math.max(0, Math.min(100, (r.macro_f1 / 0.85) * 100));
      const beatsBaseline = r.macro_f1 >= 0.682;
      return `<tr>
        <td>${modelCellHtml(r.model, idx + 1)}</td>
        <td class="num">
          <span class="bar-cell">
            <span class="mini-track"><span class="mini-fill ${beatsBaseline ? "real" : ""}" style="width:${f1Pct.toFixed(1)}%"></span></span>
            <span>${r.macro_f1.toFixed(3)} ± ${r.macro_f1_sd.toFixed(3)}</span>
          </span>
        </td>
        <td class="num">${r.bal_acc.toFixed(3)} ± ${r.bal_acc_sd.toFixed(3)}</td>
        <td class="num">${r.auc.toFixed(3)} ± ${r.auc_sd.toFixed(3)}</td>
        <td class="num">${(r.accuracy * 100).toFixed(1)}%</td>
      </tr>`;
    }).join("");

    const refRow = `<tr class="baseline-row">
      <td>Colour histogram (16-bin floor)</td>
      <td class="num">0.682</td>
      <td class="num">—</td>
      <td class="num">—</td>
      <td class="num">68.3%</td>
    </tr>`;

    $("table1-wrap").innerHTML = `<table><thead>${head}</thead><tbody>${body}${refRow}</tbody></table>`;
  }

  function renderCeilingTable(rows) {
    const neural = rows.filter((r) => r.name in MODEL_DISPLAY);
    const probes = rows.filter((r) => !(r.name in MODEL_DISPLAY));

    const head = `<tr>
      <th>Classifier</th>
      <th class="num">Random split</th>
      <th class="num">Outlet-disjoint</th>
      <th class="num">Shortcut drop</th>
    </tr>`;

    const renderRows = (list) => list.map((r) => {
      const dropPts = r.shortcut_gap * 100;
      const barPct = Math.min(100, (dropPts / 45) * 100);
      const label = r.name in MODEL_DISPLAY ? modelCellHtml(r.name) : escapeHtml(r.name);
      return `<tr>
        <td>${label}</td>
        <td class="num">${(r.random_split * 100).toFixed(1)}%</td>
        <td class="num">${(r.outlet_disjoint * 100).toFixed(1)}%</td>
        <td class="num">
          <span class="bar-cell">
            <span class="mini-track"><span class="mini-fill warn" style="width:${barPct.toFixed(1)}%"></span></span>
            <span>−${dropPts.toFixed(1)} pt</span>
          </span>
        </td>
      </tr>`;
    }).join("");

    const body = `
      <tr class="group-divider"><td colspan="4">Neural backbones (ImageNet pretrained)</td></tr>
      ${renderRows(neural)}
      <tr class="group-divider"><td colspan="4">Non-neural shortcut probes (zero or low-level pixel baselines)</td></tr>
      ${renderRows(probes)}`;

    $("ceiling-wrap").innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
  }

  function renderTierTable(rows) {
    const order = ["densenet121", "resnet50", "swin_tiny", "efficientnet_b3", "efficientnet_b0", "deit_small", "vit_b16", "convnext_tiny"];
    const sorted = [...rows].sort((a, b) => order.indexOf(a.model) - order.indexOf(b.model));

    const head = `<tr>
      <th>Model</th>
      <th class="num">Tier 1 (Real)</th>
      <th class="num">Tier 2 (Branded)</th>
      <th class="num">Tier 3 (Unbranded)</th>
    </tr>`;
    const body = sorted.map((r) => {
      const t1 = r["Tier 1 (Real)"] * 100;
      const t2 = r["Tier 2 (Branded Fake)"] * 100;
      const t3 = r["Tier 3 (Unbranded XX)"] * 100;
      return `<tr>
        <td>${modelCellHtml(r.model)}</td>
        <td class="num">${t1.toFixed(1)}%</td>
        <td class="num">${t2.toFixed(1)}%</td>
        <td class="num">
          <span class="bar-cell">
            <span class="mini-track"><span class="mini-fill fake" style="width:${t3.toFixed(1)}%"></span></span>
            <span>${t3.toFixed(1)}%</span>
          </span>
        </td>
      </tr>`;
    }).join("");

    $("tier-wrap").innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
  }

  function renderComplexityTable(rows) {
    const sorted = [...rows].sort((a, b) => a.params_M - b.params_M);
    const head = `<tr>
      <th>Model</th>
      <th class="num">Params</th>
      <th class="num">GFLOPs</th>
      <th class="num">Latency</th>
    </tr>`;
    const body = sorted.map((r) => `<tr>
      <td>${modelCellHtml(r.model)}</td>
      <td class="num">${r.params_M.toFixed(2)}M</td>
      <td class="num">${r.gflops.toFixed(2)}</td>
      <td class="num">${r.inference_ms.toFixed(1)} ms</td>
    </tr>`).join("");
    $("complexity-wrap").innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
  }

  function renderGenreTable(rows) {
    const genres = ["BIZ", "CRM", "DIS", "ENT", "HLT", "INT", "POL", "SPT"];
    const order = ["densenet121", "resnet50", "swin_tiny", "efficientnet_b3", "efficientnet_b0", "deit_small", "vit_b16", "convnext_tiny"];
    const sorted = [...rows].sort((a, b) => order.indexOf(a.model) - order.indexOf(b.model));

    const vals = sorted.flatMap((r) => genres.map((g) => r[g]));
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);

    const head = `<tr><th>Model</th>${genres.map((g) => `<th class="num">${g}</th>`).join("")}</tr>`;
    const body = sorted.map((r) => {
      const cells = genres.map((g) => {
        const v = r[g];
        const norm = (v - minV) / Math.max(maxV - minV, 0.001);
        const alpha = (0.04 + norm * 0.22).toFixed(3);
        return `<td class="num heat-cell" style="background:rgba(var(--heat-rgb), ${alpha})">${v.toFixed(3)}</td>`;
      }).join("");
      return `<tr><td>${modelCellHtml(r.model)}</td>${cells}</tr>`;
    }).join("");

    $("genre-wrap").innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
  }

  async function initStaticData() {
    renderDecisionGuide();
    try {
      const resp = await fetch("data/benchmarks.json");
      const data = await resp.json();
      renderTable1(data.table1);
      renderCeilingTable(data.ceiling);
      renderTierTable(data.tier);
      renderComplexityTable(data.complexity);
      renderGenreTable(data.genre);
    } catch (err) {
      console.error("Failed loading benchmarks.json:", err);
    }
  }

  function wireUi() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        $(`tab-${btn.dataset.tab}`).classList.add("active");
      });
    });

    document.querySelectorAll('input[name="mode"]').forEach((r) => {
      r.addEventListener("change", updateControls);
    });

    $("arch-select").addEventListener("change", () => {
      const mode = getSelectedMode();
      const archKey = $("arch-select").value;
      const showFold = mode === "outlet_disjoint" && archKey !== "top3_consensus";
      $("fold-wrap").style.display = showFold ? "flex" : "none";
      $("controls-row").className = showFold ? "controls-row with-fold" : "controls-row";
      renderSpecsAndNotes(mode, archKey);
      updateStaleBanner();
    });

    $("fold-select").addEventListener("change", () => {
      renderSpecsAndNotes(getSelectedMode(), $("arch-select").value);
      updateStaleBanner();
    });

    const dz = $("dropzone");
    const fi = $("file-input");
    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fi.click();
      }
    });
    fi.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) handleFile(e.target.files[0]);
    });
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
    });

    window.addEventListener("paste", (e) => {
      const items = e.clipboardData ? e.clipboardData.items : [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          handleFile(item.getAsFile());
          break;
        }
      }
    });

    $("replace-btn").addEventListener("click", () => fi.click());
    $("predict-btn").addEventListener("click", runPrediction);
    $("clear-btn").addEventListener("click", clearImage);
    $("theme-toggle").addEventListener("click", toggleTheme);
    $("clear-cache-btn").addEventListener("click", clearWeightCache);

    $("copy-bib-btn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("bibtex-block").textContent);
        $("copy-bib-label").textContent = "Copied";
        setTimeout(() => { $("copy-bib-label").textContent = "Copy"; }, 1800);
      } catch {
        setStatus("Clipboard copy blocked by browser permissions.", { isError: true });
      }
    });

    syncThemeButton();
    updateControls();
    initStaticData();
    refreshCacheSummary();
  }

  document.addEventListener("DOMContentLoaded", wireUi);
})();
