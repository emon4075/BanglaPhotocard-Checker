(() => {
  "use strict";

  const HF_USERNAME = "emon4075";
  const IMAGE_SIZE = 224;
  const RESIZE_SHORT = 255; // int(224 * 1.14), matches bfc_common.build_transforms
  const IMAGENET_MEAN = [0.485, 0.456, 0.406];
  const IMAGENET_STD = [0.229, 0.224, 0.225];
  const CACHE_NAME = "banglafakecard-onnx-v1";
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

  const ARCH = {
    densenet121: {
      repo: `${HF_USERNAME}/banglafakecard-densenet121`,
      label: "DenseNet-121",
      family: "CNN",
      paramsM: 6.96,
      gflops: 2.87,
      outlet_disjoint: {
        rank: 1, folds: [0, 1, 2, 3, 4], macroF1: 0.697, macroF1Sd: 0.149,
        balAcc: 0.706, auc: 0.765, ci: "[0.558, 0.820]",
        t1: "71.5%", t2: "75.9%", t3: "29.8%",
        summary: "Leads outlet-disjoint macro-F1 at 0.697 with 6.96M parameters, clearing the 0.682 colour-histogram baseline. Fold scores vary across splits (0.470 on Fold 1 up to 0.886 on Fold 4), and recall on unbranded Tier-3 cards is 29.8%.",
      },
      random: {
        rank: 1, folds: [0], acc: "97.1%", macroF1: "0.9712", auc: "0.9943", gap: "26.8%",
        summary: "Highest accuracy under the 70/15/15 random split at 97.1%. About 26.8 percentage points of that score come from outlet mastheads and image resolution cues that do not carry over to unseen outlets.",
      },
    },
    resnet50: {
      repo: `${HF_USERNAME}/banglafakecard-resnet50`,
      label: "ResNet-50",
      family: "CNN",
      paramsM: 23.51,
      gflops: 4.11,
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
      outlet_disjoint: {
        rank: 3, folds: [0, 1, 2, 3, 4], macroF1: 0.677, macroF1Sd: 0.134,
        balAcc: 0.687, auc: 0.756, ci: "[0.564, 0.782]",
        t1: "75.7%", t2: "67.1%", t3: "33.0%",
        summary: "Strongest vision transformer in the benchmark, reaching 75.7% recall on authentic cards (Tier 1) and 33.0% on unbranded fakes (Tier 3). Its 0.677 macro-F1 sits just below the 0.682 colour-histogram baseline.",
      },
      random: {
        rank: 3, folds: [0], acc: "95.6%", macroF1: "0.9560", auc: "0.9945", gap: "27.0%",
        summary: "Reaches the highest random-split ROC-AUC (0.9945) and ties ResNet-50 at 95.60% accuracy and macro-F1. Its accuracy drops 27.0 points on held-out outlets.",
      },
    },
    efficientnet_b0: {
      repo: `${HF_USERNAME}/banglafakecard-efficientnet-b0`,
      label: "EfficientNet-B0",
      family: "CNN",
      paramsM: 4.01,
      gflops: 0.40,
      random: {
        rank: 2, folds: [0], acc: "96.3%", macroF1: "0.9628", auc: "0.9944", gap: "30.9%",
        summary: "Lightest model in the suite at 4.01M parameters (~16 MB ONNX), reaching 96.3% accuracy on seen outlets. On unseen outlets its score drops 30.9 points to 0.639 macro-F1.",
      },
    },
  };

  const MODE_OPTIONS = {
    outlet_disjoint: [
      { key: "densenet121", text: "DenseNet-121 (5-fold, 0.697 F1)" },
      { key: "resnet50", text: "ResNet-50 (5-fold, 0.695 F1)" },
      { key: "swin_tiny", text: "Swin-Tiny (5-fold, 0.677 F1)" },
      { key: "top3_consensus", text: "Top-3 consensus (15 models)" },
    ],
    random: [
      { key: "densenet121", text: "DenseNet-121 (random, 97.1% acc)" },
      { key: "efficientnet_b0", text: "EfficientNet-B0 (random, 96.3% acc)" },
      { key: "swin_tiny", text: "Swin-Tiny (random, 95.6% acc)" },
      { key: "top3_consensus", text: "Top-3 consensus (3 models)" },
    ],
    compare: [
      { key: "compare_all", text: "All top-3 models across both protocols" },
    ],
  };

  const DECISION_GUIDE = [
    {
      Goal: "Checking a card from a new or unfamiliar outlet",
      Protocol: "Outlet-disjoint",
      Model: "DenseNet-121 (5-fold) or Top-3 consensus",
      Notes: "Holds out full parody pairs and trains with ResolutionJitter. Clears the 0.682 colour-histogram baseline.",
    },
    {
      Goal: "Steady performance across unseen outlets or ranking by AUC",
      Protocol: "Outlet-disjoint",
      Model: "ResNet-50 (5-fold)",
      Notes: "Lowest cross-fold standard deviation (0.048) and highest AUC (0.792). Tied with DenseNet-121 in macro-F1 (p = 0.966).",
    },
    {
      Goal: "Comparing transformer behavior against CNNs",
      Protocol: "Outlet-disjoint",
      Model: "Swin-Tiny (5-fold)",
      Notes: "Top transformer (0.677 macro-F1) with 75.7% recall on authentic cards.",
    },
    {
      Goal: "Testing cards from the 19 outlets in BanglaFakeCard",
      Protocol: "Random split",
      Model: "DenseNet-121 or EfficientNet-B0",
      Notes: "Reaches 96.3% to 97.1% accuracy, though 26.8 to 30.9 points depend on outlet mastheads and resolution.",
    },
    {
      Goal: "Inspecting how random splits inflate confidence",
      Protocol: "Compare both",
      Model: "All top-3 models",
      Notes: "Scores the same uploaded image under both protocols at once.",
    },
  ];

  const sessionPool = new Map();
  let currentImageEl = null;
  let currentFileLabel = "";
  let isBusy = false;

  const $ = (id) => document.getElementById(id);

  const ICONS = {
    real: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>`,
    fake: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
    file: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>`,
    ruler: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.41 2.41 0 0 1 0-3.4l2.6-2.6a2.41 2.41 0 0 1 3.4 0Z"/><path d="m14.5 12.5 2-2"/><path d="m11.5 9.5 2-2"/><path d="m8.5 6.5 2-2"/><path d="m17.5 15.5 2-2"/></svg>`,
    empty: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>`,
  };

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

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function setStatus(msg, isError = false, isLoading = false) {
    const bar = $("status-bar");
    const txt = $("status-text");
    if (!msg) {
      bar.className = "status-bar";
      txt.textContent = "";
      return;
    }
    const classes = ["status-bar", "visible"];
    if (isError) classes.push("error");
    if (isLoading) classes.push("loading");
    bar.className = classes.join(" ");
    txt.textContent = msg;
  }

  function getSelectedMode() {
    const checked = document.querySelector('input[name="mode"]:checked');
    return checked ? checked.value : "outlet_disjoint";
  }

  function renderProtocolGuide(mode) {
    const el = $("protocol-guide");
    if (mode === "outlet_disjoint") {
      el.innerHTML = `<p>Training keeps entire news outlets and their parody pairs (such as Kaler Kontho and Baler Kontho) out of the test fold, and applies <code>ResolutionJitter</code> so models cannot rely on image size. On unseen outlets, top models reach 0.677 to 0.697 macro-F1, close to the 0.682 colour-histogram baseline, and recall on unbranded generic fakes drops to 25.5% to 33.0%.</p>`;
    } else if (mode === "random") {
      el.innerHTML = `<p>Trained on a 70/15/15 random split where images from all 19 outlets appear in both training and testing. Accuracy reaches 95.6% to 97.1%, largely because models memorize outlet mastheads and image dimensions (a metadata tree reading zero pixels reaches 91.8% to 93.8%). Use this option for cards from those 19 outlets or to see how much a random split inflates scores.</p>`;
    } else {
      el.innerHTML = `<p>Runs the top three outlet-disjoint models (DenseNet-121, ResNet-50, Swin-Tiny; 5 folds each) alongside the top three random-split models (DenseNet-121, EfficientNet-B0, Swin-Tiny) on the same card so you can compare how both setups behave.</p>`;
    }
  }

  function renderArchCard(mode, archKey) {
    const el = $("arch-card");
    if (mode === "compare") {
      el.innerHTML = `
        <div class="metric-chips">
          <span class="chip accent">6 models / ensembles</span>
          <span class="chip">18 ONNX checkpoints total</span>
        </div>
        <p>Compares the outlet-disjoint top 3 (DenseNet-121, ResNet-50, Swin-Tiny) against the random-split top 3 (DenseNet-121, EfficientNet-B0, Swin-Tiny). Note that ResNet-50 ties Swin-Tiny at 95.60% accuracy and F1 under the random split (0.9933 vs. 0.9945 AUC).</p>`;
      return;
    }
    if (archKey === "top3_consensus") {
      if (mode === "outlet_disjoint") {
        el.innerHTML = `
          <div class="metric-chips">
            <span class="chip accent">15 ONNX models (5 folds x 3)</span>
            <span class="chip">Soft-voting average</span>
          </div>
          <p>Averages 5-fold predictions across DenseNet-121, ResNet-50, and Swin-Tiny to reduce single-model variance on unfamiliar outlets.</p>`;
      } else {
        el.innerHTML = `
          <div class="metric-chips">
            <span class="chip accent">3 ONNX models</span>
            <span class="chip">70/15/15 random split</span>
          </div>
          <p>Averages DenseNet-121, EfficientNet-B0, and Swin-Tiny trained on the 70/15/15 random split.</p>`;
      }
      return;
    }

    const spec = ARCH[archKey];
    const p = spec[mode];
    if (mode === "outlet_disjoint") {
      el.innerHTML = `
        <div class="metric-chips">
          <span class="chip accent">Macro-F1: ${p.macroF1.toFixed(3)} ± ${p.macroF1Sd.toFixed(3)}</span>
          <span class="chip">AUC: ${p.auc.toFixed(3)}</span>
          <span class="chip">95% CI: ${p.ci}</span>
          <span class="chip">${spec.paramsM}M params</span>
          <span class="chip">Tier-2: ${p.t2} / Tier-3: ${p.t3}</span>
        </div>
        <p>${escapeHtml(p.summary)}</p>`;
    } else {
      el.innerHTML = `
        <div class="metric-chips">
          <span class="chip accent">Accuracy: ${p.acc}</span>
          <span class="chip">AUC: ${p.auc}</span>
          <span class="chip">Shortcut gap: ${p.gap}</span>
          <span class="chip">${spec.paramsM}M params</span>
        </div>
        <p>${escapeHtml(p.summary)}</p>`;
    }
  }

  function updateControls() {
    const mode = getSelectedMode();
    const select = $("arch-select");
    const opts = MODE_OPTIONS[mode];
    select.innerHTML = opts.map((o) => `<option value="${o.key}">${escapeHtml(o.text)}</option>`).join("");
    select.disabled = mode === "compare";

    const archKey = select.value;
    const showFold = mode === "outlet_disjoint" && archKey !== "top3_consensus";
    $("fold-wrap").style.display = showFold ? "block" : "none";
    $("controls-row").className = showFold ? "controls-row with-fold" : "controls-row";

    renderProtocolGuide(mode);
    renderArchCard(mode, archKey);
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

  async function fetchOnnxBytes(url, labelText) {
    if ("caches" in window) {
      try {
        const cache = await caches.open(CACHE_NAME);
        const cached = await cache.match(url);
        if (cached) {
          setStatus(`Loading cached ${labelText}...`, false, true);
          return await cached.arrayBuffer();
        }
        setStatus(`Downloading ${labelText} from Hugging Face Hub...`, false, true);
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
        await cache.put(url, resp.clone());
        return await resp.arrayBuffer();
      } catch (err) {
        console.warn("CacheStorage fallback:", err);
      }
    }
    setStatus(`Downloading ${labelText} from Hugging Face Hub...`, false, true);
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
    return await resp.arrayBuffer();
  }

  async function getSession(archKey, protocol, fold) {
    const key = `${archKey}/${protocol}/fold${fold}`;
    if (sessionPool.has(key)) {
      const sess = sessionPool.get(key);
      sessionPool.delete(key);
      sessionPool.set(key, sess);
      return sess;
    }
    const url = `https://huggingface.co/${ARCH[archKey].repo}/resolve/main/${protocol}/fold${fold}/model.onnx`;
    const bytes = await fetchOnnxBytes(url, `${ARCH[archKey].label} (${protocol} fold ${fold})`);
    setStatus(`Starting WebAssembly runtime for ${ARCH[archKey].label} fold ${fold}...`, false, true);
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

  async function scoreModel(archKey, protocol, fold, inputTensor) {
    const sess = await getSession(archKey, protocol, fold);
    setStatus(`Scoring ${ARCH[archKey].label} (${protocol} fold ${fold})...`, false, true);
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

  function verdictCardHtml(title, pReal, pFake, subtitle, sdFake = null) {
    const isFake = pFake >= 0.5;
    const conf = Math.max(pReal, pFake);
    const margin = Math.abs(pFake - pReal);
    const strength = margin >= 0.5 ? "High confidence" : margin >= 0.2 ? "Moderate confidence" : "Borderline";
    const sdStr = sdFake !== null ? ` (fold SD: ±${(sdFake * 100).toFixed(1)}%)` : "";
    return `
      <div class="verdict-card ${isFake ? "fake" : "real"} animate-in">
        <div class="verdict-top">
          <span class="verdict-title">${isFake ? ICONS.fake : ICONS.real}<span>${escapeHtml(title)}</span></span>
          <span class="verdict-badge">${strength}</span>
        </div>
        <div class="verdict-main">${isFake ? "Fabricated (Fake)" : "Authentic (Real)"} (${(conf * 100).toFixed(1)}%)</div>
        <div class="verdict-sub">P(Real): <b>${(pReal * 100).toFixed(1)}%</b>, P(Fake): <b>${(pFake * 100).toFixed(1)}%</b>${sdStr}</div>
        <div class="verdict-note">${escapeHtml(subtitle)}</div>
      </div>`;
  }

  function resolutionDiagnosticsHtml(imgEl) {
    const w = imgEl.naturalWidth || imgEl.width;
    const h = imgEl.naturalHeight || imgEl.height;
    const minSide = Math.min(w, h);
    const aspect = (w / Math.max(h, 1)).toFixed(2);
    let bandNote;
    if (minSide < 478) {
      bandNote = `Because the short side (${minSide} px) is under 478 px, it falls in the low-resolution range where authentic cards cluster in BanglaFakeCard (206 to 526 px; no fake card in the dataset is below 478 px). Outlet-disjoint models trained with ResolutionJitter to reduce reliance on scale cues.`;
    } else if (minSide <= 526) {
      bandNote = `The short side (${minSide} px) sits in the 478 to 526 px overlap zone shared by both real and fake cards in the dataset.`;
    } else {
      bandNote = `Cards wider than 526 px on the short side come mostly from fake outlets in BanglaFakeCard. Outlet-disjoint training uses ResolutionJitter to limit resampling cues.`;
    }
    return `
      <div class="info-box animate-in">
        <div class="diag-head">
          ${ICONS.ruler}
          <p><b>Image dimensions:</b> <code>${w} x ${h} px</code> (aspect ratio <code>${aspect}</code>), resized to <code>${RESIZE_SHORT} px</code> on the short side and center-cropped to <code>${IMAGE_SIZE} x ${IMAGE_SIZE} px</code>.</p>
        </div>
        <p>${bandNote}</p>
      </div>`;
  }

  function renderTable(container, rows, options = {}) {
    const { wrapCols = new Set(), numCols = new Set(), voteCol = null } = options;
    if (!rows || rows.length === 0) {
      container.innerHTML = `<p style="margin:0;padding:12px;color:#64748b;font-size:0.88rem;">No rows to display.</p>`;
      return;
    }
    const cols = Object.keys(rows[0]);
    const head = cols.map((c) => `<th class="${numCols.has(c) ? "num" : ""}">${escapeHtml(c)}</th>`).join("");
    const body = rows.map((r) => {
      const cells = cols.map((c) => {
        if (voteCol && c === voteCol) {
          const isFake = String(r[c]).toLowerCase() === "fake";
          return `<td><span class="vote-pill ${isFake ? "fake" : "real"}">${escapeHtml(r[c])}</span></td>`;
        }
        const classes = [];
        if (wrapCols.has(c)) classes.push("wrap");
        if (numCols.has(c)) classes.push("num");
        const clsAttr = classes.length ? ` class="${classes.join(" ")}"` : "";
        return `<td${clsAttr}>${escapeHtml(r[c])}</td>`;
      }).join("");
      return `<tr>${cells}</tr>`;
    }).join("");
    container.innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function updateProbBars(pReal, pFake) {
    $("prob-section").style.display = "block";
    $("prob-real-text").textContent = `${(pReal * 100).toFixed(1)}%`;
    $("prob-fake-text").textContent = `${(pFake * 100).toFixed(1)}%`;
    $("prob-real-bar").style.width = "0%";
    $("prob-fake-bar").style.width = "0%";
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        $("prob-real-bar").style.width = `${(pReal * 100).toFixed(1)}%`;
        $("prob-fake-bar").style.width = `${(pFake * 100).toFixed(1)}%`;
      });
    });
  }

  async function runPrediction() {
    if (!currentImageEl) {
      setStatus("Upload or paste an image first.", true);
      return;
    }
    if (isBusy) return;
    isBusy = true;
    $("predict-btn").disabled = true;

    try {
      const mode = getSelectedMode();
      const archKey = $("arch-select").value;
      const foldChoice = $("fold-select").value;
      const inputTensor = preprocessImage(currentImageEl);
      const numericCols = new Set(["P(Real)", "P(Fake)", "Folds"]);

      if (mode === "compare") {
        const rows = [];
        const odFakes = [];
        const rndFakes = [];

        for (const aKey of ["densenet121", "resnet50", "swin_tiny"]) {
          const foldFakes = [];
          for (let f = 0; f < 5; f++) {
            const [, pFake] = await scoreModel(aKey, "outlet_disjoint", f, inputTensor);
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
          const [pReal, pFake] = await scoreModel(aKey, "random", 0, inputTensor);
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

        const odMean = mean(odFakes);
        const rndMean = mean(rndFakes);
        const delta = Math.abs(odMean - rndMean);
        $("verdict-area").innerHTML = `
          <div class="verdict-grid">
            ${verdictCardHtml("Outlet-disjoint top-3 consensus", 1 - odMean, odMean, "Unseen outlets with ResolutionJitter", std(odFakes))}
            ${verdictCardHtml("Random-split top-3 consensus", 1 - rndMean, rndMean, "Seen outlets, sensitive to masthead and scale", std(rndFakes))}
          </div>
          <p style="margin:10px 0 0 0;font-size:0.86rem;color:#334155;">
            Difference in P(Fake): <code>${(delta * 100).toFixed(1)}%</code>. A large gap suggests the random-split models are picking up on familiar outlet layouts or resolution cues.
          </p>`;
        updateProbBars(1 - odMean, odMean);
        $("breakdown-section").style.display = "block";
        renderTable($("breakdown-table"), rows, { numCols: numericCols, voteCol: "Vote" });
      } else if (archKey === "top3_consensus") {
        const members = mode === "outlet_disjoint"
          ? ["densenet121", "resnet50", "swin_tiny"]
          : ["densenet121", "efficientnet_b0", "swin_tiny"];
        const rows = [];
        const mFakes = [];
        for (const mKey of members) {
          const folds = ARCH[mKey][mode].folds;
          const foldFakes = [];
          for (const f of folds) {
            const [, pFake] = await scoreModel(mKey, mode, f, inputTensor);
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
        const mFake = mean(mFakes);
        const modeTitle = mode === "outlet_disjoint" ? "Outlet-disjoint" : "Random split";
        $("verdict-area").innerHTML = verdictCardHtml(
          `Top-3 consensus (${modeTitle})`,
          1 - mFake,
          mFake,
          `Averaged across ${members.map((m) => ARCH[m].label).join(", ")}`,
          std(mFakes)
        );
        updateProbBars(1 - mFake, mFake);
        $("breakdown-section").style.display = "block";
        renderTable($("breakdown-table"), rows, { numCols: numericCols, voteCol: "Vote" });
      } else {
        const spec = ARCH[archKey];
        const folds = mode === "outlet_disjoint" && foldChoice !== "ensemble"
          ? [Number(foldChoice)]
          : spec[mode].folds;
        const rows = [];
        const fakes = [];
        for (const f of folds) {
          const [pReal, pFake] = await scoreModel(archKey, mode, f, inputTensor);
          fakes.push(pFake);
          rows.push({
            Fold: `Fold ${f}`,
            "Held-out outlets": mode === "outlet_disjoint" ? FOLD_OUTLETS[f] : "30% stratified test",
            "P(Real)": pReal.toFixed(4),
            "P(Fake)": pFake.toFixed(4),
            Vote: pFake >= 0.5 ? "Fake" : "Real",
          });
        }
        const mFake = mean(fakes);
        const modeTag = mode === "outlet_disjoint" ? "Outlet-disjoint" : "Random split";
        const foldTag = folds.length > 1 ? `${folds.length}-fold ensemble` : `Fold ${folds[0]}`;
        $("verdict-area").innerHTML = verdictCardHtml(
          `${spec.label}, ${modeTag} (${foldTag})`,
          1 - mFake,
          mFake,
          `Model repository: ${spec.repo}`,
          folds.length > 1 ? std(fakes) : null
        );
        updateProbBars(1 - mFake, mFake);
        $("breakdown-section").style.display = "block";
        renderTable($("breakdown-table"), rows, { numCols: numericCols, voteCol: "Vote" });
      }

      $("resolution-area").innerHTML = resolutionDiagnosticsHtml(currentImageEl);
      setStatus("Done (browser WebAssembly inference).");
    } catch (err) {
      console.error(err);
      setStatus(`Inference failed: ${err.message || err}`, true);
    } finally {
      isBusy = false;
      $("predict-btn").disabled = false;
    }
  }

  function loadImageFromSrc(src, label = "Clipboard image") {
    const img = new Image();
    img.onload = () => {
      currentImageEl = img;
      currentFileLabel = label;
      const prev = $("preview-img");
      prev.src = src;
      prev.style.display = "block";
      $("dropzone-hint").style.display = "none";
      const meta = $("file-meta");
      meta.innerHTML = `${ICONS.file}<span>${escapeHtml(currentFileLabel)} (${img.naturalWidth} x ${img.naturalHeight} px)</span>`;
      meta.className = "file-meta visible";
      $("resolution-area").innerHTML = resolutionDiagnosticsHtml(img);
      runPrediction();
    };
    img.onerror = () => setStatus("Could not decode the selected image.", true);
    img.src = src;
  }

  function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setStatus("Choose a valid PNG, JPG, or WebP image.", true);
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => loadImageFromSrc(e.target.result, file.name || "Uploaded image");
    reader.readAsDataURL(file);
  }

  function clearImage() {
    currentImageEl = null;
    currentFileLabel = "";
    $("file-input").value = "";
    $("preview-img").style.display = "none";
    $("preview-img").src = "";
    $("dropzone-hint").style.display = "block";
    $("file-meta").className = "file-meta";
    $("file-meta").textContent = "";
    $("prob-section").style.display = "none";
    $("breakdown-section").style.display = "none";
    $("breakdown-table").innerHTML = "";
    $("resolution-area").innerHTML = "";
    $("verdict-area").innerHTML = `<div class="empty-result"><p class="empty-lead">${ICONS.empty}<span>Upload a photocard on the left to run a check.</span></p><p style="margin:0;">First inference with a model downloads its ONNX weights from Hugging Face Hub and caches them in your browser. Choose Outlet-disjoint for unseen news outlets, Random split for the 19 BanglaFakeCard outlets, or Compare both to inspect protocol differences.</p></div>`;
    setStatus("");
  }

  async function initStaticData() {
    renderTable($("decision-guide-table"), DECISION_GUIDE, { wrapCols: new Set(["Goal", "Notes"]) });
    try {
      const resp = await fetch("data/benchmarks.json");
      const data = await resp.json();
      renderTable($("table1-wrap"), data.table1, {
        numCols: new Set(["macro_f1", "macro_f1_sd", "bal_acc", "bal_acc_sd", "auc", "auc_sd", "accuracy"]),
      });
      renderTable($("ceiling-wrap"), data.ceiling, {
        numCols: new Set(["random_split", "outlet_disjoint", "shortcut_gap"]),
      });
      renderTable($("tier-wrap"), data.tier, {
        numCols: new Set(["Tier 1 (Real)", "Tier 2 (Branded Fake)", "Tier 3 (Unbranded XX)"]),
      });
      renderTable($("complexity-wrap"), data.complexity, {
        numCols: new Set(["params_M", "gflops", "inference_ms"]),
      });
      renderTable($("genre-wrap"), data.genre, {
        numCols: new Set(["BIZ", "CRM", "DIS", "ENT", "HLT", "INT", "POL", "SPT"]),
      });
    } catch (err) {
      console.error("Failed loading benchmarks.json:", err);
    }
  }

  function wireUi() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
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
      $("fold-wrap").style.display = showFold ? "block" : "none";
      $("controls-row").className = showFold ? "controls-row with-fold" : "controls-row";
      renderArchCard(mode, archKey);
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
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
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

    $("predict-btn").addEventListener("click", runPrediction);
    $("clear-btn").addEventListener("click", clearImage);
    $("theme-toggle").addEventListener("click", toggleTheme);
    $("copy-bib-btn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("bibtex-block").textContent);
        $("copy-bib-label").textContent = "Copied";
        setTimeout(() => { $("copy-bib-label").textContent = "Copy BibTeX"; }, 1800);
      } catch {
        setStatus("Clipboard copy blocked by browser permissions.", true);
      }
    });

    syncThemeButton();
    updateControls();
    initStaticData();
  }

  document.addEventListener("DOMContentLoaded", wireUi);
})();
