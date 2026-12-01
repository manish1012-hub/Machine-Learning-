window.ML_SIMULATIONS = (() => {
  // ---------- Shared Canvas Helpers ----------
  function setupCanvas(canvas, w = 620, h = 340) {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function clearCanvas(ctx, w, h) {
    ctx.fillStyle = "#070b16";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    for (let x = 40; x < w; x += 50) {
      ctx.beginPath();
      ctx.moveTo(x, 12);
      ctx.lineTo(x, h - 24);
      ctx.stroke();
    }
    for (let y = 20; y < h - 20; y += 50) {
      ctx.beginPath();
      ctx.moveTo(36, y);
      ctx.lineTo(w - 14, y);
      ctx.stroke();
    }
  }

  function drawAxes(ctx, w, h, xLabel = "x", yLabel = "y", pad = { l: 42, r: 16, t: 16, b: 28 }) {
    ctx.strokeStyle = "rgba(148,163,184,0.45)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, h - pad.b);
    ctx.lineTo(w - pad.r, h - pad.b);
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Inter, sans-serif";
    ctx.fillText(xLabel, w - pad.r - 22, h - 8);
    ctx.fillText(yLabel, 8, pad.t + 12);
  }

  // Deterministic PRNG for repeatable presets
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussianPair(rng) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const r = Math.sqrt(-2.0 * Math.log(u1));
    return [r * Math.cos(2 * Math.PI * u2), r * Math.sin(2 * Math.PI * u2)];
  }

  const PALETTE = ["#38bdf8", "#f472b6", "#34d399", "#fbbf24", "#a78bfa", "#fb7185", "#2dd4bf"];

  // ---------- 1. ML Workflow Simulator ----------
  function renderWorkflow(container) {
    const stages = [
      { name: "1. Frame", detail: "Target: House Price (Regression) | Metric: RMSE", sample: "Goal: Predict price within ±$18k" },
      { name: "2. Collect", detail: "Loaded 1,460 rows × 6 features from housing.csv", sample: "Raw rows: 1460 | Missing: 38 | Dupes: 12" },
      { name: "3. Clean & EDA", detail: "Dropped 12 dupes, median-imputed NaNs, inspected skew", sample: "Clean rows: 1448 | Area corr with Price: r = 0.79" },
      { name: "4. Feature Eng", detail: "Split 80/20, StandardScaler + OneHotEncoder inside Pipeline", sample: "Train: 1158 rows | Test: 290 rows | 14 features" },
      { name: "5. Train", detail: "Fit LinearRegression & RandomForestRegressor on Train", sample: "5-Fold CV RMSE -> Linear: $24.1k | RF: $16.4k" },
      { name: "6. Evaluate", detail: "Evaluated winning RF Pipeline once on held-out Test set", sample: "Test RMSE: $15.9k | R²: 0.89 (Passed!)" },
      { name: "7. Deploy", detail: "Saved pipeline via joblib.dump() -> FastAPI endpoint", sample: "Inference latency: 2.3 ms / request" }
    ];
    let active = 0;

    container.innerHTML = `
      <div class="sim-controls" id="wf-buttons"></div>
      <div class="sim-metrics-panel" id="wf-detail"></div>
    `;
    const btnsEl = container.querySelector("#wf-buttons");
    const detailEl = container.querySelector("#wf-detail");

    function update() {
      btnsEl.innerHTML = stages
        .map((s, i) => `<button class="sim-btn ${i === active ? "active" : ""}" data-idx="${i}">${s.name}</button>`)
        .join("");
      const st = stages[active];
      detailEl.innerHTML = `
        <div class="metric-row"><span>Active Stage</span><span class="metric-val">${st.name}</span></div>
        <div><strong>What happens here:</strong> ${st.detail}</div>
        <div class="formula-box">${st.sample}</div>
        <div style="display:flex;gap:8px;">
          <button class="sim-btn" id="wf-prev" ${active === 0 ? "disabled" : ""}>← Previous</button>
          <button class="sim-btn primary" id="wf-next">${active === stages.length - 1 ? "Restart Cycle" : "Next Stage →"}</button>
        </div>
      `;
      btnsEl.querySelectorAll("button").forEach((b) =>
        b.addEventListener("click", () => {
          active = Number(b.dataset.idx);
          update();
        })
      );
      detailEl.querySelector("#wf-prev").addEventListener("click", () => {
        if (active > 0) active--;
        update();
      });
      detailEl.querySelector("#wf-next").addEventListener("click", () => {
        active = (active + 1) % stages.length;
        update();
      });
    }
    update();
  }

  // ---------- 2. ML Types Simulator ----------
  function renderMlTypes(container) {
    const scenarios = [
      {
        prompt: "Predict exact house price in USD from square footage and neighborhood.",
        answer: "Supervised (Regression)",
        why: "Historical labeled prices exist (y), and the target is continuous."
      },
      {
        prompt: "Group 50,000 e-commerce shoppers into loyalty personas with no pre-existing labels.",
        answer: "Unsupervised (Clustering)",
        why: "No ground-truth cluster labels exist; algorithm discovers natural similarity groups."
      },
      {
        prompt: "Classify 100,000 X-ray scans when radiologists only labeled 500 of them.",
        answer: "Semi-supervised Learning",
        why: "Combines a tiny labeled seed set with a massive unlabeled pool."
      },
      {
        prompt: "Compress 40 correlated sensor readings into 2 orthogonal axes for anomaly plotting.",
        answer: "Unsupervised (Dimensionality Reduction)",
        why: "PCA discovers maximum-variance axes from features X alone without labels."
      }
    ];
    let idx = 0;
    let chosen = null;

    container.innerHTML = `<div id="mltypes-box" class="sim-metrics-panel"></div>`;
    const box = container.querySelector("#mltypes-box");

    function draw() {
      const sc = scenarios[idx];
      const opts = [
        "Supervised (Regression)",
        "Supervised (Classification)",
        "Unsupervised (Clustering)",
        "Unsupervised (Dimensionality Reduction)",
        "Semi-supervised Learning"
      ];
      box.innerHTML = `
        <div class="metric-row"><span>Scenario ${idx + 1} of ${scenarios.length}</span><span class="metric-val">Identify Paradigm</span></div>
        <p style="font-size:0.95rem;font-weight:600;margin:4px 0;">"${sc.prompt}"</p>
        <div style="display:flex;flex-wrap:wrap;gap:8px;">
          ${opts
            .map((o) => {
              let cls = "sim-btn";
              if (chosen === o) cls += o === sc.answer ? " active" : "";
              return `<button class="${cls}" data-opt="${o}">${o}</button>`;
            })
            .join("")}
        </div>
        ${
          chosen
            ? `<div class="intuition-box" style="margin-top:6px;">
                <strong>${chosen === sc.answer ? "Correct!" : "Not quite — Answer: " + sc.answer}</strong><br>${sc.why}
               </div>`
            : ""
        }
        <div><button class="sim-btn primary" id="mlt-next">Next Scenario →</button></div>
      `;
      box.querySelectorAll("[data-opt]").forEach((btn) =>
        btn.addEventListener("click", () => {
          chosen = btn.dataset.opt;
          draw();
        })
      );
      box.querySelector("#mlt-next").addEventListener("click", () => {
        idx = (idx + 1) % scenarios.length;
        chosen = null;
        draw();
      });
    }
    draw();
  }

  // ---------- 3. Data Explorer Simulator ----------
  function renderDataExplorer(container) {
    const columns = [
      { name: "customer_id", sample: "C-1042, C-1043", kind: "Identifier (Drop)", desc: "Unique ID — memorizing IDs causes overfitting." },
      { name: "age", sample: "23, 41, 35", kind: "Numerical (Discrete/Continuous)", desc: "Arithmetic & scaling (StandardScaler) apply cleanly." },
      { name: "annual_income", sample: "$48,500.00", kind: "Numerical (Continuous)", desc: "Right-skewed currency; often check outliers or log-scale." },
      { name: "city", sample: "Delhi, Pune, Goa", kind: "Categorical (Nominal)", desc: "No natural order — use One-Hot Encoding." },
      { name: "plan_tier", sample: "Basic < Pro < Max", kind: "Categorical (Ordinal)", desc: "Ordered ranks — map to 0, 1, 2." },
      { name: "support_chat", sample: "\"App crashed at login...\"", kind: "Unstructured Text", desc: "Needs tokenization / TF-IDF / Embeddings before tabular ML." }
    ];
    let sel = 1;
    container.innerHTML = `<div id="de-wrap"></div>`;
    const wrap = container.querySelector("#de-wrap");

    function draw() {
      const c = columns[sel];
      wrap.innerHTML = `
        <div class="sim-controls">
          ${columns
            .map((col, i) => `<button class="sim-btn ${i === sel ? "active" : ""}" data-i="${i}">${col.name}</button>`)
            .join("")}
        </div>
        <div class="sim-metrics-panel">
          <div class="metric-row"><span>Column Name</span><span class="metric-val">${c.name}</span></div>
          <div class="metric-row"><span>Sample Values</span><span class="mono">${c.sample}</span></div>
          <div class="metric-row"><span>Data Classification</span><span class="metric-val">${c.kind}</span></div>
          <div><strong>ML Handling Rule:</strong> ${c.desc}</div>
        </div>
      `;
      wrap.querySelectorAll("button").forEach((b) =>
        b.addEventListener("click", () => {
          sel = Number(b.dataset.i);
          draw();
        })
      );
    }
    draw();
  }

  // ---------- 4. Pandas Operations Sandbox ----------
  function renderPandasOps(container) {
    const rows = [
      { id: 1, name: "Aarav", dept: "CS", gpa: 9.1, credits: 24 },
      { id: 2, name: "Diya", dept: "AI", gpa: 8.8, credits: 22 },
      { id: 3, name: "Kabir", dept: "CS", gpa: 7.4, credits: 20 },
      { id: 4, name: "Meera", dept: "DS", gpa: 9.4, credits: 24 },
      { id: 5, name: "Rohan", dept: "AI", gpa: 6.9, credits: 18 },
      { id: 6, name: "Sana", dept: "DS", gpa: 8.5, credits: 22 }
    ];
    let minGpa = 7.0;
    let mode = "filter"; // filter | groupby

    container.innerHTML = `
      <div class="sim-controls">
        <button class="sim-btn active" id="pd-m-filter">Filter: df[df["gpa"] &gt;= min]</button>
        <button class="sim-btn" id="pd-m-group">df.groupby("dept")["gpa"].mean()</button>
        <label class="sim-control">Min GPA: <input id="pd-gpa" type="range" min="6.5" max="9.5" step="0.5" value="7.0" /><span id="pd-gpa-val" class="mono">7.0</span></label>
      </div>
      <div id="pd-out"></div>
    `;
    const out = container.querySelector("#pd-out");
    const btnF = container.querySelector("#pd-m-filter");
    const btnG = container.querySelector("#pd-m-group");
    const gpaEl = container.querySelector("#pd-gpa");
    const gpaVal = container.querySelector("#pd-gpa-val");

    function render() {
      btnF.classList.toggle("active", mode === "filter");
      btnG.classList.toggle("active", mode === "groupby");
      gpaVal.textContent = minGpa.toFixed(1);
      const filtered = rows.filter((r) => r.gpa >= minGpa);
      if (mode === "filter") {
        out.innerHTML = `
          <div class="formula-box">df[df["gpa"] >= ${minGpa.toFixed(1)}]  # shape: (${filtered.length}, 4)</div>
          <div class="comparison-table-wrap"><table class="note-table">
            <thead><tr><th>id</th><th>name</th><th>dept</th><th>gpa</th><th>credits</th></tr></thead>
            <tbody>${filtered.map((r) => `<tr><td>${r.id}</td><td>${r.name}</td><td>${r.dept}</td><td>${r.gpa}</td><td>${r.credits}</td></tr>`).join("")}</tbody>
          </table></div>`;
      } else {
        const groups = {};
        filtered.forEach((r) => {
          groups[r.dept] = groups[r.dept] || [];
          groups[r.dept].push(r.gpa);
        });
        const summary = Object.entries(groups).map(([dept, arr]) => ({
          dept,
          count: arr.length,
          mean: (arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(2)
        }));
        out.innerHTML = `
          <div class="formula-box">filtered.groupby("dept")["gpa"].agg(["count", "mean"])</div>
          <div class="comparison-table-wrap"><table class="note-table">
            <thead><tr><th>dept</th><th>count</th><th>mean_gpa</th></tr></thead>
            <tbody>${summary.map((s) => `<tr><td>${s.dept}</td><td>${s.count}</td><td>${s.mean}</td></tr>`).join("")}</tbody>
          </table></div>`;
      }
    }
    btnF.addEventListener("click", () => { mode = "filter"; render(); });
    btnG.addEventListener("click", () => { mode = "groupby"; render(); });
    gpaEl.addEventListener("input", () => { minGpa = Number(gpaEl.value); render(); });
    render();
  }

  // ---------- 5. Data Cleaning Lab ----------
  function renderDataCleaning(container) {
    const baseData = [24, 27, 29, 30, 31, 32, 33, 35, 36, 38, null, null, 29, 145];
    let imputeMode = "none"; // none | drop | mean | median
    let removeOutliers = false;
    let removeDupes = false;

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">Missing (2 NaNs):
          <select id="dc-impute">
            <option value="none">Keep NaNs (Broken)</option>
            <option value="drop">Drop NaNs</option>
            <option value="mean">Mean Impute</option>
            <option value="median">Median Impute</option>
          </select>
        </label>
        <label class="sim-control"><input type="checkbox" id="dc-dupes" /> Drop Duplicate (29)</label>
        <label class="sim-control"><input type="checkbox" id="dc-out" /> Remove IQR Outliers (145)</label>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="dc-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="dc-stats"></div>
      </div>
    `;
    const canvas = container.querySelector("#dc-canvas");
    const statsEl = container.querySelector("#dc-stats");

    function compute() {
      let arr = [...baseData];
      if (removeDupes) {
        let seen29 = false;
        arr = arr.filter((v) => {
          if (v === 29) {
            if (seen29) return false;
            seen29 = true;
          }
          return true;
        });
      }
      const valid = arr.filter((v) => v !== null).sort((a, b) => a - b);
      const rawMean = valid.reduce((a, b) => a + b, 0) / valid.length;
      const rawMedian = valid[Math.floor(valid.length / 2)];

      if (imputeMode === "drop") arr = arr.filter((v) => v !== null);
      else if (imputeMode === "mean") arr = arr.map((v) => (v === null ? Number(rawMean.toFixed(1)) : v));
      else if (imputeMode === "median") arr = arr.map((v) => (v === null ? rawMedian : v));

      let cleanNums = arr.filter((v) => v !== null).sort((a, b) => a - b);
      if (removeOutliers && cleanNums.length >= 4) {
        const q1 = cleanNums[Math.floor(cleanNums.length * 0.25)];
        const q3 = cleanNums[Math.floor(cleanNums.length * 0.75)];
        const iqr = q3 - q1;
        cleanNums = cleanNums.filter((v) => v >= q1 - 1.5 * iqr && v <= q3 + 1.5 * iqr);
      }

      const nansLeft = arr.filter((v) => v === null).length;
      const mean = cleanNums.reduce((a, b) => a + b, 0) / cleanNums.length;
      const median = cleanNums[Math.floor(cleanNums.length / 2)];
      const std = Math.sqrt(cleanNums.reduce((s, v) => s + (v - mean) ** 2, 0) / cleanNums.length);

      const { ctx, w, h } = setupCanvas(canvas, 560, 290);
      clearCanvas(ctx, w, h);
      drawAxes(ctx, w, h, "Value", "Count");

      // Plot dot strip + mean/median lines
      const maxVal = Math.max(150, ...cleanNums);
      const toX = (v) => 52 + (v / maxVal) * (w - 80);

      cleanNums.forEach((v, idx) => {
        const x = toX(v);
        const y = h - 65 - (idx % 4) * 26;
        ctx.fillStyle = v > 100 ? "#f43f5e" : "#38bdf8";
        ctx.beginPath();
        ctx.arc(x, y, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#e2e8f0";
        ctx.font = "10px JetBrains Mono, monospace";
        ctx.fillText(String(v), x - 8, y - 11);
      });

      // Mean & Median vertical markers
      const mx = toX(mean);
      const mdx = toX(median);
      ctx.strokeStyle = "#f59e0b";
      ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.moveTo(mx, 20); ctx.lineTo(mx, h - 28); ctx.stroke();
      ctx.strokeStyle = "#10b981";
      ctx.beginPath(); ctx.moveTo(mdx, 20); ctx.lineTo(mdx, h - 28); ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#f59e0b"; ctx.fillText(`Mean=${mean.toFixed(1)}`, mx + 4, 34);
      ctx.fillStyle = "#10b981"; ctx.fillText(`Median=${median.toFixed(1)}`, mdx + 4, 50);

      statsEl.innerHTML = `
        <div class="metric-row"><span>Status</span><span class="metric-val" style="color:${nansLeft ? "#f43f5e" : "#10b981"}">${nansLeft ? nansLeft + " NaNs Left!" : "Model-Ready"}</span></div>
        <div class="metric-row"><span>Row Count</span><span class="metric-val">${cleanNums.length}</span></div>
        <div class="metric-row"><span>Mean</span><span class="metric-val">${mean.toFixed(2)}</span></div>
        <div class="metric-row"><span>Median</span><span class="metric-val">${median.toFixed(2)}</span></div>
        <div class="metric-row"><span>Std Dev</span><span class="metric-val">${std.toFixed(2)}</span></div>
        <p class="sim-caption">Notice how outlier 145 pulls Mean far above Median until removed!</p>
      `;
    }

    container.querySelector("#dc-impute").addEventListener("change", (e) => { imputeMode = e.target.value; compute(); });
    container.querySelector("#dc-dupes").addEventListener("change", (e) => { removeDupes = e.target.checked; compute(); });
    container.querySelector("#dc-out").addEventListener("change", (e) => { removeOutliers = e.target.checked; compute(); });
    compute();
  }

  // ---------- 6. EDA Statistical Explorer ----------
  function renderEdaStats(container) {
    let skew = 0;
    let spread = 1.0;

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">Skewness: <input id="eda-skew" type="range" min="-2" max="2" step="0.2" value="0" /><span id="eda-skew-v" class="mono">0.0</span></label>
        <label class="sim-control">Spread (Std): <input id="eda-std" type="range" min="0.5" max="2.0" step="0.1" value="1.0" /><span id="eda-std-v" class="mono">1.0</span></label>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="eda-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="eda-stats"></div>
      </div>
    `;
    const canvas = container.querySelector("#eda-canvas");
    const statsEl = container.querySelector("#eda-stats");

    function update() {
      container.querySelector("#eda-skew-v").textContent = skew.toFixed(1);
      container.querySelector("#eda-std-v").textContent = spread.toFixed(1);

      const rng = mulberry32(42);
      const samples = [];
      for (let i = 0; i < 400; i++) {
        const [z] = gaussianPair(rng);
        let val = 50 + z * 10 * spread;
        if (skew > 0) val += Math.exp(z * 0.55 * skew) * 8 * skew;
        if (skew < 0) val -= Math.exp(-z * 0.55 * (-skew)) * 8 * (-skew);
        samples.push(Math.max(5, Math.min(115, val)));
      }
      samples.sort((a, b) => a - b);
      const mean = samples.reduce((a, b) => a + b, 0) / samples.length;
      const median = samples[Math.floor(samples.length / 2)];
      const q1 = samples[Math.floor(samples.length * 0.25)];
      const q3 = samples[Math.floor(samples.length * 0.75)];
      const std = Math.sqrt(samples.reduce((s, v) => s + (v - mean) ** 2, 0) / samples.length);

      const { ctx, w, h } = setupCanvas(canvas, 560, 290);
      clearCanvas(ctx, w, h);
      drawAxes(ctx, w, h, "Feature Value", "Freq");

      const bins = 20;
      const counts = new Array(bins).fill(0);
      samples.forEach((v) => {
        const bi = Math.min(bins - 1, Math.max(0, Math.floor(((v - 5) / 110) * bins)));
        counts[bi]++;
      });
      const maxC = Math.max(...counts, 1);
      const bw = (w - 80) / bins;
      counts.forEach((c, i) => {
        const bh = (c / maxC) * (h - 70);
        ctx.fillStyle = "rgba(99, 102, 241, 0.72)";
        ctx.fillRect(48 + i * bw, h - 28 - bh, bw - 3, bh);
      });

      const toX = (v) => 48 + ((v - 5) / 110) * (w - 80);
      ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(toX(mean), 18); ctx.lineTo(toX(mean), h - 28); ctx.stroke();
      ctx.strokeStyle = "#10b981";
      ctx.beginPath(); ctx.moveTo(toX(median), 18); ctx.lineTo(toX(median), h - 28); ctx.stroke();

      ctx.fillStyle = "#f59e0b"; ctx.fillText(`Mean: ${mean.toFixed(1)}`, toX(mean) + 4, 30);
      ctx.fillStyle = "#10b981"; ctx.fillText(`Median: ${median.toFixed(1)}`, toX(median) + 4, 46);

      const regime = Math.abs(mean - median) < 1.2 ? "Symmetric (~Normal)" : mean > median ? "Right-Skewed (+)" : "Left-Skewed (-)";
      statsEl.innerHTML = `
        <div class="metric-row"><span>Shape</span><span class="metric-val">${regime}</span></div>
        <div class="metric-row"><span>Mean vs Median</span><span class="metric-val">${mean.toFixed(1)} vs ${median.toFixed(1)}</span></div>
        <div class="metric-row"><span>Std Dev</span><span class="metric-val">${std.toFixed(2)}</span></div>
        <div class="metric-row"><span>IQR (Q3 - Q1)</span><span class="metric-val">${(q3 - q1).toFixed(1)}</span></div>
      `;
    }
    container.querySelector("#eda-skew").addEventListener("input", (e) => { skew = Number(e.target.value); update(); });
    container.querySelector("#eda-std").addEventListener("input", (e) => { spread = Number(e.target.value); update(); });
    update();
  }

  // ---------- 7. Visualization Lab (Matplotlib / Seaborn) ----------
  function renderVizLab(container) {
    let chart = "scatter";
    container.innerHTML = `
      <div class="sim-controls">
        <button class="sim-btn active" data-c="scatter">Scatter (sns.scatterplot)</button>
        <button class="sim-btn" data-c="box">Boxplot (sns.boxplot)</button>
        <button class="sim-btn" data-c="heatmap">Corr Heatmap (sns.heatmap)</button>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="viz-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="viz-info"></div>
      </div>
    `;
    const canvas = container.querySelector("#viz-canvas");
    const info = container.querySelector("#viz-info");

    function draw() {
      container.querySelectorAll("[data-c]").forEach((b) => b.classList.toggle("active", b.dataset.c === chart));
      const { ctx, w, h } = setupCanvas(canvas, 560, 300);
      clearCanvas(ctx, w, h);

      if (chart === "scatter") {
        drawAxes(ctx, w, h, "Area (sqft)", "Price ($k)");
        const rng = mulberry32(99);
        for (let i = 0; i < 45; i++) {
          const x = 0.1 + rng() * 0.8;
          const cat = i % 2;
          const y = 0.15 + 0.65 * x + (cat ? 0.1 : -0.05) + (rng() - 0.5) * 0.15;
          ctx.fillStyle = cat ? "#38bdf8" : "#f472b6";
          ctx.beginPath();
          ctx.arc(55 + x * (w - 90), h - 35 - y * (h - 70), 5.5, 0, Math.PI * 2);
          ctx.fill();
        }
        info.innerHTML = `
          <div class="metric-row"><span>Plot Type</span><span class="metric-val">Scatter Plot</span></div>
          <div>Use to inspect linear/non-linear relationships between 2 numeric features, colored by <code>hue</code>.</div>
          <div class="formula-box">sns.scatterplot(x="area", y="price", hue="city")</div>
        `;
      } else if (chart === "box") {
        drawAxes(ctx, w, h, "Category", "Score");
        const boxes = [
          { label: "Group A", min: 25, q1: 40, med: 52, q3: 65, max: 82, out: [94], col: "#38bdf8" },
          { label: "Group B", min: 35, q1: 55, med: 68, q3: 78, max: 90, out: [18], col: "#34d399" },
          { label: "Group C", min: 15, q1: 28, med: 36, q3: 48, max: 62, out: [88], col: "#f472b6" }
        ];
        boxes.forEach((b, i) => {
          const cx = 130 + i * 145;
          const toY = (v) => h - 32 - (v / 100) * (h - 60);
          ctx.strokeStyle = b.col; ctx.lineWidth = 2;
          ctx.beginPath(); ctx.moveTo(cx, toY(b.max)); ctx.lineTo(cx, toY(b.min)); ctx.stroke();
          ctx.fillStyle = b.col + "44";
          ctx.fillRect(cx - 28, toY(b.q3), 56, toY(b.q1) - toY(b.q3));
          ctx.strokeRect(cx - 28, toY(b.q3), 56, toY(b.q1) - toY(b.q3));
          ctx.beginPath(); ctx.moveTo(cx - 28, toY(b.med)); ctx.lineTo(cx + 28, toY(b.med)); ctx.stroke();
          b.out.forEach((o) => {
            ctx.fillStyle = "#f43f5e";
            ctx.beginPath(); ctx.arc(cx, toY(o), 5, 0, Math.PI * 2); ctx.fill();
          });
          ctx.fillStyle = "#e2e8f0"; ctx.fillText(b.label, cx - 22, h - 12);
        });
        info.innerHTML = `
          <div class="metric-row"><span>Plot Type</span><span class="metric-val">Boxplot</span></div>
          <div>Displays Q1, Median, Q3, whiskers, and red outlier dots across groups.</div>
          <div class="formula-box">sns.boxplot(x="group", y="score", data=df)</div>
        `;
      } else {
        const cols = ["Area", "Rooms", "Age", "Price"];
        const mat = [
          [1.0, 0.82, -0.35, 0.89],
          [0.82, 1.0, -0.22, 0.74],
          [-0.35, -0.22, 1.0, -0.48],
          [0.89, 0.74, -0.48, 1.0]
        ];
        const cell = 54, ox = 150, oy = 36;
        mat.forEach((row, r) =>
          row.forEach((val, c) => {
            ctx.fillStyle = val >= 0 ? `rgba(56, 189, 248, ${0.15 + val * 0.75})` : `rgba(244, 63, 94, ${0.15 + (-val) * 0.75})`;
            ctx.fillRect(ox + c * cell, oy + r * cell, cell - 3, cell - 3);
            ctx.fillStyle = "#f8fafc";
            ctx.font = "12px JetBrains Mono, monospace";
            ctx.fillText(val.toFixed(2), ox + c * cell + 10, oy + r * cell + 31);
          })
        );
        cols.forEach((name, i) => {
          ctx.fillStyle = "#cbd5e1";
          ctx.fillText(name, ox + i * cell + 8, oy - 10);
          ctx.fillText(name, ox - 52, oy + i * cell + 31);
        });
        info.innerHTML = `
          <div class="metric-row"><span>Plot Type</span><span class="metric-val">Correlation Heatmap</span></div>
          <div>Spots strong predictors (Area-Price: +0.89) and multicollinearity (Area-Rooms: +0.82).</div>
          <div class="formula-box">sns.heatmap(df.corr(), annot=True, cmap="coolwarm")</div>
        `;
      }
    }
    container.querySelectorAll("[data-c]").forEach((b) =>
      b.addEventListener("click", () => { chart = b.dataset.c; draw(); })
    );
    draw();
  }

  // ---------- 8. Supervised Intro ----------
  function renderSupervisedIntro(container) {
    let task = "regression";
    container.innerHTML = `
      <div class="sim-controls">
        <button class="sim-btn active" id="si-reg">Regression (Continuous y)</button>
        <button class="sim-btn" id="si-cls">Classification (Discrete y)</button>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="si-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="si-info"></div>
      </div>
    `;
    const canvas = container.querySelector("#si-canvas");
    const info = container.querySelector("#si-info");

    function draw() {
      container.querySelector("#si-reg").classList.toggle("active", task === "regression");
      container.querySelector("#si-cls").classList.toggle("active", task === "classification");
      const { ctx, w, h } = setupCanvas(canvas, 560, 290);
      clearCanvas(ctx, w, h);
      drawAxes(ctx, w, h, "Feature x", task === "regression" ? "Price y" : "Feature x2");

      const rng = mulberry32(17);
      if (task === "regression") {
        for (let i = 0; i < 24; i++) {
          const x = 0.08 + i * 0.036;
          const y = 0.18 + 0.7 * x + (rng() - 0.5) * 0.14;
          ctx.fillStyle = "#38bdf8";
          ctx.beginPath();
          ctx.arc(52 + x * (w - 90), h - 32 - y * (h - 65), 5, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(52 + 0.05 * (w - 90), h - 32 - (0.18 + 0.7 * 0.05) * (h - 65));
        ctx.lineTo(52 + 0.95 * (w - 90), h - 32 - (0.18 + 0.7 * 0.95) * (h - 65));
        ctx.stroke();
        info.innerHTML = `
          <div class="metric-row"><span>Output y</span><span class="metric-val">Real Number</span></div>
          <div>Fits a continuous function through points. Evaluated by MAE, RMSE, R².</div>
        `;
      } else {
        for (let i = 0; i < 32; i++) {
          const x = 0.1 + rng() * 0.8;
          const y = 0.1 + rng() * 0.8;
          const cls = x + y > 1.0 ? 1 : 0;
          ctx.fillStyle = cls ? "#34d399" : "#f472b6";
          ctx.beginPath();
          ctx.arc(52 + x * (w - 90), h - 32 - y * (h - 65), 5.5, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.strokeStyle = "#f8fafc"; ctx.setLineDash([6, 4]); ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(52 + 0.15 * (w - 90), h - 32 - 0.85 * (h - 65));
        ctx.lineTo(52 + 0.85 * (w - 90), h - 32 - 0.15 * (h - 65));
        ctx.stroke();
        ctx.setLineDash([]);
        info.innerHTML = `
          <div class="metric-row"><span>Output y</span><span class="metric-val">Class {0, 1}</span></div>
          <div>Draws a decision boundary separating classes. Evaluated by Accuracy, Precision, Recall, F1.</div>
        `;
      }
    }
    container.querySelector("#si-reg").addEventListener("click", () => { task = "regression"; draw(); });
    container.querySelector("#si-cls").addEventListener("click", () => { task = "classification"; draw(); });
    draw();
  }

  // ---------- 9. Linear Regression & Metrics Simulator ----------
  function renderLinearRegression(container) {
    let points = [
      { x: 1, y: 2.1 }, { x: 2, y: 3.1 }, { x: 3, y: 3.9 }, { x: 4, y: 5.2 },
      { x: 5, y: 5.7 }, { x: 6, y: 7.0 }, { x: 7, y: 7.8 }, { x: 8, y: 8.6 }
    ];
    let wSlope = 0.9;
    let bInt = 1.2;
    let showRes = true;

    container.innerHTML = `
      <div class="sim-controls">
        <button class="sim-btn primary" id="lr-fit">Fit OLS (Best Line)</button>
        <button class="sim-btn" id="lr-outlier">+ Add Outlier</button>
        <button class="sim-btn" id="lr-reset">Reset</button>
        <label class="sim-control">Slope w: <input id="lr-w" type="range" min="-1" max="2.5" step="0.05" value="0.9" /><span id="lr-wv" class="mono">0.90</span></label>
        <label class="sim-control">Bias b: <input id="lr-b" type="range" min="-3" max="6" step="0.1" value="1.2" /><span id="lr-bv" class="mono">1.20</span></label>
        <label class="sim-control"><input id="lr-res" type="checkbox" checked /> Show Residuals</label>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="lr-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="lr-metrics"></div>
      </div>
      <div class="sim-caption">Tip: Click anywhere inside the plot to add custom data points and watch OLS, MAE, RMSE, and R² react!</div>
    `;

    const canvas = container.querySelector("#lr-canvas");
    const metricsEl = container.querySelector("#lr-metrics");
    const wInput = container.querySelector("#lr-w");
    const bInput = container.querySelector("#lr-b");

    function fitOLS() {
      const n = points.length;
      const mx = points.reduce((s, p) => s + p.x, 0) / n;
      const my = points.reduce((s, p) => s + p.y, 0) / n;
      let num = 0, den = 0;
      points.forEach((p) => {
        num += (p.x - mx) * (p.y - my);
        den += (p.x - mx) ** 2;
      });
      wSlope = den === 0 ? 0 : num / den;
      bInt = my - wSlope * mx;
      wInput.value = Math.max(-1, Math.min(2.5, wSlope)).toFixed(2);
      bInput.value = Math.max(-3, Math.min(6, bInt)).toFixed(2);
    }

    function draw() {
      container.querySelector("#lr-wv").textContent = wSlope.toFixed(2);
      container.querySelector("#lr-bv").textContent = bInt.toFixed(2);

      const { ctx, w, h } = setupCanvas(canvas, 560, 310);
      clearCanvas(ctx, w, h);
      drawAxes(ctx, w, h, "x", "y");

      const padL = 46, padB = 30, plotW = w - 65, plotH = h - 50;
      const toPx = (x, y) => [padL + (x / 10) * plotW, h - padB - (y / 12) * plotH];

      // Regression line
      const [x1, y1] = toPx(0, bInt);
      const [x2, y2] = toPx(10, wSlope * 10 + bInt);
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2.6;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();

      let sumAbs = 0, sumSq = 0, sumTot = 0;
      const meanY = points.reduce((s, p) => s + p.y, 0) / points.length;

      points.forEach((p) => {
        const pred = wSlope * p.x + bInt;
        const err = p.y - pred;
        sumAbs += Math.abs(err);
        sumSq += err * err;
        sumTot += (p.y - meanY) ** 2;

        const [px, py] = toPx(p.x, p.y);
        const [, pyHat] = toPx(p.x, pred);
        if (showRes) {
          ctx.strokeStyle = "rgba(244, 63, 94, 0.7)";
          ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px, pyHat); ctx.stroke();
        }
        ctx.fillStyle = "#38bdf8";
        ctx.beginPath(); ctx.arc(px, py, 5.5, 0, Math.PI * 2); ctx.fill();
      });

      const n = points.length;
      const mae = sumAbs / n;
      const rmse = Math.sqrt(sumSq / n);
      const r2 = sumTot === 0 ? 1 : 1 - sumSq / sumTot;

      metricsEl.innerHTML = `
        <div class="metric-row"><span>Equation</span><span class="metric-val">y = ${wSlope.toFixed(2)}x + ${bInt.toFixed(2)}</span></div>
        <div class="metric-row"><span>MAE</span><span class="metric-val">${mae.toFixed(3)}</span></div>
        <div class="metric-row"><span>RMSE</span><span class="metric-val">${rmse.toFixed(3)}</span></div>
        <div class="metric-row"><span>R² Score</span><span class="metric-val" style="color:${r2 > 0.75 ? "#10b981" : "#f59e0b"}">${r2.toFixed(3)}</span></div>
        <div class="metric-row"><span>Points (n)</span><span class="metric-val">${n}</span></div>
      `;
    }

    canvas.addEventListener("click", (e) => {
      const rect = canvas.getBoundingClientRect();
      const px = ((e.clientX - rect.left) / rect.width) * 560;
      const py = ((e.clientY - rect.top) / rect.height) * 310;
      const x = Math.max(0.3, Math.min(9.7, ((px - 46) / (560 - 65)) * 10));
      const y = Math.max(0.3, Math.min(11.5, ((310 - 30 - py) / (310 - 50)) * 12));
      points.push({ x, y });
      draw();
    });

    container.querySelector("#lr-fit").addEventListener("click", () => { fitOLS(); draw(); });
    container.querySelector("#lr-outlier").addEventListener("click", () => { points.push({ x: 8.5, y: 1.4 }); draw(); });
    container.querySelector("#lr-reset").addEventListener("click", () => {
      points = [
        { x: 1, y: 2.1 }, { x: 2, y: 3.1 }, { x: 3, y: 3.9 }, { x: 4, y: 5.2 },
        { x: 5, y: 5.7 }, { x: 6, y: 7.0 }, { x: 7, y: 7.8 }, { x: 8, y: 8.6 }
      ];
      fitOLS();
      draw();
    });
    wInput.addEventListener("input", () => { wSlope = Number(wInput.value); draw(); });
    bInput.addEventListener("input", () => { bInt = Number(bInput.value); draw(); });
    container.querySelector("#lr-res").addEventListener("change", (e) => { showRes = e.target.checked; draw(); });
    fitOLS();
    draw();
  }

  // ---------- 10. Logistic Regression Simulator ----------
  function renderLogisticRegression(container) {
    const samples = [
      { x: 1.2, y: 0 }, { x: 2.0, y: 0 }, { x: 2.8, y: 0 }, { x: 3.6, y: 0 }, { x: 4.5, y: 0 },
      { x: 4.2, y: 1 }, { x: 5.1, y: 0 }, { x: 5.4, y: 1 }, { x: 6.1, y: 1 }, { x: 7.0, y: 1 }, { x: 8.1, y: 1 }, { x: 9.0, y: 1 }
    ];
    let wSlope = 1.4;
    let center = 4.8;
    let thresh = 0.5;

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">Steepness w: <input id="log-w" type="range" min="0.4" max="3.0" step="0.1" value="1.4" /><span id="log-wv" class="mono">1.4</span></label>
        <label class="sim-control">Threshold: <input id="log-t" type="range" min="0.1" max="0.9" step="0.05" value="0.5" /><span id="log-tv" class="mono">0.50</span></label>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="log-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="log-metrics"></div>
      </div>
    `;
    const canvas = container.querySelector("#log-canvas");
    const metrics = container.querySelector("#log-metrics");

    function sigmoid(z) {
      return 1 / (1 + Math.exp(-z));
    }

    function draw() {
      container.querySelector("#log-wv").textContent = wSlope.toFixed(1);
      container.querySelector("#log-tv").textContent = thresh.toFixed(2);
      const { ctx, w, h } = setupCanvas(canvas, 560, 300);
      clearCanvas(ctx, w, h);
      drawAxes(ctx, w, h, "Feature x", "P(y=1)");

      const padL = 46, padB = 30, plotW = w - 65, plotH = h - 55;
      const toPx = (x, p) => [padL + (x / 10) * plotW, h - padB - p * plotH];

      // Threshold line
      const [, ty] = toPx(0, thresh);
      ctx.strokeStyle = "#f59e0b"; ctx.setLineDash([6, 4]); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(padL, ty); ctx.lineTo(w - 18, ty); ctx.stroke();
      ctx.setLineDash([]);

      // Sigmoid curve
      ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let i = 0; i <= 100; i++) {
        const x = (i / 100) * 10;
        const p = sigmoid(wSlope * (x - center));
        const [px, py] = toPx(x, p);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      let tp = 0, fp = 0, tn = 0, fn = 0, logLoss = 0;
      samples.forEach((s) => {
        const p = sigmoid(wSlope * (s.x - center));
        const pred = p >= thresh ? 1 : 0;
        if (s.y === 1 && pred === 1) tp++;
        else if (s.y === 0 && pred === 1) fp++;
        else if (s.y === 0 && pred === 0) tn++;
        else fn++;
        logLoss += -(s.y * Math.log(p + 1e-7) + (1 - s.y) * Math.log(1 - p + 1e-7));

        const [px, py] = toPx(s.x, s.y);
        ctx.fillStyle = s.y === 1 ? "#10b981" : "#f43f5e";
        ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill();
        if (pred !== s.y) {
          ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2;
          ctx.beginPath(); ctx.arc(px, py, 9, 0, Math.PI * 2); ctx.stroke();
        }
      });

      const acc = (tp + tn) / samples.length;
      const prec = tp + fp ? tp / (tp + fp) : 0;
      const rec = tp + fn ? tp / (tp + fn) : 0;
      metrics.innerHTML = `
        <div class="metric-row"><span>Log Loss</span><span class="metric-val">${(logLoss / samples.length).toFixed(3)}</span></div>
        <div class="metric-row"><span>Accuracy</span><span class="metric-val">${(acc * 100).toFixed(1)}%</span></div>
        <div class="metric-row"><span>Precision</span><span class="metric-val">${(prec * 100).toFixed(1)}%</span></div>
        <div class="metric-row"><span>Recall</span><span class="metric-val">${(rec * 100).toFixed(1)}%</span></div>
        <div class="sim-caption">Yellow rings highlight misclassified points at the current threshold.</div>
      `;
    }
    container.querySelector("#log-w").addEventListener("input", (e) => { wSlope = Number(e.target.value); draw(); });
    container.querySelector("#log-t").addEventListener("input", (e) => { thresh = Number(e.target.value); draw(); });
    draw();
  }

  // ---------- 11. k-NN Classifier Simulator ----------
  function renderKnn(container) {
    const pts = [];
    const rng = mulberry32(21);
    for (let i = 0; i < 14; i++) {
      pts.push({ x: 0.28 + (rng() - 0.5) * 0.35, y: 0.35 + (rng() - 0.5) * 0.38, c: 0 });
      pts.push({ x: 0.7 + (rng() - 0.5) * 0.38, y: 0.65 + (rng() - 0.5) * 0.38, c: 1 });
    }
    let query = { x: 0.5, y: 0.5 };
    let k = 3;
    let metric = "euclidean";

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">k Neighbors: <input id="knn-k" type="range" min="1" max="15" step="2" value="3" /><span id="knn-kv" class="mono">3</span></label>
        <label class="sim-control">Distance:
          <select id="knn-metric">
            <option value="euclidean">Euclidean (L2)</option>
            <option value="manhattan">Manhattan (L1)</option>
          </select>
        </label>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="knn-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="knn-metrics"></div>
      </div>
      <div class="sim-caption">Click anywhere on the canvas to move the yellow Query Point and inspect its k nearest neighbors!</div>
    `;
    const canvas = container.querySelector("#knn-canvas");
    const metrics = container.querySelector("#knn-metrics");

    function dist(a, b) {
      if (metric === "manhattan") return Math.abs(a.x - b.x) + Math.abs(a.y - b.y);
      return Math.hypot(a.x - b.x, a.y - b.y);
    }

    function predict(p) {
      const sorted = pts.map((pt) => ({ pt, d: dist(p, pt) })).sort((a, b) => a.d - b.d).slice(0, k);
      const votes1 = sorted.filter((s) => s.pt.c === 1).length;
      return { pred: votes1 > k / 2 ? 1 : 0, votes1, neighbors: sorted };
    }

    function draw() {
      container.querySelector("#knn-kv").textContent = String(k);
      const { ctx, w, h } = setupCanvas(canvas, 560, 310);
      clearCanvas(ctx, w, h);

      // Decision region shading grid
      const step = 14;
      for (let gx = 0; gx < w; gx += step) {
        for (let gy = 0; gy < h; gy += step) {
          const { pred } = predict({ x: (gx + step / 2) / w, y: 1 - (gy + step / 2) / h });
          ctx.fillStyle = pred === 1 ? "rgba(56, 189, 248, 0.14)" : "rgba(244, 114, 182, 0.14)";
          ctx.fillRect(gx, gy, step, step);
        }
      }

      const res = predict(query);
      const qx = query.x * w, qy = (1 - query.y) * h;

      // Neighbor rays
      res.neighbors.forEach((n) => {
        ctx.strokeStyle = "rgba(251, 191, 36, 0.75)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(qx, qy);
        ctx.lineTo(n.pt.x * w, (1 - n.pt.y) * h);
        ctx.stroke();
      });

      // Training points
      pts.forEach((p) => {
        ctx.fillStyle = p.c === 1 ? "#38bdf8" : "#f472b6";
        ctx.beginPath();
        ctx.arc(p.x * w, (1 - p.y) * h, 6, 0, Math.PI * 2);
        ctx.fill();
      });

      // Query star/circle
      ctx.fillStyle = "#fbbf24";
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(qx, qy, 8.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      metrics.innerHTML = `
        <div class="metric-row"><span>Predicted Class</span><span class="metric-val" style="color:${res.pred ? "#38bdf8" : "#f472b6"}">${res.pred ? "Class 1 (Blue)" : "Class 0 (Pink)"}</span></div>
        <div class="metric-row"><span>Votes (Blue / Pink)</span><span class="metric-val">${res.votes1} / ${k - res.votes1}</span></div>
        <div class="metric-row"><span>Confidence</span><span class="metric-val">${((Math.max(res.votes1, k - res.votes1) / k) * 100).toFixed(0)}%</span></div>
        <div class="metric-row"><span>Metric</span><span class="metric-val">${metric}</span></div>
      `;
    }

    canvas.addEventListener("click", (e) => {
      const rect = canvas.getBoundingClientRect();
      query.x = Math.max(0.03, Math.min(0.97, (e.clientX - rect.left) / rect.width));
      query.y = Math.max(0.03, Math.min(0.97, 1 - (e.clientY - rect.top) / rect.height));
      draw();
    });
    container.querySelector("#knn-k").addEventListener("input", (e) => { k = Number(e.target.value); draw(); });
    container.querySelector("#knn-metric").addEventListener("change", (e) => { metric = e.target.value; draw(); });
    draw();
  }

  // ---------- 12. Classification Metrics Simulator ----------
  function renderClassificationMetrics(container) {
    // 100 sample probabilities with ground truth (20 positive, 80 negative)
    const data = [];
    const rng = mulberry32(55);
    for (let i = 0; i < 80; i++) data.push({ y: 0, p: Math.min(0.98, Math.max(0.02, 0.28 + (rng() - 0.5) * 0.48)) });
    for (let i = 0; i < 20; i++) data.push({ y: 1, p: Math.min(0.99, Math.max(0.1, 0.72 + (rng() - 0.5) * 0.45)) });
    let thresh = 0.5;

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">Decision Threshold: <input id="cm-t" type="range" min="0.1" max="0.9" step="0.05" value="0.5" /><span id="cm-tv" class="mono">0.50</span></label>
      </div>
      <div class="sim-layout">
        <div class="sim-metrics-panel" id="cm-matrix"></div>
        <div class="sim-metrics-panel" id="cm-scores"></div>
      </div>
    `;
    const matEl = container.querySelector("#cm-matrix");
    const scEl = container.querySelector("#cm-scores");

    function update() {
      container.querySelector("#cm-tv").textContent = thresh.toFixed(2);
      let tp = 0, fp = 0, tn = 0, fn = 0;
      data.forEach((d) => {
        const pred = d.p >= thresh ? 1 : 0;
        if (d.y === 1 && pred === 1) tp++;
        else if (d.y === 0 && pred === 1) fp++;
        else if (d.y === 0 && pred === 0) tn++;
        else fn++;
      });
      const acc = (tp + tn) / data.length;
      const prec = tp + fp ? tp / (tp + fp) : 0;
      const rec = tp + fn ? tp / (tp + fn) : 0;
      const f1 = prec + rec ? (2 * prec * rec) / (prec + rec) : 0;

      matEl.innerHTML = `
        <strong>Confusion Matrix (N = 100 | 20 Pos, 80 Neg)</strong>
        <div class="cm-grid">
          <div class="cm-cell" style="background:var(--success-soft)">TP (Hit)<strong>${tp}</strong></div>
          <div class="cm-cell" style="background:var(--danger-soft)">FP (False Alarm)<strong>${fp}</strong></div>
          <div class="cm-cell" style="background:var(--warning-soft)">FN (Missed)<strong>${fn}</strong></div>
          <div class="cm-cell" style="background:var(--accent-soft)">TN (Correct Neg)<strong>${tn}</strong></div>
        </div>
      `;
      scEl.innerHTML = `
        <div class="metric-row"><span>Accuracy</span><span class="metric-val">${(acc * 100).toFixed(1)}%</span></div>
        <div class="metric-row"><span>Precision</span><span class="metric-val">${(prec * 100).toFixed(1)}%</span></div>
        <div class="metric-row"><span>Recall</span><span class="metric-val">${(rec * 100).toFixed(1)}%</span></div>
        <div class="metric-row"><span>F1-Score</span><span class="metric-val">${(f1 * 100).toFixed(1)}%</span></div>
      `;
    }
    container.querySelector("#cm-t").addEventListener("input", (e) => { thresh = Number(e.target.value); update(); });
    update();
  }

  // ---------- 13. k-Means Simulator ----------
  function makeBlobs(seed = 101) {
    const rng = mulberry32(seed);
    const centers = [[0.24, 0.28], [0.76, 0.3], [0.5, 0.77], [0.25, 0.78]];
    const pts = [];
    centers.forEach(([cx, cy]) => {
      for (let i = 0; i < 18; i++) {
        const [gx, gy] = gaussianPair(rng);
        pts.push({ x: Math.max(0.06, Math.min(0.94, cx + gx * 0.08)), y: Math.max(0.06, Math.min(0.94, cy + gy * 0.08)), c: 0 });
      }
    });
    return pts;
  }

  function runKmeans(pts, k, seed = 7) {
    const rng = mulberry32(seed);
    let centroids = [];
    for (let i = 0; i < k; i++) {
      const p = pts[Math.floor(rng() * pts.length)];
      centroids.push({ x: p.x, y: p.y });
    }
    const labels = new Array(pts.length).fill(0);
    for (let iter = 0; iter < 25; iter++) {
      pts.forEach((p, idx) => {
        let best = 0, bestD = Infinity;
        centroids.forEach((c, ci) => {
          const d = (p.x - c.x) ** 2 + (p.y - c.y) ** 2;
          if (d < bestD) { bestD = d; best = ci; }
        });
        labels[idx] = best;
      });
      centroids = centroids.map((_, ci) => {
        const group = pts.filter((_, i) => labels[i] === ci);
        if (!group.length) return centroids[ci];
        return {
          x: group.reduce((s, p) => s + p.x, 0) / group.length,
          y: group.reduce((s, p) => s + p.y, 0) / group.length
        };
      });
    }
    const inertia = pts.reduce((s, p, i) => s + (p.x - centroids[labels[i]].x) ** 2 + (p.y - centroids[labels[i]].y) ** 2, 0);
    return { labels, centroids, inertia };
  }

  function renderKmeans(container) {
    const pts = makeBlobs(101);
    let k = 3;
    let centroids = [];
    let labels = new Array(pts.length).fill(0);
    let stepCount = 0;

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">k Clusters: <input id="km-k" type="range" min="2" max="6" value="3" /><span id="km-kv" class="mono">3</span></label>
        <button class="sim-btn" id="km-init">Init Centroids</button>
        <button class="sim-btn" id="km-step">Step (Assign + Update)</button>
        <button class="sim-btn primary" id="km-run">Run to Convergence</button>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="km-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="km-metrics"></div>
      </div>
    `;
    const canvas = container.querySelector("#km-canvas");
    const metrics = container.querySelector("#km-metrics");

    function initCentroids() {
      centroids = [];
      for (let i = 0; i < k; i++) {
        const p = pts[(i * 17 + 3) % pts.length];
        centroids.push({ x: p.x, y: p.y });
      }
      stepCount = 0;
      assignPoints();
    }

    function assignPoints() {
      pts.forEach((p, idx) => {
        let best = 0, bestD = Infinity;
        centroids.forEach((c, ci) => {
          const d = (p.x - c.x) ** 2 + (p.y - c.y) ** 2;
          if (d < bestD) { bestD = d; best = ci; }
        });
        labels[idx] = best;
      });
    }

    function updateCentroids() {
      centroids = centroids.map((old, ci) => {
        const grp = pts.filter((_, i) => labels[i] === ci);
        if (!grp.length) return old;
        return { x: grp.reduce((s, p) => s + p.x, 0) / grp.length, y: grp.reduce((s, p) => s + p.y, 0) / grp.length };
      });
    }

    function draw() {
      container.querySelector("#km-kv").textContent = String(k);
      const { ctx, w, h } = setupCanvas(canvas, 560, 310);
      clearCanvas(ctx, w, h);

      pts.forEach((p, i) => {
        ctx.fillStyle = PALETTE[labels[i] % PALETTE.length];
        ctx.beginPath();
        ctx.arc(p.x * w, (1 - p.y) * h, 5, 0, Math.PI * 2);
        ctx.fill();
      });

      centroids.forEach((c, ci) => {
        const cx = c.x * w, cy = (1 - c.y) * h;
        ctx.fillStyle = PALETTE[ci % PALETTE.length];
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(cx - 8, cy - 8); ctx.lineTo(cx + 8, cy + 8);
        ctx.moveTo(cx + 8, cy - 8); ctx.lineTo(cx - 8, cy + 8);
        ctx.stroke();
      });

      const inertia = pts.reduce((s, p, i) => s + (p.x - centroids[labels[i]].x) ** 2 + (p.y - centroids[labels[i]].y) ** 2, 0);
      metrics.innerHTML = `
        <div class="metric-row"><span>k Clusters</span><span class="metric-val">${k}</span></div>
        <div class="metric-row"><span>Iterations</span><span class="metric-val">${stepCount}</span></div>
        <div class="metric-row"><span>Inertia (WCSS)</span><span class="metric-val">${inertia.toFixed(3)}</span></div>
        <div class="sim-caption">White X markers are cluster centroids. Watch Inertia drop each step!</div>
      `;
    }

    container.querySelector("#km-k").addEventListener("input", (e) => { k = Number(e.target.value); initCentroids(); draw(); });
    container.querySelector("#km-init").addEventListener("click", () => { initCentroids(); draw(); });
    container.querySelector("#km-step").addEventListener("click", () => { assignPoints(); updateCentroids(); assignPoints(); stepCount++; draw(); });
    container.querySelector("#km-run").addEventListener("click", () => {
      for (let i = 0; i < 15; i++) { assignPoints(); updateCentroids(); }
      assignPoints();
      stepCount += 15;
      draw();
    });
    initCentroids();
    draw();
  }

  // ---------- 14. Hierarchical Clustering Dendrogram ----------
  function renderHierarchical(container) {
    const pts = [
      { id: 0, x: 0.16, y: 0.25 }, { id: 1, x: 0.24, y: 0.30 }, { id: 2, x: 0.20, y: 0.42 },
      { id: 3, x: 0.48, y: 0.72 }, { id: 4, x: 0.56, y: 0.80 },
      { id: 5, x: 0.76, y: 0.24 }, { id: 6, x: 0.84, y: 0.31 }, { id: 7, x: 0.80, y: 0.43 }
    ];
    let linkage = "complete";
    let cutHeight = 0.32;

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">Linkage:
          <select id="hc-link">
            <option value="single">Single (Min)</option>
            <option value="complete" selected>Complete (Max)</option>
            <option value="average">Average</option>
          </select>
        </label>
        <label class="sim-control">Dendrogram Cut Height: <input id="hc-cut" type="range" min="0.08" max="0.85" step="0.02" value="0.32" /><span id="hc-cutv" class="mono">0.32</span></label>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="hc-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="hc-metrics"></div>
      </div>
    `;
    const canvas = container.querySelector("#hc-canvas");
    const metrics = container.querySelector("#hc-metrics");

    function clusterDist(c1, c2) {
      const dists = [];
      c1.items.forEach((a) => c2.items.forEach((b) => dists.push(Math.hypot(pts[a].x - pts[b].x, pts[a].y - pts[b].y))));
      if (linkage === "single") return Math.min(...dists);
      if (linkage === "complete") return Math.max(...dists);
      return dists.reduce((s, v) => s + v, 0) / dists.length;
    }

    function buildTree() {
      let clusters = pts.map((p, i) => ({ items: [i], height: 0, left: null, right: null, leaf: i }));
      while (clusters.length > 1) {
        let bestI = 0, bestJ = 1, bestD = Infinity;
        for (let i = 0; i < clusters.length; i++) {
          for (let j = i + 1; j < clusters.length; j++) {
            const d = clusterDist(clusters[i], clusters[j]);
            if (d < bestD) { bestD = d; bestI = i; bestJ = j; }
          }
        }
        const merged = { items: [...clusters[bestI].items, ...clusters[bestJ].items], height: bestD, left: clusters[bestI], right: clusters[bestJ] };
        clusters = clusters.filter((_, idx) => idx !== bestI && idx !== bestJ);
        clusters.push(merged);
      }
      return clusters[0];
    }

    function extractClusters(node, cut) {
      if (!node.left && !node.right) return [node.items];
      if (node.height <= cut) return [node.items];
      return [...extractClusters(node.left, cut), ...extractClusters(node.right, cut)];
    }

    function draw() {
      container.querySelector("#hc-cutv").textContent = cutHeight.toFixed(2);
      const root = buildTree();
      const groups = extractClusters(root, cutHeight);
      const itemColor = {};
      groups.forEach((g, gi) => g.forEach((id) => { itemColor[id] = PALETTE[gi % PALETTE.length]; }));

      const { ctx, w, h } = setupCanvas(canvas, 560, 310);
      clearCanvas(ctx, w, h);

      // Left half: Scatter, Right half: Dendrogram
      const mid = w * 0.45;
      ctx.strokeStyle = "rgba(148,163,184,0.25)";
      ctx.beginPath(); ctx.moveTo(mid, 10); ctx.lineTo(mid, h - 10); ctx.stroke();

      pts.forEach((p) => {
        const px = 20 + p.x * (mid - 40);
        const py = h - 30 - p.y * (h - 60);
        ctx.fillStyle = itemColor[p.id];
        ctx.beginPath(); ctx.arc(px, py, 7, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#fff"; ctx.font = "10px monospace";
        ctx.fillText(String(p.id), px - 3, py + 3);
      });

      // Layout dendrogram leaves in DFS order
      const leafOrder = [];
      function collectLeaves(n) {
        if (!n.left) { leafOrder.push(n.leaf); return; }
        collectLeaves(n.left); collectLeaves(n.right);
      }
      collectLeaves(root);

      const maxH = Math.max(0.9, root.height * 1.1);
      const dLeft = mid + 24, dRight = w - 20, dBot = h - 34, dTop = 26;
      const yFromH = (ht) => dBot - (ht / maxH) * (dBot - dTop);

      function drawNode(n) {
        if (!n.left) {
          const idx = leafOrder.indexOf(n.leaf);
          const x = dLeft + (idx / (leafOrder.length - 1)) * (dRight - dLeft);
          ctx.fillStyle = itemColor[n.leaf];
          ctx.fillText(String(n.leaf), x - 3, dBot + 14);
          return x;
        }
        const lx = drawNode(n.left);
        const rx = drawNode(n.right);
        const ny = yFromH(n.height);
        const ly = yFromH(n.left.height);
        const ry = yFromH(n.right.height);
        ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(lx, ly); ctx.lineTo(lx, ny);
        ctx.lineTo(rx, ny); ctx.lineTo(rx, ry);
        ctx.stroke();
        return (lx + rx) / 2;
      }
      drawNode(root);

      // Cut threshold line
      const cutY = yFromH(cutHeight);
      ctx.strokeStyle = "#f43f5e"; ctx.setLineDash([5, 4]); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(dLeft - 10, cutY); ctx.lineTo(dRight + 8, cutY); ctx.stroke();
      ctx.setLineDash([]);

      metrics.innerHTML = `
        <div class="metric-row"><span>Linkage</span><span class="metric-val">${linkage}</span></div>
        <div class="metric-row"><span>Cut Height</span><span class="metric-val">${cutHeight.toFixed(2)}</span></div>
        <div class="metric-row"><span>Resulting Clusters</span><span class="metric-val">${groups.length}</span></div>
        <div class="sim-caption">Lower the red cut line on the dendrogram to split into more clusters without retraining!</div>
      `;
    }

    container.querySelector("#hc-link").addEventListener("change", (e) => { linkage = e.target.value; draw(); });
    container.querySelector("#hc-cut").addEventListener("input", (e) => { cutHeight = Number(e.target.value); draw(); });
    draw();
  }

  // ---------- 15. Cluster Validation (Elbow + Silhouette) ----------
  function renderClusterValidation(container) {
    let trueK = 4;
    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">Dataset True Clusters:
          <select id="cv-ds">
            <option value="3">3 Natural Blobs</option>
            <option value="4" selected>4 Natural Blobs</option>
          </select>
        </label>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="cv-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="cv-metrics"></div>
      </div>
    `;
    const canvas = container.querySelector("#cv-canvas");
    const metrics = container.querySelector("#cv-metrics");

    function silhouette(pts, labels, k) {
      let sum = 0;
      pts.forEach((p, i) => {
        const myCluster = labels[i];
        const same = pts.filter((_, j) => j !== i && labels[j] === myCluster);
        const a = same.length ? same.reduce((s, q) => s + Math.hypot(p.x - q.x, p.y - q.y), 0) / same.length : 0;
        let b = Infinity;
        for (let c = 0; c < k; c++) {
          if (c === myCluster) continue;
          const other = pts.filter((_, j) => labels[j] === c);
          if (!other.length) continue;
          const meanD = other.reduce((s, q) => s + Math.hypot(p.x - q.x, p.y - q.y), 0) / other.length;
          if (meanD < b) b = meanD;
        }
        if (b === Infinity) b = a;
        sum += (b - a) / Math.max(a, b, 1e-6);
      });
      return sum / pts.length;
    }

    function draw() {
      const rng = mulberry32(404);
      const centers = trueK === 3 ? [[0.22, 0.3], [0.78, 0.3], [0.5, 0.8]] : [[0.22, 0.25], [0.78, 0.25], [0.22, 0.78], [0.78, 0.78]];
      const pts = [];
      centers.forEach(([cx, cy]) => {
        for (let i = 0; i < 16; i++) {
          const [gx, gy] = gaussianPair(rng);
          pts.push({ x: cx + gx * 0.06, y: cy + gy * 0.06 });
        }
      });

      const results = [];
      for (let k = 2; k <= 7; k++) {
        const { labels, inertia } = runKmeans(pts, k, 12 + k);
        results.push({ k, inertia, sil: silhouette(pts, labels, k) });
      }
      const bestSil = results.reduce((a, b) => (b.sil > a.sil ? b : a));

      const { ctx, w, h } = setupCanvas(canvas, 560, 300);
      clearCanvas(ctx, w, h);
      drawAxes(ctx, w, h, "k", "Inertia / Sil");

      const maxI = Math.max(...results.map((r) => r.inertia));
      const padL = 52, plotW = w - 80, plotH = h - 65;

      // Inertia line (blue)
      ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.5;
      ctx.beginPath();
      results.forEach((r, idx) => {
        const x = padL + (idx / 5) * plotW;
        const y = h - 32 - (r.inertia / maxI) * plotH;
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Silhouette line (emerald)
      ctx.strokeStyle = "#10b981"; ctx.lineWidth = 2.5;
      ctx.beginPath();
      results.forEach((r, idx) => {
        const x = padL + (idx / 5) * plotW;
        const y = h - 32 - Math.max(0, r.sil) * plotH;
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();

      results.forEach((r, idx) => {
        const x = padL + (idx / 5) * plotW;
        ctx.fillStyle = "#e2e8f0"; ctx.fillText(`k=${r.k}`, x - 10, h - 12);
        ctx.fillStyle = "#38bdf8";
        ctx.beginPath(); ctx.arc(x, h - 32 - (r.inertia / maxI) * plotH, 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#10b981";
        ctx.beginPath(); ctx.arc(x, h - 32 - Math.max(0, r.sil) * plotH, 4.5, 0, Math.PI * 2); ctx.fill();
      });

      metrics.innerHTML = `
        <div class="metric-row"><span>Peak Silhouette</span><span class="metric-val">k = ${bestSil.k} (${bestSil.sil.toFixed(3)})</span></div>
        ${results.map((r) => `<div class="metric-row"><span>k=${r.k}</span><span class="mono">I=${r.inertia.toFixed(2)} | Sil=${r.sil.toFixed(2)}</span></div>`).join("")}
      `;
    }
    container.querySelector("#cv-ds").addEventListener("change", (e) => { trueK = Number(e.target.value); draw(); });
    draw();
  }

  // ---------- 16. PCA Simulator ----------
  function renderPca(container) {
    const rng = mulberry32(88);
    const pts = [];
    for (let i = 0; i < 45; i++) {
      const [u, v] = gaussianPair(rng);
      const x = u * 0.26 * Math.cos(0.6) - v * 0.06 * Math.sin(0.6);
      const y = u * 0.26 * Math.sin(0.6) + v * 0.06 * Math.cos(0.6);
      pts.push({ x, y });
    }
    // Exact 2x2 covariance & PC1 angle
    let cxx = 0, cyy = 0, cxy = 0;
    pts.forEach((p) => { cxx += p.x * p.x; cyy += p.y * p.y; cxy += p.x * p.y; });
    const pc1AngleDeg = Math.round((0.5 * Math.atan2(2 * cxy, cxx - cyy) * 180) / Math.PI);
    const totalVar = (cxx + cyy) / pts.length;
    let angleDeg = 10;

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">Projection Angle: <input id="pca-ang" type="range" min="-90" max="90" value="10" /><span id="pca-angv" class="mono">10°</span></label>
        <button class="sim-btn primary" id="pca-snap">Snap to Optimal PC1 (${pc1AngleDeg}°)</button>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="pca-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="pca-metrics"></div>
      </div>
    `;
    const canvas = container.querySelector("#pca-canvas");
    const metrics = container.querySelector("#pca-metrics");
    const angInput = container.querySelector("#pca-ang");

    function draw() {
      container.querySelector("#pca-angv").textContent = `${angleDeg}°`;
      const rad = (angleDeg * Math.PI) / 180;
      const ux = Math.cos(rad), uy = Math.sin(rad);

      const { ctx, w, h } = setupCanvas(canvas, 560, 310);
      clearCanvas(ctx, w, h);
      const cx = w / 2, cy = h / 2, scale = 300;

      // Projection line
      ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(cx - ux * 240, cy + uy * 240);
      ctx.lineTo(cx + ux * 240, cy - uy * 240);
      ctx.stroke();

      let projVar = 0, reconErr = 0;
      pts.forEach((p) => {
        const dot = p.x * ux + p.y * uy;
        projVar += dot * dot;
        const pxProj = dot * ux, pyProj = dot * uy;
        reconErr += (p.x - pxProj) ** 2 + (p.y - pyProj) ** 2;

        const sx = cx + p.x * scale, sy = cy - p.y * scale;
        const tx = cx + pxProj * scale, ty = cy - pyProj * scale;

        ctx.strokeStyle = "rgba(244, 63, 94, 0.45)";
        ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(tx, ty); ctx.stroke();

        ctx.fillStyle = "#38bdf8";
        ctx.beginPath(); ctx.arc(sx, sy, 4, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#fbbf24";
        ctx.beginPath(); ctx.arc(tx, ty, 3, 0, Math.PI * 2); ctx.fill();
      });

      const retainedPct = ((projVar / pts.length) / totalVar) * 100;
      metrics.innerHTML = `
        <div class="metric-row"><span>Variance Retained</span><span class="metric-val">${retainedPct.toFixed(1)}%</span></div>
        <div class="metric-row"><span>Reconstruction Error</span><span class="metric-val">${(reconErr / pts.length).toFixed(4)}</span></div>
        <div class="metric-row"><span>Optimal PC1 Angle</span><span class="metric-val">${pc1AngleDeg}°</span></div>
        <div class="sim-caption">Notice: Maximizing yellow dot spread (Variance) simultaneously minimizes red perpendicular error lines!</div>
      `;
    }
    angInput.addEventListener("input", () => { angleDeg = Number(angInput.value); draw(); });
    container.querySelector("#pca-snap").addEventListener("click", () => { angleDeg = pc1AngleDeg; angInput.value = pc1AngleDeg; draw(); });
    draw();
  }

  // ---------- 17. Customer Segmentation Case Study ----------
  function renderCustomerSegmentation(container) {
    const personas = [
      { name: "VIP Spenders", x: 0.78, y: 0.80, color: "#10b981", inc: "$88k", spend: "84/100", action: "VIP loyalty club & early launches" },
      { name: "Careful Wealthy", x: 0.80, y: 0.22, color: "#38bdf8", inc: "$91k", spend: "21/100", action: "Quality guarantees & premium bundles" },
      { name: "Impulsive Youth", x: 0.22, y: 0.80, color: "#f472b6", inc: "$26k", spend: "81/100", action: "Flash sales, EMI & social ads" },
      { name: "Budget Regulars", x: 0.24, y: 0.22, color: "#fbbf24", inc: "$28k", spend: "22/100", action: "Discount coupons & value packs" }
    ];
    let selected = 0;

    container.innerHTML = `
      <div class="sim-controls" id="cs-btns"></div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="cs-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="cs-info"></div>
      </div>
    `;
    const btns = container.querySelector("#cs-btns");
    const canvas = container.querySelector("#cs-canvas");
    const info = container.querySelector("#cs-info");

    function draw() {
      btns.innerHTML = personas.map((p, i) => `<button class="sim-btn ${i === selected ? "active" : ""}" data-i="${i}">${p.name}</button>`).join("");
      btns.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { selected = Number(b.dataset.i); draw(); }));

      const { ctx, w, h } = setupCanvas(canvas, 560, 300);
      clearCanvas(ctx, w, h);
      drawAxes(ctx, w, h, "Annual Income ($)", "Spending Score");

      const rng = mulberry32(303);
      personas.forEach((p, idx) => {
        for (let i = 0; i < 16; i++) {
          const [gx, gy] = gaussianPair(rng);
          const px = 48 + (p.x + gx * 0.065) * (w - 85);
          const py = h - 32 - (p.y + gy * 0.065) * (h - 65);
          ctx.fillStyle = idx === selected ? p.color : p.color + "55";
          ctx.beginPath(); ctx.arc(px, py, idx === selected ? 6 : 4.5, 0, Math.PI * 2); ctx.fill();
        }
      });

      const cur = personas[selected];
      info.innerHTML = `
        <div class="metric-row"><span>Selected Persona</span><span class="metric-val" style="color:${cur.color}">${cur.name}</span></div>
        <div class="metric-row"><span>Avg Annual Income</span><span class="metric-val">${cur.inc}</span></div>
        <div class="metric-row"><span>Avg Spending Score</span><span class="metric-val">${cur.spend}</span></div>
        <div><strong>Marketing Strategy:</strong> ${cur.action}</div>
      `;
    }
    draw();
  }

  // ---------- 18. Feature Scaling Lab ----------
  function renderFeatureScaling(container) {
    const rawAge = [20, 24, 29, 34, 42, 51, 60];
    const rawSalary = [22000, 31000, 45000, 58000, 80000, 120000, 165000];
    let mode = "raw";

    container.innerHTML = `
      <div class="sim-controls">
        <button class="sim-btn active" data-m="raw">Raw Unscaled</button>
        <button class="sim-btn" data-m="minmax">Min-Max Normalization [0, 1]</button>
        <button class="sim-btn" data-m="zscore">Z-Score Standardization (μ=0, σ=1)</button>
      </div>
      <div class="sim-metrics-panel" id="fs-table"></div>
    `;
    const tableEl = container.querySelector("#fs-table");

    function transform(arr, m) {
      if (m === "raw") return arr.map((v) => v.toFixed(0));
      if (m === "minmax") {
        const mn = Math.min(...arr), mx = Math.max(...arr);
        return arr.map((v) => ((v - mn) / (mx - mn)).toFixed(3));
      }
      const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
      const std = Math.sqrt(arr.reduce((s, v) => s + (v - mean) ** 2, 0) / arr.length);
      return arr.map((v) => ((v - mean) / std).toFixed(3));
    }

    function draw() {
      container.querySelectorAll("[data-m]").forEach((b) => b.classList.toggle("active", b.dataset.m === mode));
      const aT = transform(rawAge, mode);
      const sT = transform(rawSalary, mode);
      tableEl.innerHTML = `
        <div class="comparison-table-wrap"><table class="note-table">
          <thead><tr><th>Sample</th><th>Age (${mode})</th><th>Salary (${mode})</th></tr></thead>
          <tbody>${aT.map((v, i) => `<tr><td>#${i + 1}</td><td class="mono">${v}</td><td class="mono">${sT[i]}</td></tr>`).join("")}</tbody>
        </table></div>
        <div class="sim-caption">${mode === "raw" ? "Salary values (~100,000) completely dwarf Age (~30) in distance calculations!" : "Both features now share comparable numerical magnitudes."}</div>
      `;
    }
    container.querySelectorAll("[data-m]").forEach((b) => b.addEventListener("click", () => { mode = b.dataset.m; draw(); }));
    draw();
  }

  // ---------- 19. Categorical Encoding Lab ----------
  function renderEncoding(container) {
    const cities = ["Delhi", "Goa", "Pune", "Delhi"];
    let enc = "onehot";
    let dropFirst = false;

    container.innerHTML = `
      <div class="sim-controls">
        <button class="sim-btn active" id="enc-ohe">One-Hot Encoding</button>
        <button class="sim-btn" id="enc-lbl">Label Encoding</button>
        <label class="sim-control"><input type="checkbox" id="enc-drop" /> drop="first" (avoid dummy trap)</label>
      </div>
      <div class="sim-metrics-panel" id="enc-out"></div>
    `;
    const out = container.querySelector("#enc-out");

    function draw() {
      container.querySelector("#enc-ohe").classList.toggle("active", enc === "onehot");
      container.querySelector("#enc-lbl").classList.toggle("active", enc === "label");
      if (enc === "label") {
        const map = { Delhi: 0, Goa: 1, Pune: 2 };
        out.innerHTML = `
          <table class="note-table">
            <thead><tr><th>Raw City</th><th>city_encoded</th></tr></thead>
            <tbody>${cities.map((c) => `<tr><td>${c}</td><td class="mono">${map[c]}</td></tr>`).join("")}</tbody>
          </table>
          <div class="sim-caption" style="color:var(--warning)">Warning: Linear models treat Pune (2) as twice Goa (1). Prefer One-Hot for nominal cities!</div>
        `;
      } else {
        const cols = dropFirst ? ["Goa", "Pune"] : ["Delhi", "Goa", "Pune"];
        out.innerHTML = `
          <table class="note-table">
            <thead><tr><th>Raw City</th>${cols.map((c) => `<th>city_${c}</th>`).join("")}</tr></thead>
            <tbody>${cities.map((c) => `<tr><td>${c}</td>${cols.map((col) => `<td class="mono">${c === col ? 1 : 0}</td>`).join("")}</tr>`).join("")}</tbody>
          </table>
        `;
      }
    }
    container.querySelector("#enc-ohe").addEventListener("click", () => { enc = "onehot"; draw(); });
    container.querySelector("#enc-lbl").addEventListener("click", () => { enc = "label"; draw(); });
    container.querySelector("#enc-drop").addEventListener("change", (e) => { dropFirst = e.target.checked; draw(); });
    draw();
  }

  // ---------- 20. Train-Test Split Simulator ----------
  function renderTrainTestSplit(container) {
    let testPct = 20;
    let stratify = true;
    let total = 100;

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">Test Size: <input id="tts-pct" type="range" min="10" max="40" step="5" value="20" /><span id="tts-pctv" class="mono">20%</span></label>
        <label class="sim-control"><input id="tts-strat" type="checkbox" checked /> stratify=y (Preserve class ratio)</label>
      </div>
      <div class="sim-metrics-panel" id="tts-out"></div>
    `;
    const out = container.querySelector("#tts-out");

    function draw() {
      container.querySelector("#tts-pctv").textContent = `${testPct}%`;
      const nTest = Math.round((total * testPct) / 100);
      const nTrain = total - nTest;
      // Suppose 20% minority class in full 100 rows
      const testPos = stratify ? Math.round(nTest * 0.2) : Math.max(0, Math.round(nTest * 0.2) - 2);
      const trainPos = 20 - testPos;

      out.innerHTML = `
        <div style="display:flex;height:28px;border-radius:8px;overflow:hidden;border:1px solid var(--border);">
          <div style="width:${100 - testPct}%;background:var(--accent);display:grid;place-items:center;font-size:0.78rem;color:#fff;font-weight:700;">Train (${nTrain})</div>
          <div style="width:${testPct}%;background:var(--accent-2);display:grid;place-items:center;font-size:0.78rem;color:#fff;font-weight:700;">Test (${nTest})</div>
        </div>
        <div class="metric-row"><span>Train Class Ratio (Pos)</span><span class="metric-val">${trainPos}/${nTrain} (${((trainPos / nTrain) * 100).toFixed(1)}%)</span></div>
        <div class="metric-row"><span>Test Class Ratio (Pos)</span><span class="metric-val">${testPos}/${nTest} (${((testPos / nTest) * 100).toFixed(1)}%)</span></div>
        <div class="sim-caption">${stratify ? "Stratified split preserves the exact 20% positive ratio in both Train and Test." : "Without stratify=y, random luck skewed positive class ratios between splits!"}</div>
      `;
    }
    container.querySelector("#tts-pct").addEventListener("input", (e) => { testPct = Number(e.target.value); draw(); });
    container.querySelector("#tts-strat").addEventListener("change", (e) => { stratify = e.target.checked; draw(); });
    draw();
  }

  // ---------- 21. k-Fold Cross-Validation Animator ----------
  function renderCrossValidation(container) {
    let k = 5;
    let activeFold = 0;
    const foldScores = [0.84, 0.87, 0.82, 0.86, 0.85, 0.88, 0.81, 0.85, 0.86, 0.83];

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">k Folds: <input id="kf-k" type="range" min="3" max="10" value="5" /><span id="kf-kv" class="mono">5</span></label>
        <button class="sim-btn primary" id="kf-next">Rotate Validation Fold →</button>
      </div>
      <div class="sim-metrics-panel" id="kf-out"></div>
    `;
    const out = container.querySelector("#kf-out");

    function draw() {
      container.querySelector("#kf-kv").textContent = String(k);
      const activeScores = foldScores.slice(0, k);
      const mean = activeScores.reduce((a, b) => a + b, 0) / k;
      const std = Math.sqrt(activeScores.reduce((s, v) => s + (v - mean) ** 2, 0) / k);

      let rowsHtml = "";
      for (let r = 0; r < k; r++) {
        const blocks = [];
        for (let c = 0; c < k; c++) {
          const isVal = r === c;
          blocks.push(`<div style="flex:1;padding:6px 2px;text-align:center;border-radius:5px;font-size:0.72rem;font-weight:700;background:${isVal ? "var(--accent-2)" : "var(--accent-soft)"};color:${isVal ? "#fff" : "var(--text)"};border:${r === activeFold ? "1px solid #fff" : "none"}">${isVal ? "VAL" : "TR"}</div>`);
        }
        rowsHtml += `<div style="display:flex;align-items:center;gap:4px;opacity:${r === activeFold ? 1 : 0.65}"><span class="mono" style="width:62px;font-size:0.75rem;">Iter ${r + 1}:</span>${blocks.join("")}<span class="mono" style="width:52px;text-align:right;font-size:0.76rem;">${activeScores[r].toFixed(2)}</span></div>`;
      }

      out.innerHTML = `
        <div style="display:flex;flex-direction:column;gap:5px;">${rowsHtml}</div>
        <div class="metric-row" style="margin-top:8px;"><span>Mean CV Score ± Std</span><span class="metric-val">${mean.toFixed(3)} ± ${std.toFixed(3)}</span></div>
      `;
    }
    container.querySelector("#kf-k").addEventListener("input", (e) => { k = Number(e.target.value); activeFold = activeFold % k; draw(); });
    container.querySelector("#kf-next").addEventListener("click", () => { activeFold = (activeFold + 1) % k; draw(); });
    draw();
  }

  // ---------- 22. Bias-Variance & Polynomial Fit Lab ----------
  function renderBiasVariance(container) {
    let degree = 3;
    let noise = 0.14;
    const trueFn = (x) => 0.5 + 0.35 * Math.sin(x * Math.PI * 1.4);

    function solvePoly(pts, deg) {
      const m = deg + 1;
      const A = Array.from({ length: m }, () => new Array(m).fill(0));
      const b = new Array(m).fill(0);
      pts.forEach((p) => {
        for (let r = 0; r < m; r++) {
          b[r] += p.y * Math.pow(p.x, r);
          for (let c = 0; c < m; c++) A[r][c] += Math.pow(p.x, r + c);
        }
      });
      // Tiny ridge for numerical stability at high degree
      for (let i = 0; i < m; i++) A[i][i] += 1e-5;
      // Gaussian elimination
      for (let i = 0; i < m; i++) {
        let piv = i;
        for (let r = i + 1; r < m; r++) if (Math.abs(A[r][i]) > Math.abs(A[piv][i])) piv = r;
        [A[i], A[piv]] = [A[piv], A[i]];
        [b[i], b[piv]] = [b[piv], b[i]];
        for (let r = i + 1; r < m; r++) {
          const factor = A[r][i] / A[i][i];
          for (let c = i; c < m; c++) A[r][c] -= factor * A[i][c];
          b[r] -= factor * b[i];
        }
      }
      const w = new Array(m).fill(0);
      for (let i = m - 1; i >= 0; i--) {
        let sum = b[i];
        for (let c = i + 1; c < m; c++) sum -= A[i][c] * w[c];
        w[i] = sum / A[i][i];
      }
      return w;
    }

    function evalPoly(w, x) {
      return w.reduce((s, wi, i) => s + wi * Math.pow(x, i), 0);
    }

    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">Polynomial Degree: <input id="bv-deg" type="range" min="1" max="10" value="3" /><span id="bv-degv" class="mono">3</span></label>
        <label class="sim-control">Noise: <input id="bv-noise" type="range" min="0.04" max="0.28" step="0.04" value="0.14" /><span id="bv-nv" class="mono">0.14</span></label>
      </div>
      <div class="sim-layout">
        <div class="sim-canvas-box"><canvas id="bv-canvas"></canvas></div>
        <div class="sim-metrics-panel" id="bv-metrics"></div>
      </div>
    `;
    const canvas = container.querySelector("#bv-canvas");
    const metrics = container.querySelector("#bv-metrics");

    function draw() {
      container.querySelector("#bv-degv").textContent = String(degree);
      container.querySelector("#bv-nv").textContent = noise.toFixed(2);
      const rng = mulberry32(77);
      const train = [], test = [];
      for (let i = 0; i < 14; i++) {
        const x = 0.06 + (i / 13) * 0.88;
        const [g] = gaussianPair(rng);
        train.push({ x, y: trueFn(x) + g * noise });
      }
      for (let i = 0; i < 20; i++) {
        const x = 0.05 + rng() * 0.9;
        const [g] = gaussianPair(rng);
        test.push({ x, y: trueFn(x) + g * noise });
      }
      const wCoef = solvePoly(train, degree);

      const { ctx, w, h } = setupCanvas(canvas, 560, 300);
      clearCanvas(ctx, w, h);
      drawAxes(ctx, w, h, "x", "y");
      const toPx = (x, y) => [48 + x * (w - 75), h - 32 - Math.max(-0.2, Math.min(1.2, y)) * (h - 65)];

      // True underlying curve (dashed emerald)
      ctx.strokeStyle = "rgba(16, 185, 129, 0.65)"; ctx.setLineDash([5, 4]); ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i <= 80; i++) {
        const x = i / 80;
        const [px, py] = toPx(x, trueFn(x));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke(); ctx.setLineDash([]);

      // Fitted polynomial curve (amber)
      ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let i = 0; i <= 100; i++) {
        const x = i / 100;
        const [px, py] = toPx(x, evalPoly(wCoef, x));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      train.forEach((p) => {
        const [px, py] = toPx(p.x, p.y);
        ctx.fillStyle = "#38bdf8"; ctx.beginPath(); ctx.arc(px, py, 5, 0, Math.PI * 2); ctx.fill();
      });

      const trainMse = train.reduce((s, p) => s + (p.y - evalPoly(wCoef, p.x)) ** 2, 0) / train.length;
      const testMse = test.reduce((s, p) => s + (p.y - evalPoly(wCoef, p.x)) ** 2, 0) / test.length;
      const diag = degree <= 2 ? "High Bias (Underfitting)" : degree >= 7 ? "High Variance (Overfitting)" : "Balanced Sweet Spot";

      metrics.innerHTML = `
        <div class="metric-row"><span>Diagnosis</span><span class="metric-val">${diag}</span></div>
        <div class="metric-row"><span>Train MSE</span><span class="metric-val">${trainMse.toFixed(4)}</span></div>
        <div class="metric-row"><span>Test MSE</span><span class="metric-val">${testMse.toFixed(4)}</span></div>
        <div class="sim-caption">Green dashed = True signal. Amber = Degree-${degree} model fit.</div>
      `;
    }
    container.querySelector("#bv-deg").addEventListener("input", (e) => { degree = Number(e.target.value); draw(); });
    container.querySelector("#bv-noise").addEventListener("input", (e) => { noise = Number(e.target.value); draw(); });
    draw();
  }

  // ---------- 23. Imbalanced Data Simulator ----------
  function renderImbalancedData(container) {
    let strategy = "baseline";
    container.innerHTML = `
      <div class="sim-controls">
        <button class="sim-btn active" data-s="baseline">Naive Baseline (No Fix)</button>
        <button class="sim-btn" data-s="weights">class_weight="balanced"</button>
        <button class="sim-btn" data-s="smote">SMOTE Oversampling (Train Only)</button>
      </div>
      <div class="sim-metrics-panel" id="imb-out"></div>
    `;
    const out = container.querySelector("#imb-out");
    const stats = {
      baseline: { acc: "95.2%", prec: "66.7%", rec: "8.0%", f1: "14.3%", tp: 4, fp: 2, fn: 46, tn: 948, note: "95.2% Accuracy hides disaster: 46 of 50 fraud cases were missed!" },
      weights: { acc: "91.8%", prec: "36.1%", rec: "84.0%", f1: "50.5%", tp: 42, fp: 74, fn: 8, tn: 876, note: "Weighting minority errors 19x catches 42/50 fraud cases (Recall leaps 8% -> 84%)." },
      smote: { acc: "93.1%", prec: "41.8%", rec: "82.0%", f1: "55.4%", tp: 41, fp: 57, fn: 9, tn: 893, note: "Synthetic minority neighbors boost both Recall (82%) and F1 (55.4%) on untouched test data." }
    };
    function draw() {
      container.querySelectorAll("[data-s]").forEach((b) => b.classList.toggle("active", b.dataset.s === strategy));
      const s = stats[strategy];
      out.innerHTML = `
        <div class="metric-row"><span>Test Dataset</span><span class="metric-val">950 Legit : 50 Fraud (95:5)</span></div>
        <div class="metric-row"><span>Accuracy (Misleading!)</span><span class="metric-val">${s.acc}</span></div>
        <div class="metric-row"><span>Minority Precision</span><span class="metric-val">${s.prec}</span></div>
        <div class="metric-row"><span>Minority Recall (Fraud Caught)</span><span class="metric-val">${s.rec}</span></div>
        <div class="metric-row"><span>Minority F1-Score</span><span class="metric-val">${s.f1}</span></div>
        <div class="cm-grid">
          <div class="cm-cell" style="background:var(--success-soft)">TP (Fraud Caught)<strong>${s.tp}</strong></div>
          <div class="cm-cell" style="background:var(--danger-soft)">FP (False Alarm)<strong>${s.fp}</strong></div>
          <div class="cm-cell" style="background:var(--warning-soft)">FN (Fraud Missed)<strong>${s.fn}</strong></div>
          <div class="cm-cell" style="background:var(--accent-soft)">TN (Legit OK)<strong>${s.tn}</strong></div>
        </div>
        <div class="intuition-box">${s.note}</div>
      `;
    }
    container.querySelectorAll("[data-s]").forEach((b) => b.addEventListener("click", () => { strategy = b.dataset.s; draw(); }));
    draw();
  }

  // ---------- 24. Scikit-learn Pipeline Simulator ----------
  function renderSklearnPipeline(container) {
    let rawInput = { age: "NaN", income: 75000, city: "Pune" };
    container.innerHTML = `
      <div class="sim-controls">
        <label class="sim-control">Age: <select id="sp-age"><option value="NaN">NaN (Missing)</option><option value="28">28</option><option value="45">45</option></select></label>
        <label class="sim-control">Income: <input id="sp-inc" type="number" value="75000" step="5000" style="width:95px" /></label>
        <label class="sim-control">City: <select id="sp-city"><option>Pune</option><option>Delhi</option><option>UnseenCity</option></select></label>
      </div>
      <div class="sim-metrics-panel" id="sp-out"></div>
    `;
    const out = container.querySelector("#sp-out");

    function draw() {
      const imputedAge = rawInput.age === "NaN" ? 34.0 : Number(rawInput.age);
      const scaledAge = ((imputedAge - 34) / 10).toFixed(2);
      const scaledInc = ((rawInput.income - 60000) / 25000).toFixed(2);
      const ohe = rawInput.city === "Pune" ? "[0, 1]" : rawInput.city === "Delhi" ? "[1, 0]" : "[0, 0] (handle_unknown='ignore')";
      const prob = (1 / (1 + Math.exp(-(0.6 * Number(scaledInc) + 0.3 * Number(scaledAge))))).toFixed(2);

      out.innerHTML = `
        <div class="metric-row"><span>Step 1 · SimpleImputer</span><span class="mono">age: ${rawInput.age} -> ${imputedAge}</span></div>
        <div class="metric-row"><span>Step 2 · StandardScaler</span><span class="mono">[${scaledAge}, ${scaledInc}]</span></div>
        <div class="metric-row"><span>Step 3 · OneHotEncoder</span><span class="mono">city="${rawInput.city}" -> ${ohe}</span></div>
        <div class="metric-row"><span>Step 4 · Classifier.predict_proba</span><span class="metric-val">P(Buy=1) = ${prob}</span></div>
      `;
    }
    container.querySelector("#sp-age").addEventListener("change", (e) => { rawInput.age = e.target.value; draw(); });
    container.querySelector("#sp-inc").addEventListener("input", (e) => { rawInput.income = Number(e.target.value) || 0; draw(); });
    container.querySelector("#sp-city").addEventListener("change", (e) => { rawInput.city = e.target.value; draw(); });
    draw();
  }

  // ---------- 25. Model Persistence Simulator ----------
  function renderModelPersistence(container) {
    let saved = false;
    let compress = 3;
    container.innerHTML = `
      <div class="sim-controls">
        <button class="sim-btn primary" id="mp-save">1. joblib.dump(pipeline, compress=${compress})</button>
        <button class="sim-btn" id="mp-load" ${saved ? "" : "disabled"}>2. joblib.load() &amp; Predict</button>
      </div>
      <div class="sim-metrics-panel" id="mp-out">
        <div class="metric-row"><span>Disk Artifact</span><span class="metric-val">Not saved yet</span></div>
        <div>Click <strong>joblib.dump()</strong> to serialize the fitted Pipeline, then test instant reload &amp; inference!</div>
      </div>
    `;
    const saveBtn = container.querySelector("#mp-save");
    const loadBtn = container.querySelector("#mp-load");
    const out = container.querySelector("#mp-out");

    saveBtn.addEventListener("click", () => {
      saved = true;
      loadBtn.disabled = false;
      out.innerHTML = `
        <div class="metric-row"><span>Saved File</span><span class="metric-val">capstone_model.joblib (142 KB)</span></div>
        <div class="metric-row"><span>Training Time Saved</span><span class="metric-val">18.4s -> 0s</span></div>
        <div>Artifact serialized cleanly (imputer + scaler + encoder + estimator bundled together).</div>
      `;
    });
    loadBtn.addEventListener("click", () => {
      out.innerHTML = `
        <div class="metric-row"><span>Reload Latency</span><span class="metric-val">4.1 ms</span></div>
        <div class="metric-row"><span>Prediction Output</span><span class="metric-val">Class = 1 (Confidence: 0.89)</span></div>
        <div class="intuition-box">Verified: Reloaded pipeline prediction matches pre-save prediction identically!</div>
      `;
    });
  }

  const REGISTRY = {
    workflow: renderWorkflow,
    mlTypes: renderMlTypes,
    dataExplorer: renderDataExplorer,
    pandasOps: renderPandasOps,
    dataCleaning: renderDataCleaning,
    edaStats: renderEdaStats,
    vizLab: renderVizLab,
    supervisedIntro: renderSupervisedIntro,
    linearRegression: renderLinearRegression,
    logisticRegression: renderLogisticRegression,
    knn: renderKnn,
    classificationMetrics: renderClassificationMetrics,
    kmeans: renderKmeans,
    hierarchical: renderHierarchical,
    clusterValidation: renderClusterValidation,
    pca: renderPca,
    customerSegmentation: renderCustomerSegmentation,
    featureScaling: renderFeatureScaling,
    encoding: renderEncoding,
    trainTestSplit: renderTrainTestSplit,
    crossValidation: renderCrossValidation,
    biasVariance: renderBiasVariance,
    imbalancedData: renderImbalancedData,
    sklearnPipeline: renderSklearnPipeline,
    modelPersistence: renderModelPersistence
  };

  return {
    mount(simId, container) {
      const fn = REGISTRY[simId];
      if (!fn) {
        container.innerHTML = `<div class="sim-caption">Simulation not available for ${simId}.</div>`;
        return;
      }
      fn(container);
    }
  };
})();
