(() => {
  const DATA = window.ML_SYLLABUS;
  const STORAGE_DONE_KEY = "ml_capstone_done_v1";
  const STORAGE_THEME_KEY = "ml_capstone_theme_v1";

  const flatTopics = [];
  DATA.units.forEach((u) => {
    u.topics.forEach((t) => flatTopics.push({ unit: u, topic: t }));
  });

  let state = {
    view: "overview", // overview | topic | quiz
    topicId: flatTopics[0].topic.id,
    search: "",
    collapsedUnits: {},
    done: new Set(JSON.parse(localStorage.getItem(STORAGE_DONE_KEY) || "[]")),
    quizIdx: 0,
    quizScore: 0,
    quizSelected: null
  };

  const els = {
    sidebar: document.getElementById("sidebar"),
    backdrop: document.getElementById("sidebar-backdrop"),
    nav: document.getElementById("sidebar-nav"),
    main: document.getElementById("main-content"),
    breadcrumb: document.getElementById("breadcrumb"),
    search: document.getElementById("topic-search"),
    progressLabel: document.getElementById("progress-label"),
    progressFill: document.getElementById("progress-bar-fill"),
    themeBtn: document.getElementById("theme-toggle-btn")
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function saveDone() {
    localStorage.setItem(STORAGE_DONE_KEY, JSON.stringify([...state.done]));
  }

  function updateProgressUI() {
    const total = flatTopics.length;
    const count = state.done.size;
    els.progressLabel.textContent = `${count} / ${total} topics`;
    els.progressFill.style.width = `${Math.round((count / total) * 100)}%`;
  }

  function renderSidebar() {
    const q = state.search.trim().toLowerCase();
    els.nav.innerHTML = DATA.units
      .map((u) => {
        const matched = u.topics.filter(
          (t) =>
            !q ||
            t.title.toLowerCase().includes(q) ||
            t.summary.toLowerCase().includes(q) ||
            u.title.toLowerCase().includes(q)
        );
        if (q && matched.length === 0) return "";
        const collapsed = !q && state.collapsedUnits[u.id];
        return `
          <div class="unit-group ${collapsed ? "collapsed" : ""}">
            <button class="unit-header-btn" data-unit="${u.id}">
              <span>Unit ${u.number}: ${escapeHtml(u.title)}</span>
              <span class="unit-badge">${u.hours}h</span>
            </button>
            <div class="unit-topics">
              ${matched
                .map((t) => {
                  const isActive = state.view === "topic" && state.topicId === t.id;
                  const isDone = state.done.has(t.id);
                  return `
                    <button class="topic-link ${isActive ? "active" : ""}" data-topic="${t.id}">
                      <span>${escapeHtml(t.title)}</span>
                      <span class="topic-link-meta">
                        ${isDone ? '<span class="done-check" title="Completed">✓</span>' : ""}
                        <span class="sim-dot" title="Interactive Simulation"></span>
                      </span>
                    </button>
                  `;
                })
                .join("")}
            </div>
          </div>
        `;
      })
      .join("");

    els.nav.querySelectorAll("[data-unit]").forEach((btn) =>
      btn.addEventListener("click", () => {
        const uid = btn.dataset.unit;
        state.collapsedUnits[uid] = !state.collapsedUnits[uid];
        renderSidebar();
      })
    );
    els.nav.querySelectorAll("[data-topic]").forEach((btn) =>
      btn.addEventListener("click", () => {
        openTopic(btn.dataset.topic);
        closeMobileSidebar();
      })
    );
  }

  function renderOverview() {
    state.view = "overview";
    els.breadcrumb.textContent = "Overview / ML Capstone Syllabus (Units 1–4)";
    renderSidebar();

    els.main.innerHTML = `
      <section class="hero-banner">
        <div class="hero-tag">ML Capstone Study &amp; Simulation Studio</div>
        <h1>Machine Learning Syllabus — Notes &amp; Live Simulations</h1>
        <p>
          Clear, exam-ready explanation notes paired with interactive simulations for all
          <strong>4 Units (41 Hours · 27 Topics)</strong>: from Foundations &amp; Pandas EDA to
          Supervised Models, Unsupervised Clustering/PCA, and Scikit-learn Pipelines.
        </p>
        <div class="hero-stats">
          <div class="stat-chip"><strong>4</strong> Units Covered</div>
          <div class="stat-chip"><strong>${flatTopics.length}</strong> Interactive Topic Labs</div>
          <div class="stat-chip"><strong>${state.done.size}/${flatTopics.length}</strong> Completed</div>
          <button class="pill-btn accent" id="start-first-btn">Start Unit 1 →</button>
        </div>
      </section>

      <section class="units-grid">
        ${DATA.units
          .map(
            (u) => `
          <article class="unit-card">
            <div class="unit-card-top">
              <span class="unit-badge">Unit ${u.number} · ${u.hours} Hours</span>
              <span class="mono" style="font-size:0.76rem;color:var(--text-muted);">${
                u.topics.filter((t) => state.done.has(t.id)).length
              }/${u.topics.length} done</span>
            </div>
            <h2>${escapeHtml(u.title)}</h2>
            <p style="margin:0;font-size:0.86rem;color:var(--text-muted);">${escapeHtml(u.description)}</p>
            <ul class="unit-card-topics">
              ${u.topics
                .map(
                  (t) => `
                <li>
                  <button class="unit-card-topic-btn" data-open="${t.id}">
                    <span>${escapeHtml(t.title)}</span>
                    <span>${state.done.has(t.id) ? "✓" : "→"}</span>
                  </button>
                </li>
              `
                )
                .join("")}
            </ul>
          </article>
        `
          )
          .join("")}
      </section>
    `;

    els.main.querySelector("#start-first-btn").addEventListener("click", () => openTopic(flatTopics[0].topic.id));
    els.main.querySelectorAll("[data-open]").forEach((btn) =>
      btn.addEventListener("click", () => openTopic(btn.dataset.open))
    );
  }

  function openTopic(topicId) {
    const idx = flatTopics.findIndex((item) => item.topic.id === topicId);
    if (idx === -1) return;
    state.view = "topic";
    state.topicId = topicId;
    const { unit, topic } = flatTopics[idx];
    const prev = idx > 0 ? flatTopics[idx - 1] : null;
    const next = idx < flatTopics.length - 1 ? flatTopics[idx + 1] : null;
    const isDone = state.done.has(topic.id);

    els.breadcrumb.textContent = `Unit ${unit.number}: ${unit.title} / ${topic.title}`;
    renderSidebar();

    els.main.innerHTML = `
      <div class="topic-header">
        <div>
          <span class="topic-unit-pill">Unit ${unit.number} · ${escapeHtml(unit.title)}</span>
          <h1>${escapeHtml(topic.title)}</h1>
          <p class="topic-summary">${escapeHtml(topic.summary)}</p>
        </div>
        <button id="toggle-done-btn" class="complete-btn ${isDone ? "completed" : ""}">
          ${isDone ? "✓ Completed" : "○ Mark as Studied"}
        </button>
      </div>

      <div class="note-grid">
        <section class="card">
          <h3>Short Explanation Notes</h3>
          ${topic.explanation.map((p) => `<p>${escapeHtml(p)}</p>`).join("")}
          ${topic.intuition ? `<div class="intuition-box"><strong>Intuition:</strong> ${escapeHtml(topic.intuition)}</div>` : ""}
        </section>

        ${
          topic.formulas
            ? `<section class="card">
                <h3>Core Formulas &amp; Rules</h3>
                ${topic.formulas.map((f) => `<div class="formula-box">${escapeHtml(f)}</div>`).join("")}
              </section>`
            : ""
        }

        ${
          topic.comparisonTable
            ? `<section class="card">
                <h3>Quick Comparison</h3>
                <div class="comparison-table-wrap">
                  <table class="note-table">
                    <thead><tr>${topic.comparisonTable.headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}</tr></thead>
                    <tbody>${topic.comparisonTable.rows
                      .map((r) => `<tr>${r.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
                      .join("")}</tbody>
                  </table>
                </div>
              </section>`
            : ""
        }

        <section class="card sim-card">
          <h3>
            <span>Interactive Simulation Lab</span>
            <span class="sim-badge">${escapeHtml(topic.simTitle || "Live Lab")}</span>
          </h3>
          <div id="sim-mount"></div>
        </section>

        <section class="card">
          <h3>Python / Scikit-learn Snippet</h3>
          <div class="code-block-wrap">
            <div class="code-header">
              <span>python</span>
              <button class="copy-btn" id="copy-code-btn">Copy</button>
            </div>
            <pre class="code-pre"><code>${escapeHtml(topic.code)}</code></pre>
          </div>
        </section>

        <section class="card">
          <h3>Key Takeaways (Exam &amp; Viva Ready)</h3>
          <ul class="bullet-list">
            ${topic.keyPoints.map((k) => `<li>${escapeHtml(k)}</li>`).join("")}
          </ul>
        </section>
      </div>

      <div class="topic-footer-nav">
        ${
          prev
            ? `<button class="nav-card-btn" id="nav-prev">
                <span class="nav-card-dir">← Previous Topic</span>
                <span class="nav-card-title">${escapeHtml(prev.topic.title)}</span>
               </button>`
            : `<div></div>`
        }
        ${
          next
            ? `<button class="nav-card-btn next" id="nav-next">
                <span class="nav-card-dir">Next Topic →</span>
                <span class="nav-card-title">${escapeHtml(next.topic.title)}</span>
               </button>`
            : ""
        }
      </div>
    `;

    // Mount simulation
    window.ML_SIMULATIONS.mount(topic.simId, document.getElementById("sim-mount"));

    // Wire actions
    document.getElementById("toggle-done-btn").addEventListener("click", () => {
      if (state.done.has(topic.id)) state.done.delete(topic.id);
      else state.done.add(topic.id);
      saveDone();
      updateProgressUI();
      openTopic(topic.id);
    });

    const copyBtn = document.getElementById("copy-code-btn");
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(topic.code);
        copyBtn.textContent = "Copied!";
        setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
      } catch {
        copyBtn.textContent = "Copy manually";
      }
    });

    if (prev) document.getElementById("nav-prev").addEventListener("click", () => openTopic(prev.topic.id));
    if (next) document.getElementById("nav-next").addEventListener("click", () => openTopic(next.topic.id));
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function renderQuiz() {
    state.view = "quiz";
    els.breadcrumb.textContent = "Capstone Viva Quiz / All 4 Units";
    renderSidebar();

    const qs = DATA.quiz;
    if (state.quizIdx >= qs.length) {
      els.main.innerHTML = `
        <section class="card" style="max-width:680px;margin:20px auto;text-align:center;">
          <h2>Viva Quiz Complete!</h2>
          <p style="font-size:1.25rem;margin:12px 0;">Your Score: <strong class="metric-val">${state.quizScore} / ${qs.length}</strong></p>
          <p style="color:var(--text-muted);">Review any missed units in the interactive labs or retake the quiz.</p>
          <div style="display:flex;gap:10px;justify-content:center;margin-top:16px;">
            <button class="pill-btn accent" id="quiz-retry">Retake Quiz</button>
            <button class="pill-btn" id="quiz-home">Back to Syllabus Map</button>
          </div>
        </section>
      `;
      document.getElementById("quiz-retry").addEventListener("click", () => {
        state.quizIdx = 0;
        state.quizScore = 0;
        state.quizSelected = null;
        renderQuiz();
      });
      document.getElementById("quiz-home").addEventListener("click", renderOverview);
      return;
    }

    const item = qs[state.quizIdx];
    els.main.innerHTML = `
      <section class="card" style="max-width:740px;margin:10px auto;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
          <span class="unit-badge">Question ${state.quizIdx + 1} of ${qs.length}</span>
          <span class="mono" style="font-size:0.84rem;">Score: ${state.quizScore}</span>
        </div>
        <h2 style="margin-top:0;font-size:1.18rem;">${escapeHtml(item.q)}</h2>
        <div id="quiz-opts" style="margin-top:14px;">
          ${item.options
            .map((opt, i) => {
              let cls = "quiz-option";
              if (state.quizSelected !== null) {
                if (i === item.answer) cls += " correct";
                else if (i === state.quizSelected) cls += " wrong";
              }
              return `<button class="${cls}" data-opt="${i}" ${state.quizSelected !== null ? "disabled" : ""}>${escapeHtml(opt)}</button>`;
            })
            .join("")}
        </div>
        ${
          state.quizSelected !== null
            ? `<div class="intuition-box" style="margin-top:12px;">
                <strong>${state.quizSelected === item.answer ? "Correct!" : "Review:"}</strong> ${escapeHtml(item.explain)}
               </div>
               <div style="margin-top:14px;text-align:right;">
                 <button class="pill-btn accent" id="quiz-next">${state.quizIdx === qs.length - 1 ? "Finish Quiz" : "Next Question →"}</button>
               </div>`
            : ""
        }
      </section>
    `;

    els.main.querySelectorAll("[data-opt]").forEach((btn) =>
      btn.addEventListener("click", () => {
        const chosen = Number(btn.dataset.opt);
        state.quizSelected = chosen;
        if (chosen === item.answer) state.quizScore++;
        renderQuiz();
      })
    );
    const nextBtn = document.getElementById("quiz-next");
    if (nextBtn) {
      nextBtn.addEventListener("click", () => {
        state.quizIdx++;
        state.quizSelected = null;
        renderQuiz();
      });
    }
  }

  function openMobileSidebar() {
    els.sidebar.classList.add("open");
    els.backdrop.classList.add("open");
  }

  function closeMobileSidebar() {
    els.sidebar.classList.remove("open");
    els.backdrop.classList.remove("open");
  }

  function initTheme() {
    const saved = localStorage.getItem(STORAGE_THEME_KEY) || "dark";
    document.documentElement.setAttribute("data-theme", saved);
    els.themeBtn.textContent = saved === "dark" ? "☀" : "☾";
  }

  // Event listeners
  els.search.addEventListener("input", (e) => {
    state.search = e.target.value;
    renderSidebar();
  });

  document.getElementById("overview-btn").addEventListener("click", renderOverview);
  document.getElementById("quiz-btn").addEventListener("click", () => {
    state.quizIdx = 0;
    state.quizScore = 0;
    state.quizSelected = null;
    renderQuiz();
  });

  document.getElementById("reset-progress-btn").addEventListener("click", () => {
    state.done.clear();
    saveDone();
    updateProgressUI();
    if (state.view === "overview") renderOverview();
    else if (state.view === "topic") openTopic(state.topicId);
    else renderSidebar();
  });

  els.themeBtn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem(STORAGE_THEME_KEY, next);
    els.themeBtn.textContent = next === "dark" ? "☀" : "☾";
  });

  document.getElementById("menu-toggle-btn").addEventListener("click", openMobileSidebar);
  document.getElementById("sidebar-close-btn").addEventListener("click", closeMobileSidebar);
  els.backdrop.addEventListener("click", closeMobileSidebar);

  // Boot
  initTheme();
  updateProgressUI();
  renderOverview();
})();
