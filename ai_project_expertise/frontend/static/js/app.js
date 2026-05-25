const state = {
  filters: null,
  selectedApplicationId: null,
  requestTimer: null,
  activeDatasetView: "all",
  isDetailOpen: false,
};

const elements = {
  apiStatus: document.querySelector("#apiStatus"),
  datasetViews: document.querySelector("#datasetViews"),
  activeViewDescription: document.querySelector("#activeViewDescription"),
  metricCards: document.querySelector("#metricCards"),
  sourceFilters: document.querySelector("#sourceFilters"),
  decisionFilters: document.querySelector("#decisionFilters"),
  searchInput: document.querySelector("#searchInput"),
  minScore: document.querySelector("#minScore"),
  maxScore: document.querySelector("#maxScore"),
  resetFilters: document.querySelector("#resetFilters"),
  refreshButton: document.querySelector("#refreshButton"),
  rankingCounter: document.querySelector("#rankingCounter"),
  rankingBody: document.querySelector("#rankingBody"),
  decisionDistribution: document.querySelector("#decisionDistribution"),
  detailModal: document.querySelector("#detailModal"),
  closeDetailModal: document.querySelector("#closeDetailModal"),
  detailTitle: document.querySelector("#detailTitle"),
  detailSyntheticNote: document.querySelector("#detailSyntheticNote"),
  detailScore: document.querySelector("#detailScore"),
  detailDecision: document.querySelector("#detailDecision"),
  detailRecommendation: document.querySelector("#detailRecommendation"),
  detailLimit: document.querySelector("#detailLimit"),
  detailRanks: document.querySelector("#detailRanks"),
  detailExpertScore: document.querySelector("#detailExpertScore"),
  detailExpertNote: document.querySelector("#detailExpertNote"),
  detailModelScore: document.querySelector("#detailModelScore"),
  detailModelNote: document.querySelector("#detailModelNote"),
  groupScores: document.querySelector("#groupScores"),
  criteriaBody: document.querySelector("#criteriaBody"),
};

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Ошибка API: ${response.status}`);
  }
  return response.json();
}

function setStatus(text, mode = "") {
  elements.apiStatus.textContent = text;
  elements.apiStatus.className = `status-pill ${mode}`.trim();
}

function formatNumber(value, digits = 3) {
  const numeric = Number(value);
  if (Number.isNaN(numeric)) {
    return "-";
  }
  return numeric.toFixed(digits);
}

function decisionClass(value) {
  if (value === "Требует доработки") {
    return "warning";
  }
  if (value === "Низкий приоритет") {
    return "danger";
  }
  return "";
}

function renderMetrics(metrics) {
  elements.metricCards.innerHTML = Object.entries(metrics)
    .map(
      ([label, value]) => `
        <article class="metric-card">
          <span>${label}</span>
          <strong>${value}</strong>
        </article>
      `,
    )
    .join("");
}

function renderCheckboxes(container, name, values) {
  container.innerHTML = values
    .map(
      (value) => `
        <label>
          <input type="checkbox" name="${name}" value="${value}" checked />
          ${value}
        </label>
      `,
    )
    .join("");
}

function renderDistribution(rows) {
  const maxValue = Math.max(...rows.map((row) => row.applications_count), 1);
  elements.decisionDistribution.innerHTML = rows
    .map((row) => {
      const width = (row.applications_count / maxValue) * 100;
      return `
        <div class="distribution-row">
          <div>
            <span>${row.decision_group}</span>
            <strong>${row.applications_count}</strong>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width: ${width}%"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderDatasetViews(rows) {
  elements.datasetViews.innerHTML = rows
    .map(
      (row) => `
        <button
          class="view-tab ${row.key === state.activeDatasetView ? "active" : ""}"
          type="button"
          data-view-key="${row.key}"
        >
          <span>${row.label}</span>
          <strong>${row.applications_count}</strong>
        </button>
      `,
    )
    .join("");

  for (const button of elements.datasetViews.querySelectorAll(".view-tab")) {
    button.addEventListener("click", () => {
      switchDatasetView(button.dataset.viewKey).catch(showError);
    });
  }
}

function updateActiveViewDescription(activeView) {
  elements.activeViewDescription.textContent = `${activeView.label}: ${activeView.description} Всего заявок в режиме: ${activeView.applications_count}.`;
}

function getCheckedValues(name) {
  return Array.from(document.querySelectorAll(`input[name="${name}"]:checked`)).map(
    (input) => input.value,
  );
}

function buildRankingUrl() {
  const params = new URLSearchParams();
  params.set("dataset_view", state.activeDatasetView);
  for (const value of getCheckedValues("sourceType")) {
    params.append("source_type", value);
  }
  for (const value of getCheckedValues("decisionGroup")) {
    params.append("decision_group", value);
  }
  if (elements.minScore.value !== "") {
    params.set("min_score", elements.minScore.value);
  }
  if (elements.maxScore.value !== "") {
    params.set("max_score", elements.maxScore.value);
  }
  if (elements.searchInput.value.trim()) {
    params.set("search", elements.searchInput.value.trim());
  }
  params.set("limit", "500");
  return `/api/ranking?${params.toString()}`;
}

async function loadOverview() {
  const data = await fetchJson(`/api/overview?dataset_view=${state.activeDatasetView}`);
  renderMetrics(data.metrics);
  renderDistribution(data.decision_distribution);
  updateActiveViewDescription(data.active_view);
}

async function loadRanking() {
  const data = await fetchJson(buildRankingUrl());
  elements.rankingCounter.textContent = `${data.total} заявок`;
  renderRanking(data.rows);
  syncSelectionWithRanking(data.rows);
}

function renderRanking(rows) {
  elements.rankingBody.innerHTML = rows
    .map(
      (row) => `
        <tr data-application-id="${row.application_id || ""}">
          <td>${row["Ранг"]}</td>
          <td>${row["Проект"]}</td>
          <td>${row["Источник"]}</td>
          <td>${row["Набор"]}</td>
          <td>${formatNumber(row["Эксперт"])}</td>
          <td>${formatNumber(row["Модель"])}</td>
          <td><strong>${formatNumber(row["DSS-балл"])}</strong></td>
          <td><span class="decision-tag ${decisionClass(row["Группа решения"])}">${row["Группа решения"]}</span></td>
          <td>${row["Ограничивающий блок"]}</td>
        </tr>
      `,
    )
    .join("");

  for (const row of elements.rankingBody.querySelectorAll("tr")) {
    row.addEventListener("click", () => loadApplication(Number(row.dataset.applicationId), true));
  }
}

function updateSelectedRowHighlight() {
  for (const row of elements.rankingBody.querySelectorAll("tr")) {
    row.classList.toggle(
      "selected",
      Number(row.dataset.applicationId) === state.selectedApplicationId,
    );
  }
}

function syncSelectionWithRanking(rows) {
  if (rows.length === 0) {
    state.selectedApplicationId = null;
    closeDetailModal();
    clearDetail();
    return;
  }

  const rowIds = rows.map((row) => Number(row.application_id));
  if (state.selectedApplicationId !== null && !rowIds.includes(state.selectedApplicationId)) {
    state.selectedApplicationId = null;
    closeDetailModal();
    clearDetail();
  }

  updateSelectedRowHighlight();

  if (state.isDetailOpen && state.selectedApplicationId !== null) {
    loadApplication(state.selectedApplicationId, false).catch(showError);
  }
}

async function loadApplication(applicationId, openModal = true) {
  const data = await fetchJson(`/api/applications/${applicationId}`);
  state.selectedApplicationId = applicationId;
  renderApplication(data);
  updateSelectedRowHighlight();
  if (openModal) {
    openDetailModal();
  }
}

function renderApplication(data) {
  const application = data.application;
  elements.detailTitle.textContent = application.project_title;
  const isSyntheticStress = application.source_type === "synthetic_stress";
  elements.detailSyntheticNote.classList.toggle("hidden", !isSyntheticStress);
  elements.detailScore.textContent = formatNumber(application.final_dss_score);
  elements.detailDecision.textContent = application.decision_group;
  elements.detailRecommendation.textContent = application.recommended_action;
  elements.detailLimit.textContent =
    application.limiting_block || application.relative_limiting_block;
  elements.detailRanks.textContent = `Общий ранг: ${application.rank_overall}; набор: ${application.split}.`;
  elements.detailExpertScore.textContent = formatNumber(application.total_score);
  elements.detailExpertNote.textContent = isSyntheticStress
    ? "Для этой заявки нет экспертной оценки."
    : `Решение эксперта: ${application.investment_decision || "-"}.`;
  elements.detailModelScore.textContent = formatNumber(application.model_score);
  elements.detailModelNote.textContent = isSyntheticStress
    ? "Ошибка не рассчитывается, потому что экспертная оценка отсутствует."
    : `Абсолютная ошибка итогового балла: ${formatNumber(application.absolute_total_score_error)}.`;
  renderGroupScores(data.group_scores);
  renderCriteria(data.criteria);
}

function renderGroupScores(rows) {
  elements.groupScores.innerHTML = rows
    .map((row) => {
      const score = Number(row["Балл"]);
      return `
        <div class="bar-row">
          <div>
            <span>${row["Группа критериев"]}</span>
            <strong>${formatNumber(score)}</strong>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width: ${Math.max(0, Math.min(score, 10)) * 10}%"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderCriteria(rows) {
  elements.criteriaBody.innerHTML = rows
    .map(
      (row) => `
        <tr>
          <td>${row["Код"]}</td>
          <td>${row["Критерий"]}</td>
          <td>${row["Группа"]}</td>
          <td>${formatNumber(row["Эксперт"], 2)}</td>
          <td>${formatNumber(row["Модель"], 2)}</td>
          <td><strong>${formatNumber(row["Ошибка"], 2)}</strong></td>
        </tr>
      `,
    )
    .join("");
}

function clearDetail() {
  elements.detailTitle.textContent = "Проект не найден";
  elements.detailSyntheticNote.classList.add("hidden");
  elements.detailScore.textContent = "0.000";
  elements.detailDecision.textContent = "-";
  elements.detailRecommendation.textContent = "Выберите проект из рейтинга.";
  elements.detailLimit.textContent = "-";
  elements.detailRanks.textContent = "-";
  elements.detailExpertScore.textContent = "-";
  elements.detailExpertNote.textContent = "Итоговый балл из expert_reviews.";
  elements.detailModelScore.textContent = "-";
  elements.detailModelNote.textContent = "Средний прогноз выбранной модели по критериям.";
  elements.groupScores.innerHTML = "";
  elements.criteriaBody.innerHTML = `
    <tr>
      <td colspan="6" class="muted-row">Нет данных для отображения</td>
    </tr>
  `;
}

function openDetailModal() {
  state.isDetailOpen = true;
  elements.detailModal.classList.remove("hidden");
  elements.detailModal.setAttribute("aria-hidden", "false");
}

function closeDetailModal() {
  state.isDetailOpen = false;
  elements.detailModal.classList.add("hidden");
  elements.detailModal.setAttribute("aria-hidden", "true");
}

function resetFiltersToDefault() {
  elements.searchInput.value = "";
  elements.minScore.value = state.filters.score_min.toFixed(1);
  elements.maxScore.value = state.filters.score_max.toFixed(1);
  for (const input of document.querySelectorAll("input[type='checkbox']")) {
    input.checked = true;
  }
}

async function switchDatasetView(viewKey) {
  if (viewKey === state.activeDatasetView) {
    return;
  }
  state.activeDatasetView = viewKey;
  state.selectedApplicationId = null;
  resetFiltersToDefault();
  clearDetail();
  closeDetailModal();
  renderDatasetViews(state.filters.dataset_views);
  await refreshCurrentView();
}

function scheduleRankingLoad() {
  clearTimeout(state.requestTimer);
  state.requestTimer = setTimeout(() => {
    state.selectedApplicationId = null;
    closeDetailModal();
    clearDetail();
    loadRanking().catch(showError);
  }, 180);
}

function bindEvents() {
  elements.searchInput.addEventListener("input", scheduleRankingLoad);
  elements.minScore.addEventListener("input", scheduleRankingLoad);
  elements.maxScore.addEventListener("input", scheduleRankingLoad);
  elements.sourceFilters.addEventListener("change", scheduleRankingLoad);
  elements.decisionFilters.addEventListener("change", scheduleRankingLoad);
  elements.refreshButton.addEventListener("click", () => refreshCurrentView().catch(showError));
  elements.resetFilters.addEventListener("click", () => {
    state.selectedApplicationId = null;
    closeDetailModal();
    clearDetail();
    resetFiltersToDefault();
    loadRanking().catch(showError);
  });
  elements.closeDetailModal.addEventListener("click", closeDetailModal);
  elements.detailModal.addEventListener("click", (event) => {
    if (event.target === elements.detailModal) {
      closeDetailModal();
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && state.isDetailOpen) {
      closeDetailModal();
    }
  });
}

async function refreshCurrentView() {
  await Promise.all([loadOverview(), loadRanking()]);
  setStatus("Данные загружены", "ready");
}

function showError(error) {
  setStatus("Ошибка данных", "error");
  elements.rankingCounter.textContent = error.message;
}

async function init() {
  try {
    state.filters = await fetchJson("/api/filters");
    renderCheckboxes(elements.sourceFilters, "sourceType", state.filters.source_types);
    renderCheckboxes(
      elements.decisionFilters,
      "decisionGroup",
      state.filters.decision_groups,
    );
    renderDatasetViews(state.filters.dataset_views);
    resetFiltersToDefault();
    clearDetail();
    bindEvents();
    await refreshCurrentView();
  } catch (error) {
    showError(error);
  }
}

init();
