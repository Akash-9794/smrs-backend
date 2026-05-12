const uploadForm = document.querySelector("#uploadForm");
const fileInput = document.querySelector("#fileInput");
const fileName = document.querySelector("#fileName");
const submitButton = document.querySelector("#submitButton");
const dropZone = document.querySelector("#dropZone");
const loadingPanel = document.querySelector("#loadingPanel");
const errorPanel = document.querySelector("#errorPanel");
const results = document.querySelector("#results");
const serviceState = document.querySelector("#serviceState");

const fields = {
  oneLineSummary: document.querySelector("#oneLineSummary"),
  summaryConfidence: document.querySelector("#summaryConfidence"),
  estimatedAccuracy: document.querySelector("#estimatedAccuracy"),
  reportConfidence: document.querySelector("#reportConfidence"),
  metaList: document.querySelector("#metaList"),
  confidenceExplanation: document.querySelector("#confidenceExplanation"),
  patientSummary: document.querySelector("#patientSummary"),
  keyFindings: document.querySelector("#keyFindings"),
  abnormalResults: document.querySelector("#abnormalResults"),
  likelyMeaning: document.querySelector("#likelyMeaning"),
  nextSteps: document.querySelector("#nextSteps"),
  doctorQuestions: document.querySelector("#doctorQuestions"),
  entities: document.querySelector("#entities"),
  redFlags: document.querySelector("#redFlags"),
  technicalSummary: document.querySelector("#technicalSummary"),
  textPreview: document.querySelector("#textPreview"),
  disclaimer: document.querySelector("#disclaimer"),
};

checkHealth();
checkModelStatus();

fileInput.addEventListener("change", () => {
  updateFileName(fileInput.files[0]);
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragging");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  const file = event.dataTransfer.files[0];
  if (!file) return;
  fileInput.files = event.dataTransfer.files;
  updateFileName(file);
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    showError("Please choose a PDF or image report first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  setLoading(true);
  hideError();
  results.classList.add("hidden");

  try {
    const response = await fetch("/analyze-report", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Report analysis failed.");
    }

    renderResults(data);
  } catch (error) {
    showError(error.message || "Something went wrong while analyzing the report.");
  } finally {
    setLoading(false);
  }
});

async function checkHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("bad health");
    serviceState.textContent = "API ready";
    serviceState.classList.add("ok");
    serviceState.classList.remove("bad");
  } catch {
    serviceState.textContent = "API offline";
    serviceState.classList.add("bad");
    serviceState.classList.remove("ok");
  }
}

async function checkModelStatus() {
  try {
    const response = await fetch("/model-status");
    if (!response.ok) return;
    const status = await response.json();
    if (!status.torch_available) {
      serviceState.title = "Pretrained transformer hooks are installed, but torch is not installed. Using optimized fallback ML/rules.";
    } else if (status.medical_ner_active || status.transformer_classifier_active || status.transformer_summary_active) {
      serviceState.title = "Pretrained transformer model support is active.";
    }
  } catch {
    // Health state already covers API availability.
  }
}

function updateFileName(file) {
  fileName.textContent = file ? `${file.name} (${formatBytes(file.size)})` : "No file selected";
}

function setLoading(isLoading) {
  submitButton.disabled = isLoading;
  submitButton.textContent = isLoading ? "Analyzing..." : "Analyze Report";
  loadingPanel.classList.toggle("hidden", !isLoading);
}

function showError(message) {
  errorPanel.textContent = message;
  errorPanel.classList.remove("hidden");
}

function hideError() {
  errorPanel.classList.add("hidden");
  errorPanel.textContent = "";
}

function renderResults(data) {
  const summary = data.summary;

  fields.oneLineSummary.textContent = summary.one_line_summary || "Summary not available.";
  fields.summaryConfidence.textContent = percent(summary.summary_confidence);
  fields.estimatedAccuracy.textContent = percent(summary.estimated_accuracy);
  fields.reportConfidence.textContent = percent(summary.report_type_confidence);

  fields.metaList.innerHTML = "";
  addMeta("File", data.file_name);
  addMeta("Content type", data.content_type);
  addMeta("Pages", data.page_count);
  addMeta("Extraction", data.extraction_method);
  addMeta("Analysis engine", data.analysis_engine);
  addMeta("Report type", summary.report_type);
  addMeta("Patient", summary.patient_name || "Not found");
  addMeta("Date", summary.report_date || "Not found");

  fields.confidenceExplanation.textContent = summary.confidence_explanation || "";
  renderList(fields.patientSummary, summary.patient_friendly_summary);
  renderFindings(fields.keyFindings, summary.key_findings);
  renderFindings(fields.abnormalResults, summary.abnormal_results, "No abnormal results detected by the parser.");
  renderList(fields.likelyMeaning, summary.likely_meaning);
  renderList(fields.nextSteps, summary.recommended_next_steps);
  renderList(fields.doctorQuestions, summary.questions_for_doctor);
  renderEntities(summary.extracted_entities || {});
  renderList(fields.redFlags, summary.red_flags);
  fields.technicalSummary.textContent = summary.technical_summary || "";
  fields.textPreview.textContent = data.extracted_text_preview || "";
  fields.disclaimer.textContent = summary.disclaimer || "";

  results.classList.remove("hidden");
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

function addMeta(label, value) {
  const dt = document.createElement("dt");
  const dd = document.createElement("dd");
  dt.textContent = label;
  dd.textContent = String(value ?? "-");
  fields.metaList.append(dt, dd);
}

function renderList(container, items) {
  container.innerHTML = "";
  const values = Array.isArray(items) && items.length ? items : ["No items found."];
  values.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    container.appendChild(li);
  });
}

function renderFindings(container, findings, emptyText = "No findings found.") {
  container.innerHTML = "";
  if (!Array.isArray(findings) || findings.length === 0) {
    const empty = document.createElement("p");
    empty.textContent = emptyText;
    container.appendChild(empty);
    return;
  }

  findings.forEach((finding) => {
    const card = document.createElement("article");
    card.className = "finding";

    const head = document.createElement("div");
    head.className = "finding-head";

    const titleWrap = document.createElement("div");
    const title = document.createElement("h4");
    title.textContent = finding.title || "Finding";
    const value = document.createElement("p");
    value.className = "finding-value";
    value.textContent = finding.value || "No value";
    titleWrap.append(title, value);

    const tagRow = document.createElement("div");
    tagRow.className = "tag-row";
    tagRow.append(
      tag(finding.interpretation || "unclear"),
      tag(finding.urgency || "monitor"),
      tag(`${percent(finding.confidence)} confidence`)
    );

    head.append(titleWrap, tagRow);

    const explanation = document.createElement("p");
    explanation.textContent = finding.patient_explanation || "";

    card.append(head, explanation);
    container.appendChild(card);
  });
}

function renderEntities(entities) {
  fields.entities.innerHTML = "";
  const entries = Object.entries(entities).filter(([, value]) => {
    return Array.isArray(value) ? value.length > 0 : Boolean(value);
  });

  if (!entries.length) {
    fields.entities.textContent = "No structured entities found.";
    return;
  }

  entries.forEach(([key, value]) => {
    const group = document.createElement("div");
    group.className = "entity-group";

    const label = document.createElement("strong");
    label.textContent = prettifyKey(key);

    const values = document.createElement("div");
    values.className = "entity-values";
    const list = Array.isArray(value) ? value : [value];
    list.forEach((item) => values.appendChild(tag(String(item))));

    group.append(label, values);
    fields.entities.appendChild(group);
  });
}

function tag(text) {
  const span = document.createElement("span");
  span.className = `tag ${String(text).toLowerCase().replace(/\s+/g, "-")}`;
  span.textContent = text;
  return span;
}

function percent(value) {
  const number = Number(value);
  if (Number.isNaN(number)) return "0%";
  return `${Math.round(number * 100)}%`;
}

function formatBytes(bytes) {
  if (!bytes) return "0 KB";
  const units = ["B", "KB", "MB", "GB"];
  let size = bytes;
  let index = 0;
  while (size >= 1024 && index < units.length - 1) {
    size /= 1024;
    index += 1;
  }
  return `${size.toFixed(size >= 10 || index === 0 ? 0 : 1)} ${units[index]}`;
}

function prettifyKey(key) {
  return key.replace(/_/g, " ").replace(/\b\w/g, (char) => char.toUpperCase());
}
