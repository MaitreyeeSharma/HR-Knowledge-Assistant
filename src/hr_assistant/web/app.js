"use strict";

// Unicode escapes keep this file ASCII-only, so it renders correctly whatever charset
// a proxy or editor assumes.
const ELLIPSIS = "\u2026";
const SEPARATOR = " \u00b7 ";

const byId = (id) => document.getElementById(id);

function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) {
    node.className = className;
  }
  return node;
}

async function errorMessage(response, fallback) {
  try {
    const body = await response.json();
    return body?.error?.message ?? fallback;
  } catch {
    return fallback;
  }
}

async function loadDocuments() {
  try {
    const response = await fetch("/documents");
    if (!response.ok) {
      throw new Error(await errorMessage(response, "Document catalog unavailable."));
    }
    const data = await response.json();
    for (const doc of data.documents) {
      const option = element("option", doc.name);
      option.value = doc.name;
      byId("document").append(option);
    }
  } catch (error) {
    byId("status").textContent = error.message || "Document catalog unavailable.";
  }
}

function renderSources(sources) {
  const container = byId("sources");
  container.replaceChildren();
  if (!sources.length) {
    container.textContent = "No relevant evidence found.";
    return;
  }
  for (const source of sources) {
    const box = element("div", "", "source");
    box.append(
      element("strong", `[${source.citation}] ${source.document}${SEPARATOR}page ${source.page}`),
      element("p", `Score: ${source.score}`, "small"),
      element("p", source.text),
    );
    container.append(box);
  }
}

async function askQuestion(event) {
  event.preventDefault();
  const submit = byId("submit");
  submit.disabled = true;
  byId("status").textContent = `Searching${ELLIPSIS}`;
  byId("sources").replaceChildren();

  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: byId("question").value,
        document: byId("document").value || null,
        limit: Number(byId("limit").value),
      }),
    });
    if (!response.ok) {
      throw new Error(await errorMessage(response, "Could not retrieve an answer."));
    }
    const data = await response.json();
    byId("answer").textContent = data.answer;
    byId("status").textContent =
      `${data.mode.replaceAll("_", " ")}${SEPARATOR}${data.latency_ms} ms`;
    renderSources(data.sources);
  } catch (error) {
    byId("status").textContent = error.message || "Could not retrieve an answer.";
    byId("answer").textContent = "Please retry.";
  } finally {
    submit.disabled = false;
  }
}

const percent = (value) => (value === null ? "n/a" : `${(value * 100).toFixed(0)}%`);

async function runBenchmark() {
  const button = byId("benchmark");
  button.disabled = true;
  byId("metrics").textContent = `Evaluating${ELLIPSIS}`;

  try {
    const response = await fetch("/evaluation");
    if (!response.ok) {
      throw new Error(await errorMessage(response, "Benchmark unavailable."));
    }
    const data = await response.json();
    byId("metrics").replaceChildren(
      element("div", `Recall@${data.k}: ${percent(data.recall_at_k)}`, "metric"),
      element("div", `MRR: ${data.mrr === null ? "n/a" : data.mrr.toFixed(2)}`, "metric"),
      element("div", `Negative-query abstention: ${percent(data.abstention_rate)}`, "metric"),
    );
    const details = element("details");
    details.append(element("summary", `Inspect ${data.questions} benchmark cases`));
    for (const result of data.results) {
      const outcome = result.success ? "Pass" : "Miss";
      details.append(element("p", `${outcome}${SEPARATOR}${result.question}`, "small"));
    }
    byId("cases").replaceChildren(details);
  } catch (error) {
    byId("metrics").textContent = error.message || "Benchmark unavailable.";
  } finally {
    button.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  byId("ask-form").addEventListener("submit", askQuestion);
  byId("benchmark").addEventListener("click", runBenchmark);
  loadDocuments();
});
