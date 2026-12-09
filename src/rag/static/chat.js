"use strict";
const byId = (id) => document.getElementById(id);
let apiSecret = "";
let history = [];
let busy = false;
let activeRequest = null;
let generation = 0;

function setConnected(connected) {
  byId("connection-state").textContent = connected ? "Workspace connected" : "Not connected";
  byId("connection-state").classList.toggle("connected", connected);
  byId("question").disabled = !connected;
  byId("send").disabled = !connected || busy;
  byId("disconnect").hidden = !connected;
}

function appendMessage(role, text, pending = false) {
  const article = document.createElement("article");
  article.className = `message ${role}${pending ? " pending" : ""}`;
  const header = document.createElement("div");
  header.className = "message-header";
  const badge = document.createElement("span");
  badge.className = "message-badge";
  badge.textContent = role === "user" ? "Y" : "s";
  const name = document.createElement("span");
  name.textContent = role === "user" ? "You" : "Source";
  header.append(badge, name);
  const body = document.createElement("div");
  body.className = "message-body";
  body.textContent = text;
  article.append(header, body);
  byId("messages").append(article);
  byId("welcome").hidden = true;
  byId("messages").classList.add("active");
  article.scrollIntoView({ block: "end" });
  return article;
}

function showSources(article, sources) {
  if (!sources.length) return;
  const label = document.createElement("p");
  label.className = "sources-label";
  label.textContent = "SOURCES";
  const list = document.createElement("div");
  list.className = "source-list";
  for (const source of sources) {
    const chip = document.createElement("span");
    chip.className = "source";
    const location = source.page ? ` · Page ${source.page}` : source.row ? ` · Row ${source.row}` : "";
    chip.textContent = `${source.source || "Indexed source"}${location}`;
    chip.title = `Retrieved source ID: ${source.id}`;
    list.append(chip);
  }
  article.append(label, list);
}

byId("connect-dialog").addEventListener("cancel", (event) => event.preventDefault());
byId("connect-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const secret = byId("api-secret").value.trim();
  byId("connect-button").disabled = true;
  byId("connect-error").textContent = "";
  try {
    const response = await fetch("/v1/session", {
      headers: { "X-API-Key": secret }, signal: AbortSignal.timeout(15000), cache: "no-store",
    });
    if (!response.ok) throw new Error(response.status === 401 ? "Incorrect RAG API secret. Check API_KEYS in .env." : "The server is unavailable. Try again shortly.");
    clearChat();
    apiSecret = secret;
    byId("api-secret").value = "";
    setConnected(true);
    byId("connect-dialog").close();
    byId("question").focus();
  } catch (error) {
    byId("connect-error").textContent = error.name === "TimeoutError" ? "Connection timed out. Check that the API is running." : error.message;
  } finally {
    byId("connect-button").disabled = false;
  }
});

function clearChat() {
  generation += 1;
  if (activeRequest) activeRequest.abort();
  activeRequest = null;
  busy = false;
  history = [];
  byId("messages").replaceChildren();
  byId("messages").classList.remove("active");
  byId("welcome").hidden = false;
  byId("question").value = "";
  byId("notice").textContent = "";
  byId("send").disabled = !apiSecret;
}

byId("new-chat").addEventListener("click", () => { clearChat(); byId("question").focus(); });
byId("new-chat-mobile").addEventListener("click", () => { clearChat(); byId("question").focus(); });
byId("disconnect").addEventListener("click", () => {
  clearChat(); apiSecret = ""; setConnected(false); byId("connect-dialog").showModal();
});
document.querySelectorAll("[data-question]").forEach((button) => button.addEventListener("click", () => {
  if (!apiSecret) { byId("connect-dialog").showModal(); return; }
  if (busy) return;
  byId("question").value = button.dataset.question;
  byId("question").focus();
}));
byId("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!busy) byId("chat-form").requestSubmit();
  }
});

byId("chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = byId("question").value.trim();
  if (!question || busy || !apiSecret) return;
  busy = true;
  const currentGeneration = generation;
  const controller = new AbortController();
  activeRequest = controller;
  const timer = setTimeout(() => controller.abort(), 240000);
  byId("send").disabled = true;
  byId("notice").textContent = "";
  byId("question").value = "";
  const userMessage = appendMessage("user", question);
  const pending = appendMessage("assistant", "Looking through your sources", true);
  try {
    const response = await fetch("/v1/query", {
      method: "POST", headers: { "Content-Type": "application/json", "X-API-Key": apiSecret },
      body: JSON.stringify({ question, k: 6, history: history.slice(-8),
                             language: byId("answer-language").value }), signal: controller.signal,
    });
    if (!response.ok) {
      if (response.status === 401) {
        apiSecret = ""; setConnected(false); byId("connect-dialog").showModal();
        throw new Error("Your API secret was rejected. Reconnect to continue.");
      }
      const problem = await response.json().catch(() => ({}));
      throw new Error(typeof problem.detail === "string" ? problem.detail : "The request could not be completed. Please try again.");
    }
    const result = await response.json();
    if (currentGeneration !== generation) return;
    pending.classList.remove("pending");
    pending.querySelector(".message-body").textContent = result.answer;
    showSources(pending, result.sources || []);
    history.push({ role: "user", content: question.slice(0, 2000) }, { role: "assistant", content: result.answer.slice(0, 2000) });
    history = history.slice(-8);
    pending.scrollIntoView({ block: "end" });
  } catch (error) {
    if (currentGeneration !== generation) return;
    pending.remove(); userMessage.remove();
    byId("question").value = question;
    byId("notice").textContent = error.name === "AbortError" ? "The request timed out. Your question is ready to retry." : error.message;
    if (!byId("messages").children.length) {
      byId("welcome").hidden = false;
      byId("messages").classList.remove("active");
    }
  } finally {
    clearTimeout(timer);
    if (currentGeneration === generation) {
      busy = false; activeRequest = null; byId("send").disabled = !apiSecret;
      if (apiSecret) byId("question").focus();
    }
  }
});

setConnected(false);
byId("connect-dialog").showModal();
