"use strict";

// All model and source text is inserted with textContent, never as HTML.
const $ = (id) => document.getElementById(id);
let sessionId = null;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function addTurn(kind, text) {
  const turn = element("article", `turn ${kind}`);
  const body = element("p", "", text);
  turn.append(body);
  $("log").append(turn);
  turn.scrollIntoView({ block: "end" });
  return { turn, body };
}

function headers() {
  const result = { "Content-Type": "application/json" };
  if ($("key").value) result["X-API-Key"] = $("key").value;
  return result;
}

function finish({ turn, body }, result) {
  // The final text replaces the streamed draft: citations are checked after generation.
  body.textContent = result.text;
  if (result.status === "emergency" || result.status === "crisis") {
    turn.classList.add("urgent");
    turn.setAttribute("role", "alert");
  }
  if (result.status === "uncited") {
    turn.append(element("p", "warning", "This answer cites no source. Please verify it."));
  }
  if (result.sources.length) {
    const list = element("ul", "sources");
    for (const source of result.sources) {
      const item = element("li");
      const link = element("a", "", `[${source.id}] ${source.title}: ${source.section}`);
      if (source.url.startsWith("https://")) link.href = source.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      item.append(link);
      list.append(item);
    }
    turn.append(list);
  }
}

async function ask(message) {
  addTurn("user", message);
  const reply = addTurn("assistant", "…");
  const response = await fetch("/api/chat/stream", {
    method: "POST",
    headers: headers(),
    body: JSON.stringify({ message, language: $("language").value, session_id: sessionId }),
  });
  if (!response.ok) {
    const reasons = { 401: "The API key is missing or wrong.", 429: "Too many requests. Please wait a minute." };
    reply.body.textContent = reasons[response.status] || "The request could not be processed.";
    return;
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let draft = "";
  let done = false;
  for (;;) {
    const chunk = await reader.read();
    if (chunk.done) break;
    buffer += chunk.value;
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const raw of events) {
      const name = raw.match(/^event: (.*)$/m)?.[1];
      const data = JSON.parse(raw.match(/^data: (.*)$/m)[1]);
      if (name === "session") sessionId = data.session_id;
      if (name === "token") reply.body.textContent = draft += data.text;
      if (name === "done") {
        finish(reply, data);
        done = true;
      }
    }
  }
  if (!done) reply.body.textContent = "The connection was interrupted. Please ask again.";
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = $("message").value.trim();
  if (!message || $("send").disabled) return;
  $("message").value = "";
  $("send").disabled = true;
  try {
    await ask(message);
  } catch {
    addTurn("assistant", "Could not reach the server.");
  } finally {
    $("send").disabled = false;
    $("message").focus();
  }
});

$("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});

$("reset").addEventListener("click", async () => {
  if (sessionId) {
    await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE", headers: headers() });
  }
  sessionId = null;
  $("log").replaceChildren();
});

fetch("/api/languages")
  .then((response) => response.json())
  .then((languages) => {
    for (const language of languages) $("language").append(new Option(language.name, language.code));
  });
