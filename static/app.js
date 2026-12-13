/* ==========================================================================
   MedScope AI — Frontend Workspace Controller
   ========================================================================== */

(() => {
  "use strict";

  const STORAGE_KEY = "medscope_sessions_v1";
  const THEME_KEY = "medscope_theme_v2";
  const DEFAULT_TOP_K = 3;

  const ICONS = {
    assistant: "/static/icons/doctor-ai.png",
    user: "/static/icons/patient-user.png",
    logo: "/static/icons/medical-logo.png",
    document: "/static/icons/document.png",
    copy: "/static/icons/copy.png",
    speaker: "/static/icons/speaker.png",
    close: "/static/icons/close.png",
    sun: "/static/icons/sun.png",
    moon: "/static/icons/moon.png",
  };

  const SUGGESTED_PROMPTS = [
    {
      tag: "Dermatology",
      icon: "/static/icons/dermatology.png",
      title: "Acne Pathophysiology & Care",
      sub: "What causes acne vulgaris and what standard treatments are documented?",
      prompt: "What causes acne and what are the common treatments?",
    },
    {
      tag: "Cardiology",
      icon: "/static/icons/cardiology.png",
      title: "Hypertension Overview",
      sub: "Explain blood pressure categories, risk factors, and warning signs.",
      prompt: "What is hypertension and what are its main risk factors and symptoms?",
    },
    {
      tag: "Hematology",
      icon: "/static/icons/hematology.png",
      title: "Iron Deficiency Anemia",
      sub: "Identify fatigue triggers, dietary factors, and diagnostic indicators.",
      prompt: "What are the symptoms and causes of iron deficiency anemia?",
    },
    {
      tag: "Endocrinology",
      icon: "/static/icons/endocrinology.png",
      title: "Diabetes Mellitus Types",
      sub: "Compare Type 1 and Type 2 diabetes symptoms and management.",
      prompt: "What is the difference between Type 1 and Type 2 diabetes?",
    },
  ];

  // DOM References
  const el = {
    sidebar: document.getElementById("sidebar"),
    mobileBackdrop: document.getElementById("mobileBackdrop"),
    toggleSidebarBtn: document.getElementById("toggleSidebarBtn"),
    closeSidebarBtn: document.getElementById("closeSidebarBtn"),
    newChatBtn: document.getElementById("newChatBtn"),
    sessionSearch: document.getElementById("sessionSearch"),
    sessionList: document.getElementById("sessionList"),
    topicsGrid: document.getElementById("topicsGrid"),
    activeSessionTitle: document.getElementById("activeSessionTitle"),
    messageCountLabel: document.getElementById("messageCountLabel"),
    modelSelect: document.getElementById("modelSelect"),
    exportChatBtn: document.getElementById("exportChatBtn"),
    clearChatBtn: document.getElementById("clearChatBtn"),
    themeToggleBtn: document.getElementById("themeToggleBtn"),
    themeIconImg: document.getElementById("themeIconImg"),
    chatViewport: document.getElementById("chatViewport"),
    composerForm: document.getElementById("composerForm"),
    promptInput: document.getElementById("promptInput"),
    micBtn: document.getElementById("micBtn"),
    sendBtn: document.getElementById("sendBtn"),
    toast: document.getElementById("toast"),
  };

  // Application State
  const state = {
    sessions: [],
    activeSessionId: null,
    selectedMessageId: null,
    isSending: false,
    searchQuery: "",
    activeSpeechBtn: null,
    isRecording: false,
  };

  /* --------------------------------------------------------------------------
     Utilities: Escaping, Markdown & Formatting
     -------------------------------------------------------------------------- */
  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderSafeMarkdown(text) {
    const escaped = escapeHtml(text || "");
    const lines = escaped.split(/\r?\n/);
    const htmlBlocks = [];
    let listType = null;

    const closeList = () => {
      if (listType) {
        htmlBlocks.push(`</${listType}>`);
        listType = null;
      }
    };

    const formatInline = (line) =>
      line
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>");

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        closeList();
        continue;
      }
      const ulMatch = line.match(/^[-*]\s+(.+)$/);
      const olMatch = line.match(/^\d+\.\s+(.+)$/);

      if (ulMatch) {
        if (listType !== "ul") {
          closeList();
          listType = "ul";
          htmlBlocks.push("<ul>");
        }
        htmlBlocks.push(`<li>${formatInline(ulMatch[1])}</li>`);
      } else if (olMatch) {
        if (listType !== "ol") {
          closeList();
          listType = "ol";
          htmlBlocks.push("<ol>");
        }
        htmlBlocks.push(`<li>${formatInline(olMatch[1])}</li>`);
      } else {
        closeList();
        htmlBlocks.push(`<p>${formatInline(line)}</p>`);
      }
    }
    closeList();
    return htmlBlocks.join("") || `<p>${escapeHtml(text)}</p>`;
  }

  function formatTime(isoOrMs) {
    const d = new Date(isoOrMs || Date.now());
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function formatShortDate(ms) {
    const d = new Date(ms);
    return d.toLocaleDateString([], { month: "short", day: "numeric" });
  }

  function showToast(message) {
    el.toast.textContent = message;
    el.toast.classList.add("show");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
      el.toast.classList.remove("show");
    }, 2400);
  }

  function uid() {
    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  }

  /* --------------------------------------------------------------------------
     Session Persistence
     -------------------------------------------------------------------------- */
  function createSession(title = "New Consultation") {
    return {
      id: uid(),
      title,
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: [],
    };
  }

  function loadSessions() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      if (Array.isArray(parsed) && parsed.length > 0) {
        state.sessions = parsed;
        state.activeSessionId = parsed[0].id;
        return;
      }
    } catch (_) {}
    const fresh = createSession();
    state.sessions = [fresh];
    state.activeSessionId = fresh.id;
  }

  function saveSessions() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.sessions));
    } catch (_) {}
  }

  function getActiveSession() {
    return (
      state.sessions.find((s) => s.id === state.activeSessionId) ||
      state.sessions[0]
    );
  }

  /* --------------------------------------------------------------------------
     Theme (Light Default, True Black Dark Mode) & Responsive Drawers
     -------------------------------------------------------------------------- */
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    if (el.themeIconImg) {
      el.themeIconImg.src = theme === "dark" ? ICONS.sun : ICONS.moon;
    }
    if (el.themeToggleBtn) {
      el.themeToggleBtn.title = theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode";
    }
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (_) {}
  }

  function initTheme() {
    let saved = "light";
    try {
      saved = localStorage.getItem(THEME_KEY) || "light";
    } catch (_) {}
    applyTheme(saved);
  }

  function syncBackdrop() {
    const sidebarOpen = !el.sidebar.classList.contains("collapsed") && window.innerWidth <= 900;
    el.mobileBackdrop.classList.toggle("visible", sidebarOpen);
  }

  function initResponsiveLayout() {
    if (window.innerWidth <= 900) {
      el.sidebar.classList.add("collapsed");
    }
  }

  /* --------------------------------------------------------------------------
     Rendering: Sessions, Chat Thread & Medical Sources Inspector
     -------------------------------------------------------------------------- */
  function renderSessions() {
    const query = state.searchQuery.trim().toLowerCase();
    const filtered = state.sessions.filter(
      (s) =>
        !query ||
        s.title.toLowerCase().includes(query) ||
        s.messages.some((m) => m.text.toLowerCase().includes(query))
    );

    el.sessionList.innerHTML = "";

    if (filtered.length === 0) {
      const empty = document.createElement("div");
      empty.className = "evidence-empty";
      empty.textContent = "No matching consultations.";
      el.sessionList.appendChild(empty);
      return;
    }

    for (const session of filtered) {
      const item = document.createElement("div");
      item.className = `session-item${session.id === state.activeSessionId ? " active" : ""}`;
      item.setAttribute("role", "button");
      item.tabIndex = 0;

      const main = document.createElement("div");
      main.className = "session-item-main";

      const title = document.createElement("div");
      title.className = "session-item-title";
      title.textContent = session.title;

      const meta = document.createElement("div");
      meta.className = "session-item-meta";
      meta.textContent = `${session.messages.length} msgs • ${formatShortDate(session.updatedAt)}`;

      main.appendChild(title);
      main.appendChild(meta);

      const delBtn = document.createElement("button");
      delBtn.className = "session-delete-btn";
      delBtn.title = "Delete consultation";
      delBtn.setAttribute("aria-label", "Delete consultation");
      delBtn.innerHTML = `<img src="${ICONS.close}" alt="" class="ui-icon ui-icon-sm" />`;

      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteSession(session.id);
      });

      item.addEventListener("click", () => {
        selectSession(session.id);
        if (window.innerWidth <= 900) {
          el.sidebar.classList.add("collapsed");
          syncBackdrop();
        }
      });

      item.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          item.click();
        }
      });

      item.appendChild(main);
      item.appendChild(delBtn);
      el.sessionList.appendChild(item);
    }
  }

  function renderWelcomeState() {
    const cardsHtml = SUGGESTED_PROMPTS.map(
      (c, idx) => `
        <button type="button" class="prompt-card" data-prompt-idx="${idx}">
          <div class="prompt-card-head">
            <img src="${escapeHtml(c.icon)}" alt="" />
            <span class="prompt-card-tag">${escapeHtml(c.tag)}</span>
          </div>
          <span class="prompt-card-title">${escapeHtml(c.title)}</span>
          <span class="prompt-card-sub">${escapeHtml(c.sub)}</span>
        </button>
      `
    ).join("");

    el.chatViewport.innerHTML = `
      <div class="welcome-state">
        <div class="welcome-emblem">
          <img src="${ICONS.logo}" alt="MedScope AI" />
        </div>
        <h2 class="welcome-title">Evidence-Based <span>Clinical Intelligence</span></h2>
        <p class="welcome-desc">
          Ask clinical, pharmacological, or diagnostic questions. Answers are retrieved from medical reference literature and paired with inspectable source excerpts.
        </p>
        <div class="prompt-cards-grid">${cardsHtml}</div>
      </div>
    `;

    el.chatViewport.querySelectorAll(".prompt-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-prompt-idx"));
        const chosen = SUGGESTED_PROMPTS[idx];
        if (chosen) {
          sendMessage(chosen.prompt);
        }
      });
    });
  }

  function highlightTerms(text, query) {
    const safeText = escapeHtml(text);
    const words = (query || "")
      .toLowerCase()
      .split(/\W+/)
      .filter((w) => w.length >= 4)
      .slice(0, 6);
    if (words.length === 0) return safeText;

    const pattern = new RegExp(`(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "gi");
    return safeText.replace(pattern, "<mark>$1</mark>");
  }

  function renderInspectorForMessage() {
    // Medical Sources side drawer removed from frontend
  }

  function createMessageElement(msg) {
    const row = document.createElement("div");
    row.className = `message-row ${msg.role}`;
    row.dataset.msgId = msg.id;

    const avatar = document.createElement("div");
    avatar.className = `avatar ${msg.role}`;
    avatar.innerHTML =
      msg.role === "assistant"
        ? `<img src="${ICONS.assistant}" alt="MedScope AI" />`
        : `<img src="${ICONS.user}" alt="User" />`;

    const body = document.createElement("div");
    body.className = "message-body";

    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.innerHTML = `<span>${msg.role === "assistant" ? "MedScope AI" : "Clinician"}</span><span>•</span><span>${formatTime(msg.timestamp)}</span>`;

    const bubble = document.createElement("div");
    bubble.className = `message-bubble${msg.isError ? " error-bubble" : ""}`;
    if (msg.role === "assistant" && !msg.isError) {
      bubble.innerHTML = renderSafeMarkdown(msg.text);
    } else {
      bubble.innerHTML = `<p>${escapeHtml(msg.text)}</p>`;
    }

    body.appendChild(meta);
    body.appendChild(bubble);

    if (msg.role === "assistant" && !msg.isError) {
      const actions = document.createElement("div");
      actions.className = "message-actions";

      const sources = Array.isArray(msg.sources) ? msg.sources : [];

      // Sources Toggle Button
      const sourcesBtn = document.createElement("button");
      sourcesBtn.type = "button";
      sourcesBtn.className = `msg-action-btn${state.selectedMessageId === msg.id ? " active" : ""}`;
      sourcesBtn.innerHTML = `
        <img src="${ICONS.document}" alt="" class="ui-icon ui-icon-sm" />
        <span>${sources.length} Sources</span>
      `;

      // Copy Button
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "msg-action-btn";
      copyBtn.innerHTML = `
        <img src="${ICONS.copy}" alt="" class="ui-icon ui-icon-sm" />
        <span>Copy</span>
      `;
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(msg.text);
          copyBtn.querySelector("span").textContent = "Copied";
          showToast("Response copied to clipboard");
          setTimeout(() => {
            copyBtn.querySelector("span").textContent = "Copy";
          }, 1500);
        } catch (_) {
          showToast("Clipboard permission unavailable");
        }
      });

      // Read Aloud TTS Button
      const speakBtn = document.createElement("button");
      speakBtn.type = "button";
      speakBtn.className = "msg-action-btn";
      speakBtn.innerHTML = `
        <img src="${ICONS.speaker}" alt="" class="ui-icon ui-icon-sm" />
        <span>Listen</span>
      `;
      speakBtn.addEventListener("click", () => toggleSpeech(msg.text, speakBtn));

      actions.appendChild(sourcesBtn);
      actions.appendChild(copyBtn);
      actions.appendChild(speakBtn);

      if (msg.model || msg.latency_ms) {
        const telemetry = document.createElement("span");
        telemetry.className = "telemetry-pill";
        telemetry.textContent = [msg.model, msg.latency_ms ? `${msg.latency_ms} ms` : null]
          .filter(Boolean)
          .join(" • ");
        actions.appendChild(telemetry);
      }

      // Inline Citations Drawer
      const inlineCitations = document.createElement("div");
      inlineCitations.className = "inline-citations";
      if (sources.length > 0) {
        inlineCitations.innerHTML = sources
          .map(
            (s) => `
              <div class="citation-mini">
                <div class="citation-mini-head">
                  <span>${escapeHtml(s.source)}</span>
                  <span>#${s.rank}</span>
                </div>
                <div class="citation-mini-body">${highlightTerms(s.excerpt, msg.query || "")}</div>
              </div>
            `
          )
          .join("");
      }

      sourcesBtn.addEventListener("click", () => {
        const isOpen = inlineCitations.classList.toggle("open");
        sourcesBtn.classList.toggle("active", isOpen);
      });

      body.appendChild(actions);
      if (sources.length > 0) {
        body.appendChild(inlineCitations);
      }
    }

    row.appendChild(avatar);
    row.appendChild(body);
    return row;
  }

  function renderActiveSession() {
    const session = getActiveSession();
    el.activeSessionTitle.textContent = session.title;
    el.messageCountLabel.textContent = `${session.messages.length} message${session.messages.length === 1 ? "" : "s"}`;

    if (session.messages.length === 0) {
      renderWelcomeState();
      renderInspectorForMessage(null);
      return;
    }

    el.chatViewport.innerHTML = "";
    for (const msg of session.messages) {
      el.chatViewport.appendChild(createMessageElement(msg));
    }

    const latestAssistant = [...session.messages]
      .reverse()
      .find((m) => m.role === "assistant" && !m.isError);
    state.selectedMessageId = latestAssistant ? latestAssistant.id : null;
    renderInspectorForMessage(latestAssistant || null);
    scrollToBottom();
  }

  function scrollToBottom() {
    el.chatViewport.scrollTop = el.chatViewport.scrollHeight;
  }

  /* --------------------------------------------------------------------------
     Session Actions
     -------------------------------------------------------------------------- */
  function startNewSession() {
    const fresh = createSession();
    state.sessions.unshift(fresh);
    state.activeSessionId = fresh.id;
    state.selectedMessageId = null;
    saveSessions();
    renderSessions();
    renderActiveSession();
    el.promptInput.focus();
  }

  function selectSession(sessionId) {
    state.activeSessionId = sessionId;
    renderSessions();
    renderActiveSession();
  }

  function deleteSession(sessionId) {
    state.sessions = state.sessions.filter((s) => s.id !== sessionId);
    if (state.sessions.length === 0) {
      const fresh = createSession();
      state.sessions = [fresh];
    }
    if (!state.sessions.some((s) => s.id === state.activeSessionId)) {
      state.activeSessionId = state.sessions[0].id;
    }
    saveSessions();
    renderSessions();
    renderActiveSession();
  }

  function clearCurrentSession() {
    const session = getActiveSession();
    session.messages = [];
    session.title = "New Consultation";
    session.updatedAt = Date.now();
    saveSessions();
    renderSessions();
    renderActiveSession();
    showToast("Consultation cleared");
  }

  function exportCurrentSession() {
    const session = getActiveSession();
    if (session.messages.length === 0) {
      showToast("Nothing to export yet");
      return;
    }
    const lines = [
      `# ${session.title}`,
      `Exported from MedScope AI • ${new Date().toLocaleString()}`,
      "",
    ];
    for (const m of session.messages) {
      const who = m.role === "user" ? "Clinician" : "MedScope AI";
      lines.push(`### ${who} (${formatTime(m.timestamp)})`);
      lines.push(m.text);
      if (m.sources && m.sources.length) {
        lines.push("");
        lines.push("**Referenced Sources:**");
        for (const s of m.sources) {
          lines.push(`- [${s.source} #${s.rank}] ${s.excerpt.replace(/\s+/g, " ")}`);
        }
      }
      lines.push("");
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${session.title.toLowerCase().replace(/[^a-z0-9]+/g, "-") || "consultation"}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Consultation exported as Markdown");
  }

  /* --------------------------------------------------------------------------
     Speech Synthesis (TTS) & Voice Input (STT)
     -------------------------------------------------------------------------- */
  function toggleSpeech(text, btn) {
    if (!("speechSynthesis" in window)) {
      showToast("Speech synthesis not supported in this browser");
      return;
    }
    const wasActive = state.activeSpeechBtn === btn;
    window.speechSynthesis.cancel();
    if (state.activeSpeechBtn) {
      state.activeSpeechBtn.classList.remove("active");
      state.activeSpeechBtn.querySelector("span").textContent = "Listen";
      state.activeSpeechBtn = null;
    }
    if (wasActive) return;

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.0;
    utterance.onend = () => {
      btn.classList.remove("active");
      btn.querySelector("span").textContent = "Listen";
      state.activeSpeechBtn = null;
    };
    btn.classList.add("active");
    btn.querySelector("span").textContent = "Stop";
    state.activeSpeechBtn = btn;
    window.speechSynthesis.speak(utterance);
  }

  function initVoiceInput() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      el.micBtn.title = "Voice dictation not supported in this browser";
      el.micBtn.style.opacity = "0.45";
      el.micBtn.addEventListener("click", () => {
        showToast("Voice dictation requires Chrome or Edge");
      });
      return;
    }

    const recognition = new SpeechRecognition();
    recognition.lang = "en-US";
    recognition.interimResults = true;
    recognition.continuous = false;

    recognition.onstart = () => {
      state.isRecording = true;
      el.micBtn.classList.add("recording");
      showToast("Listening... speak your question");
    };

    recognition.onresult = (event) => {
      const transcript = Array.from(event.results)
        .map((r) => r[0].transcript)
        .join("");
      el.promptInput.value = transcript;
      autoResizeInput();
    };

    recognition.onerror = () => {
      state.isRecording = false;
      el.micBtn.classList.remove("recording");
    };

    recognition.onend = () => {
      state.isRecording = false;
      el.micBtn.classList.remove("recording");
    };

    el.micBtn.addEventListener("click", () => {
      if (state.isRecording) {
        recognition.stop();
      } else {
        recognition.start();
      }
    });
  }

  /* --------------------------------------------------------------------------
     Backend Communication (/api/status and /api/chat)
     -------------------------------------------------------------------------- */
  async function fetchSystemStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data.available_models) && data.available_models.length > 0) {
        el.modelSelect.innerHTML = data.available_models
          .map(
            (m) =>
              `<option value="${escapeHtml(m.id)}" ${m.id === data.default_model ? "selected" : ""}>${escapeHtml(m.label)} (${escapeHtml(m.tier)})</option>`
          )
          .join("");
      }
    } catch (_) {}
  }

  function showThinkingIndicator() {
    const row = document.createElement("div");
    row.className = "message-row assistant";
    row.id = "thinkingRow";
    row.innerHTML = `
      <div class="avatar assistant"><img src="${ICONS.assistant}" alt="MedScope AI" /></div>
      <div class="message-body">
        <div class="thinking-card">
          <div class="typing-dots"><span></span><span></span><span></span></div>
          <span class="thinking-stage" id="thinkingStage">Reviewing medical reference literature...</span>
        </div>
      </div>
    `;
    el.chatViewport.appendChild(row);
    scrollToBottom();

    const startedAt = Date.now();
    const intervalId = setInterval(() => {
      const stageEl = document.getElementById("thinkingStage");
      if (!stageEl) return;
      const secs = Math.floor((Date.now() - startedAt) / 1000);
      if (secs >= 12) {
        stageEl.textContent = `Waking up server & retrieving clinical context... (${secs}s)`;
      } else if (secs >= 2) {
        stageEl.textContent = `Synthesizing clinical answer... (${secs}s)`;
      }
    }, 1000);

    return () => {
      clearInterval(intervalId);
      const existing = document.getElementById("thinkingRow");
      if (existing) existing.remove();
    };
  }

  async function sendMessage(overrideText = null) {
    if (state.isSending) return;
    const rawText = (overrideText !== null ? overrideText : el.promptInput.value).trim();
    if (!rawText) return;

    const session = getActiveSession();
    if (session.messages.length === 0) {
      session.title = rawText.length > 42 ? `${rawText.slice(0, 42)}…` : rawText;
    }

    const userMsg = {
      id: uid(),
      role: "user",
      text: rawText,
      timestamp: Date.now(),
    };

    session.messages.push(userMsg);
    session.updatedAt = Date.now();

    if (overrideText === null) {
      el.promptInput.value = "";
      autoResizeInput();
    }

    saveSessions();
    renderSessions();
    renderActiveSession();

    state.isSending = true;
    el.sendBtn.disabled = true;
    const removeThinking = showThinkingIndicator();

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 75000);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          msg: rawText,
          model: el.modelSelect.value,
          top_k: DEFAULT_TOP_K,
        }),
      });

      const contentType = res.headers.get("content-type") || "";
      const data = contentType.includes("application/json")
        ? await res.json()
        : { error: `Unexpected server response (${res.status}). If Render just woke up, please retry.` };
      removeThinking();

      if (!res.ok) {
        throw new Error(data.error || `Server error (${res.status})`);
      }

      const botMsg = {
        id: uid(),
        role: "assistant",
        text: data.answer || "No answer returned.",
        sources: data.sources || [],
        model: data.model || el.modelSelect.value,
        latency_ms: data.latency_ms,
        query: rawText,
        timestamp: Date.now(),
      };

      session.messages.push(botMsg);
      session.updatedAt = Date.now();
      state.selectedMessageId = botMsg.id;
    } catch (err) {
      removeThinking();
      const friendly =
        err.name === "AbortError"
          ? "Request timed out after 75s (the server may be waking up from sleep). Please try sending your question again."
          : err.message;
      session.messages.push({
        id: uid(),
        role: "assistant",
        text: `Unable to complete request: ${friendly}`,
        isError: true,
        timestamp: Date.now(),
      });
    } finally {
      clearTimeout(timeoutId);
      state.isSending = false;
      el.sendBtn.disabled = false;
      saveSessions();
      renderSessions();
      renderActiveSession();
      el.promptInput.focus();
    }
  }

  /* --------------------------------------------------------------------------
     Input Auto-Resize & Event Listeners
     -------------------------------------------------------------------------- */
  function autoResizeInput() {
    el.promptInput.style.height = "auto";
    el.promptInput.style.height = `${Math.min(el.promptInput.scrollHeight, 160)}px`;
  }

  function bindEvents() {
    el.composerForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage();
    });

    el.promptInput.addEventListener("input", autoResizeInput);
    el.promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    el.newChatBtn.addEventListener("click", startNewSession);
    el.clearChatBtn.addEventListener("click", clearCurrentSession);
    el.exportChatBtn.addEventListener("click", exportCurrentSession);

    el.sessionSearch.addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      renderSessions();
    });

    el.topicsGrid.querySelectorAll(".topic-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const promptText = chip.getAttribute("data-prompt");
        if (promptText) sendMessage(promptText);
      });
    });

    el.modelSelect.addEventListener("change", () => {
      showToast(`Switched model to ${el.modelSelect.options[el.modelSelect.selectedIndex].text}`);
    });

    el.themeToggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      const next = current === "dark" ? "light" : "dark";
      applyTheme(next);
      showToast(next === "dark" ? "Obsidian Black Glass" : "Clinical Light Glass");
    });

    el.toggleSidebarBtn.addEventListener("click", () => {
      el.sidebar.classList.toggle("collapsed");
      syncBackdrop();
    });

    el.closeSidebarBtn.addEventListener("click", () => {
      el.sidebar.classList.add("collapsed");
      syncBackdrop();
    });

    el.mobileBackdrop.addEventListener("click", () => {
      el.sidebar.classList.add("collapsed");
      syncBackdrop();
    });

    window.addEventListener("resize", syncBackdrop);
  }

  /* --------------------------------------------------------------------------
     Bootstrap
     -------------------------------------------------------------------------- */
  function init() {
    initTheme();
    initResponsiveLayout();
    loadSessions();
    bindEvents();
    initVoiceInput();
    renderSessions();
    renderActiveSession();
    fetchSystemStatus();
  }

  init();
})();
