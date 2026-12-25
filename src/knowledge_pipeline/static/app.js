/* DocSearch — Simple Minimal Controller */

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  let selectedFile = null;
  let toastTimer = null;

  function esc(val) {
    return String(val ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatRedacted(text) {
    return esc(text).replace(
      /\[REDACTED_(EMAIL|PHONE|SSN)\]/g,
      '<span class="redacted">[hidden $1]</span>'
    );
  }

  function formatDate(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    return Number.isNaN(d.getTime())
      ? ""
      : d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
  }

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 3000);
  }

  async function api(url, options = {}) {
    const res = await fetch(url, options);
    if (res.status === 204) return null;
    let body = null;
    try {
      body = await res.json();
    } catch {
      body = null;
    }
    if (!res.ok) throw new Error(body?.detail || `Request failed (${res.status})`);
    return body;
  }

  /* Theme */
  function initTheme() {
    const saved = localStorage.getItem("kh-theme") || "light";
    document.documentElement.setAttribute("data-theme", saved);
    $("themeToggle").textContent = saved === "dark" ? "☀️" : "🌙";
    $("themeToggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("kh-theme", next);
      $("themeToggle").textContent = next === "dark" ? "☀️" : "🌙";
    });
  }

  /* Tabs */
  function switchTab(name) {
    document.querySelectorAll(".tab").forEach((btn) => {
      const active = btn.dataset.tab === name;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".panel").forEach((p) => {
      p.classList.toggle("active", p.id === `panel-${name}`);
    });
    if (name === "files") loadFiles();
  }

  /* Status */
  async function loadStatus() {
    try {
      const h = await api("/health");
      $("statusDot").className = "dot online";
      $("statusText").textContent = `${h.total_documents} file${h.total_documents === 1 ? "" : "s"}`;
    } catch {
      $("statusDot").className = "dot offline";
      $("statusText").textContent = "Offline";
    }
  }

  /* Search */
  async function runSearch(overrideQuery) {
    const q = (overrideQuery ?? $("queryInput").value).trim();
    if (q.length < 2) return;
    $("queryInput").value = q;

    const btn = $("queryBtn");
    btn.disabled = true;
    btn.textContent = "Searching...";

    try {
      const data = await api("/api/v1/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          mode: $("modeSelect").value,
          top_k: Number($("topKSelect").value),
          filters: {
            file_extension: $("extFilter").value || null,
          },
        }),
      });

      $("resultsSection").classList.remove("hidden");
      $("latencyLabel").textContent = `${Math.round(data.latency_ms)} ms`;

      const renderedAnswer = formatRedacted(data.answer).replace(
        /\[(\d+)\]/g,
        '<button type="button" class="cite-btn" data-cite="$1">[$1]</button>'
      );
      $("answerText").innerHTML = renderedAnswer;

      const list = $("sourcesList");
      if (!data.citations.length) {
        list.innerHTML = '<p class="subtle">No matching documents found. Try different words.</p>';
      } else {
        list.innerHTML = data.citations
          .map(
            (c) => `
            <article class="source-card" id="src-${c.citation_id}" data-doc-id="${esc(c.document_id)}">
              <div class="source-top">
                <div class="source-title">
                  <span class="source-num">${c.citation_id}</span>
                  <span>${esc(c.document_title)}</span>
                </div>
                <span class="file-tag" title="${esc(c.file_name)}">${esc(c.file_name)}</span>
              </div>
              <p class="source-excerpt">${formatRedacted(c.excerpt)}</p>
            </article>`
          )
          .join("");
      }

      $("answerText").querySelectorAll(".cite-btn").forEach((b) => {
        b.addEventListener("click", () => {
          const card = $(`src-${b.dataset.cite}`);
          if (!card) return;
          document.querySelectorAll(".source-card.highlight").forEach((el) => el.classList.remove("highlight"));
          card.classList.add("highlight");
          card.scrollIntoView({ behavior: "smooth", block: "center" });
        });
      });

      list.querySelectorAll(".source-card").forEach((card) => {
        card.addEventListener("click", () => openReader(card.dataset.docId));
      });
    } catch (err) {
      showToast(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Search";
    }
  }

  /* Files */
  async function loadFiles() {
    try {
      const data = await api("/api/v1/documents?limit=100");
      const totalChunks = data.items.reduce((sum, d) => sum + (d.chunk_count || 0), 0);
      $("filesSummary").textContent = `${data.total} file${data.total === 1 ? "" : "s"} · ${totalChunks} searchable sections`;

      const list = $("filesList");
      if (!data.items.length) {
        list.innerHTML = '<p class="subtle" style="padding:16px 0;text-align:center;">No files yet. Go to Upload to add your first document.</p>';
        return;
      }

      list.innerHTML = data.items
        .map(
          (d) => `
          <div class="file-row">
            <div class="file-main">
              <button type="button" class="file-title-btn" data-open="${esc(d.id)}">${esc(d.title)}</button>
              <div class="file-meta">${esc(d.file_name)} · ${d.chunk_count} sections · ${formatDate(d.ingested_at)}</div>
            </div>
            <button type="button" class="btn-delete" data-del="${esc(d.id)}" data-name="${esc(d.title)}">Delete</button>
          </div>`
        )
        .join("");

      list.querySelectorAll("[data-open]").forEach((btn) => {
        btn.addEventListener("click", () => openReader(btn.dataset.open));
      });
      list.querySelectorAll("[data-del]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          if (!confirm(`Delete "${btn.dataset.name}"?`)) return;
          try {
            await api(`/api/v1/documents/${encodeURIComponent(btn.dataset.del)}`, { method: "DELETE" });
            showToast("File deleted");
            await Promise.all([loadFiles(), loadStatus()]);
          } catch (err) {
            showToast(err.message);
          }
        });
      });
    } catch (err) {
      showToast(err.message);
    }
  }

  /* Reader Modal */
  async function openReader(docId) {
    $("modalBackdrop").classList.remove("hidden");
    $("docModal").classList.remove("hidden");
    $("modalTitle").textContent = "Loading...";
    $("modalSub").textContent = "";
    $("modalBody").innerHTML = "";

    try {
      const doc = await api(`/api/v1/documents/${encodeURIComponent(docId)}?include_chunks=true`);
      $("modalTitle").textContent = doc.title;
      $("modalSub").textContent = `${doc.file_name} · ${doc.chunk_count} sections`;
      $("modalBody").innerHTML = doc.chunks
        .map(
          (c) => `
          <div class="chunk-item">
            <div class="chunk-heading">${esc(c.section_heading || `Section ${c.chunk_index + 1}`)}</div>
            <div class="chunk-text">${formatRedacted(c.content)}</div>
          </div>`
        )
        .join("");
    } catch (err) {
      $("modalBody").innerHTML = `<p class="subtle">${esc(err.message)}</p>`;
    }
  }

  function closeReader() {
    $("modalBackdrop").classList.add("hidden");
    $("docModal").classList.add("hidden");
  }

  /* Init Events */
  function initEvents() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("queryForm").addEventListener("submit", (e) => {
      e.preventDefault();
      runSearch();
    });

    document.querySelectorAll(".example-chip").forEach((chip) => {
      chip.addEventListener("click", () => runSearch(chip.dataset.q));
    });

    $("toggleOptionsBtn").addEventListener("click", () => {
      const bar = $("optionsBar");
      const hidden = bar.classList.toggle("hidden");
      $("toggleOptionsBtn").textContent = hidden ? "Options ▾" : "Options ▴";
    });

    // Upload
    const dz = $("dropzone");
    const fi = $("fileInput");
    const setFile = (f) => {
      selectedFile = f;
      $("dropTitle").textContent = f.name;
      $("uploadBtn").disabled = false;
      $("uploadMessage").classList.add("hidden");
    };
    dz.addEventListener("click", () => fi.click());
    fi.addEventListener("change", () => fi.files.length && setFile(fi.files[0]));
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
    });

    $("uploadForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!selectedFile) return;
      const btn = $("uploadBtn");
      btn.disabled = true;
      btn.textContent = "Uploading...";
      const msg = $("uploadMessage");

      try {
        const fd = new FormData();
        fd.append("file", selectedFile);
        fd.append("source_name", "enterprise-docs");
        fd.append("redact_pii", String($("redactToggle").checked));
        const run = await api("/api/v1/ingest/upload", { method: "POST", body: fd });
        msg.classList.remove("hidden", "err");
        msg.classList.add(run.status === "failed" ? "err" : "ok");
        if (run.status === "failed") {
          msg.textContent = run.error_summary || "Upload failed.";
        } else if (run.docs_skipped > 0) {
          msg.textContent = "This file is already uploaded — skipped duplicate.";
        } else {
          msg.textContent = `Done! Added "${selectedFile.name}" (${run.chunks_created} sections).`;
          selectedFile = null;
          fi.value = "";
          $("dropTitle").textContent = "Click to choose a file or drag it here";
        }
        await loadStatus();
      } catch (err) {
        msg.className = "message err";
        msg.textContent = err.message;
      } finally {
        btn.disabled = !selectedFile;
        btn.textContent = "Upload & Index";
      }
    });

    // Batch folder import
    $("folderForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const msg = $("folderMessage");
      const btn = $("folderBtn");
      btn.disabled = true;
      btn.textContent = "Importing...";
      try {
        const run = await api("/api/v1/ingest/directory", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ directory_path: $("folderPath").value.trim(), source_name: "enterprise-docs" }),
        });
        msg.className = "message ok";
        msg.textContent = `Imported ${run.docs_processed} new file(s), skipped ${run.docs_skipped} already uploaded.`;
        await loadStatus();
      } catch (err) {
        msg.className = "message err";
        msg.textContent = err.message;
      } finally {
        btn.disabled = false;
        btn.textContent = "Import Folder";
      }
    });

    $("refreshFilesBtn").addEventListener("click", () => {
      loadFiles();
      loadStatus();
    });

    $("closeModalBtn").addEventListener("click", closeReader);
    $("modalBackdrop").addEventListener("click", closeReader);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeReader();
    });
  }

  initTheme();
  initEvents();
  loadStatus();
})();
