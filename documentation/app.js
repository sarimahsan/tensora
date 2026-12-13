(function () {
  const docs = window.TENSORA_DOCS || [];
  const flatPages = [];
  docs.forEach((group) => {
    group.pages.forEach((page) => flatPages.push({ ...page, group: group.group }));
  });

  const sidebarEl = document.getElementById("sidebar");
  const contentEl = document.getElementById("docContent");
  const tocLinksEl = document.getElementById("tocLinks");
  const searchTrigger = document.getElementById("searchTrigger");
  const searchModal = document.getElementById("searchModal");
  const searchInput = document.getElementById("searchInput");
  const searchResults = document.getElementById("searchResults");
  const themeToggle = document.getElementById("themeToggle");
  const menuBtn = document.getElementById("menuBtn");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");

  function setSidebarOpen(open) {
    sidebarEl.classList.toggle("open", open);
    if (sidebarBackdrop) sidebarBackdrop.classList.toggle("open", open);
    document.body.style.overflow = open ? "hidden" : "";
  }

  const ICON_SUN = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>`;
  const ICON_MOON = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>`;
  const ICON_COPY = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`;
  const ICON_CHECK = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`;

  // 1. Lightweight syntax highlighter (bash & python)
  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function highlightCode(raw, lang) {
    const escaped = escapeHtml(raw);
    if (lang === "python") {
      return escaped.replace(
        /(#[^\n]*)|("[^"\n]*"|'[^'\n]*')|\b(import|from|as|def|return|if|else|for|in|with|True|False|None)\b|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b/g,
        (m, comment, str, kw, num) => {
          if (comment) return `<span class="tok-comment">${comment}</span>`;
          if (str) return `<span class="tok-string">${str}</span>`;
          if (kw) return `<span class="tok-keyword">${kw}</span>`;
          if (num) return `<span class="tok-number">${num}</span>`;
          return m;
        }
      );
    }
    if (lang === "bash") {
      return escaped.replace(
        /(#[^\n]*)|("[^"\n]*"|'[^'\n]*')|(\s--?[a-zA-Z0-9_-]+)|(^|\s)(git|cd|pip|python3|pytest)\b/gm,
        (m, comment, str, flag, ws, cmd) => {
          if (comment) return `<span class="tok-comment">${comment}</span>`;
          if (str) return `<span class="tok-string">${str}</span>`;
          if (flag) return `<span class="tok-flag">${flag}</span>`;
          if (cmd) return `${ws}<span class="tok-keyword">${cmd}</span>`;
          return m;
        }
      );
    }
    return escaped;
  }

  // 2. Render Left Sidebar
  function renderSidebar(activeId) {
    sidebarEl.innerHTML = docs
      .map(
        (g) => `
      <div class="nav-group">
        <div class="nav-group-title">${g.group}</div>
        ${g.pages
          .map(
            (p) =>
              `<a class="nav-link ${p.id === activeId ? "active" : ""}" href="#/${p.id}">${p.title}</a>`
          )
          .join("")}
      </div>`
      )
      .join("");
  }

  // 3. Render Active Page
  function renderPage(pageId) {
    let idx = flatPages.findIndex((p) => p.id === pageId);
    if (idx === -1) idx = 0;
    const page = flatPages[idx];
    const prev = idx > 0 ? flatPages[idx - 1] : null;
    const next = idx < flatPages.length - 1 ? flatPages[idx + 1] : null;

    document.title = `${page.title} — Tensora`;
    renderSidebar(page.id);

    const pagerHtml = `
      <div class="pager">
        ${
          prev
            ? `<a class="pager-btn prev" href="#/${prev.id}">
                 <span class="pager-label">&larr; Previous</span>
                 <span class="pager-title">${prev.title}</span>
               </a>`
            : `<div></div>`
        }
        ${
          next
            ? `<a class="pager-btn next" href="#/${next.id}">
                 <span class="pager-label">Next &rarr;</span>
                 <span class="pager-title">${next.title}</span>
               </a>`
            : `<div></div>`
        }
      </div>
      <footer class="doc-footer">
        <span>Built by <a href="https://github.com/sarimahsan" target="_blank" rel="noopener"><strong>Sarim Ahsan</strong></a> &middot; Tensora v1.0.0 &middot; Apache-2.0</span>
        <a href="https://github.com/sarimahsan/TPUTune" target="_blank" rel="noopener">View source on GitHub &rarr;</a>
      </footer>`;

    contentEl.innerHTML = `
      <div class="breadcrumb">${page.group} &nbsp;/&nbsp; <span>${page.title}</span></div>
      <h1>${page.title}</h1>
      <p class="lead">${page.lead}</p>
      ${page.html}
      ${pagerHtml}
    `;

    // Syntax highlight + wire Copy buttons
    contentEl.querySelectorAll(".code-wrap").forEach((wrap) => {
      const lang = (wrap.querySelector(".code-header span")?.textContent || "").trim().toLowerCase();
      const codeEl = wrap.querySelector("pre code");
      const rawText = codeEl.textContent;
      codeEl.innerHTML = highlightCode(rawText, lang);

      const btn = wrap.querySelector(".copy-btn");
      if (btn) {
        btn.innerHTML = `${ICON_COPY} <span>Copy</span>`;
        btn.addEventListener("click", () => {
          navigator.clipboard.writeText(rawText).then(() => {
            btn.innerHTML = `${ICON_CHECK} <span>Copied</span>`;
            setTimeout(() => (btn.innerHTML = `${ICON_COPY} <span>Copy</span>`), 1500);
          });
        });
      }
    });

    // Build Right TOC
    const headings = Array.from(contentEl.querySelectorAll("h2, h3"));
    tocLinksEl.innerHTML = headings
      .map((h) => {
        if (!h.id) {
          h.id = h.textContent
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, "-")
            .replace(/(^-|-$)/g, "");
        }
        const cls = h.tagName === "H3" ? "toc-link sub" : "toc-link";
        return `<a class="${cls}" href="#/${page.id}" data-target="${h.id}">${h.textContent}</a>`;
      })
      .join("");

    tocLinksEl.querySelectorAll(".toc-link").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        const target = document.getElementById(link.dataset.target);
        if (target) target.scrollIntoView({ behavior: "smooth" });
      });
    });

    setSidebarOpen(false);
    window.scrollTo({ top: 0, behavior: "instant" });
    updateScrollSpy();
  }

  // 4. Scroll Spy
  function updateScrollSpy() {
    const headings = Array.from(contentEl.querySelectorAll("h2, h3"));
    if (!headings.length) return;
    let currentId = headings[0].id;
    for (const h of headings) {
      if (h.getBoundingClientRect().top <= 104) currentId = h.id;
    }
    tocLinksEl.querySelectorAll(".toc-link").forEach((a) => {
      a.classList.toggle("active", a.dataset.target === currentId);
    });
  }
  window.addEventListener("scroll", updateScrollSpy, { passive: true });

  // 5. Command Palette Search Modal (Ctrl+K + Arrow Keys)
  function stripHtml(html) {
    const div = document.createElement("div");
    div.innerHTML = html;
    return (div.textContent || div.innerText || "").replace(/\s+/g, " ").trim();
  }

  const searchIndex = flatPages.map((p) => ({
    id: p.id,
    title: p.title,
    group: p.group,
    text: `${p.title} ${p.lead} ${stripHtml(p.html)}`.toLowerCase(),
    rawText: stripHtml(p.html),
  }));

  let selectedHitIdx = 0;

  function openSearch() {
    searchModal.classList.add("open");
    searchInput.value = "";
    renderHits("");
    setTimeout(() => searchInput.focus(), 10);
  }

  function closeSearch() {
    searchModal.classList.remove("open");
  }

  function renderHits(query) {
    const q = query.trim().toLowerCase();
    const hits = q
      ? searchIndex.filter((item) => item.text.includes(q)).slice(0, 8)
      : searchIndex.slice(0, 6);
    selectedHitIdx = 0;

    if (!hits.length) {
      searchResults.innerHTML = `<div style="padding:20px;text-align:center;color:var(--text-muted);font-size:13.5px;">No matching documentation pages for "${escapeHtml(query)}"</div>`;
      return;
    }

    searchResults.innerHTML = hits
      .map((h, i) => {
        const pos = q ? h.rawText.toLowerCase().indexOf(q) : 0;
        const start = Math.max(0, pos - 30);
        const snippet =
          (start > 0 ? "..." : "") + h.rawText.slice(start, start + 110) + "...";
        return `
          <a class="search-hit ${i === 0 ? "selected" : ""}" href="#/${h.id}" data-idx="${i}">
            <div class="search-hit-top">
              <span class="search-hit-title">${h.title}</span>
              <span class="search-hit-group">${h.group}</span>
            </div>
            <div class="search-hit-snippet">${escapeHtml(snippet)}</div>
          </a>`;
      })
      .join("");
  }

  function moveSelection(delta) {
    const items = Array.from(searchResults.querySelectorAll(".search-hit"));
    if (!items.length) return;
    selectedHitIdx = (selectedHitIdx + delta + items.length) % items.length;
    items.forEach((el, i) => el.classList.toggle("selected", i === selectedHitIdx));
    items[selectedHitIdx].scrollIntoView({ block: "nearest" });
  }

  searchTrigger.addEventListener("click", openSearch);
  searchModal.addEventListener("click", (e) => {
    if (e.target === searchModal) closeSearch();
  });
  searchInput.addEventListener("input", (e) => renderHits(e.target.value));
  searchResults.addEventListener("click", closeSearch);

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      searchModal.classList.contains("open") ? closeSearch() : openSearch();
    } else if (searchModal.classList.contains("open")) {
      if (e.key === "Escape") closeSearch();
      else if (e.key === "ArrowDown") { e.preventDefault(); moveSelection(1); }
      else if (e.key === "ArrowUp") { e.preventDefault(); moveSelection(-1); }
      else if (e.key === "Enter") {
        const active = searchResults.querySelector(".search-hit.selected");
        if (active) {
          e.preventDefault();
          window.location.hash = active.getAttribute("href");
          closeSearch();
        }
      }
    }
  });

  // 6. Theme Toggle (crisp SVG Sun/Moon)
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    themeToggle.innerHTML = theme === "dark" ? ICON_SUN : ICON_MOON;
    localStorage.setItem("tensora-docs-theme", theme);
  }
  applyTheme(localStorage.getItem("tensora-docs-theme") || "dark");
  themeToggle.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  // 7. Mobile Drawer + Hash Router
  menuBtn.addEventListener("click", () => setSidebarOpen(!sidebarEl.classList.contains("open")));
  if (sidebarBackdrop) {
    sidebarBackdrop.addEventListener("click", () => setSidebarOpen(false));
  }
  window.addEventListener("resize", () => {
    if (window.innerWidth > 820) setSidebarOpen(false);
  });
  function handleRoute() {
    const hash = window.location.hash.replace(/^#\/?/, "");
    renderPage(hash || "overview");
  }
  window.addEventListener("hashchange", handleRoute);
  handleRoute();
})();
