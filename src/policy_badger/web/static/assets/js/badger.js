/* ============================================================================
   Policy Badger - Raymond — shared shell script
   Icons, rail rendering, toasts, modals, small helpers.
   Loaded by every page. No dependencies.
   ========================================================================== */
(function (global) {
  "use strict";

  /* ── Icons ──────────────────────────────────────────────────────────────
     Every icon is a 24x24 stroke path rendered at the size the caller asks
     for, so weights stay consistent across the whole app.                   */
  function svg(paths, size, extra) {
    return (
      '<svg width="' + (size || 16) + '" height="' + (size || 16) + '" ' +
      'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" ' +
      'stroke-linecap="round" stroke-linejoin="round" ' + (extra || "") + ">" +
      paths + "</svg>"
    );
  }

  var Icons = {
    plus: function (s) { return svg('<line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>', s); },
    search: function (s) { return svg('<circle cx="11" cy="11" r="7"/><line x1="20" y1="20" x2="16.7" y2="16.7"/>', s); },
    home: function (s) { return svg('<path d="M3 10.2 12 3l9 7.2V20a1.6 1.6 0 0 1-1.6 1.6H4.6A1.6 1.6 0 0 1 3 20z"/>', s); },
    chat: function (s) { return svg('<path d="M21 11.6a8 8 0 0 1-11.6 7.1L3 21l2.3-6.3A8 8 0 1 1 21 11.6z"/>', s); },
    folder: function (s) { return svg('<path d="M3 7.4a1.6 1.6 0 0 1 1.6-1.6h4l2 2.4h7.8A1.6 1.6 0 0 1 20 9.8v8.6a1.6 1.6 0 0 1-1.6 1.6H4.6A1.6 1.6 0 0 1 3 18.4z"/>', s); },
    settings: function (s) { return svg('<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.6 1.6 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.6 1.6 0 0 0-1.8-.3 1.6 1.6 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.6 1.6 0 0 0-1-1.5 1.6 1.6 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.6 1.6 0 0 0 .3-1.8 1.6 1.6 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.6 1.6 0 0 0 1.5-1 1.6 1.6 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.6 1.6 0 0 0 1.8.3H9a1.6 1.6 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.6 1.6 0 0 0 1 1.5 1.6 1.6 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.6 1.6 0 0 0-.3 1.8V9a1.6 1.6 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.6 1.6 0 0 0-1.5 1z"/>', s); },
    sparkle: function (s) { return svg('<path d="M12 3.2 13.7 8l4.8 1.7-4.8 1.7L12 16.2 10.3 11.4 5.5 9.7l4.8-1.7z"/><path d="M18.6 16.2l.7 1.9 1.9.7-1.9.7-.7 1.9-.7-1.9-1.9-.7 1.9-.7z"/>', s); },
    dots: function (s) { return svg('<circle cx="12" cy="5" r="1.4" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none"/><circle cx="12" cy="19" r="1.4" fill="currentColor" stroke="none"/>', s); },
    dotsH: function (s) { return svg('<circle cx="5" cy="12" r="1.5" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.5" fill="currentColor" stroke="none"/><circle cx="19" cy="12" r="1.5" fill="currentColor" stroke="none"/>', s); },
    caret: function (s) { return svg('<polyline points="6 9 12 15 18 9"/>', s); },
    chevRight: function (s) { return svg('<polyline points="9 6 15 12 9 18"/>', s); },
    arrowRight: function (s) { return svg('<line x1="4" y1="12" x2="19" y2="12"/><polyline points="13 6 19 12 13 18"/>', s); },
    arrowUpRight: function (s) { return svg('<line x1="7" y1="17" x2="17" y2="7"/><polyline points="8 7 17 7 17 16"/>', s); },
    mic: function (s) { return svg('<rect x="9" y="2.6" width="6" height="11" rx="3"/><path d="M5.5 11.4a6.5 6.5 0 0 0 13 0"/><line x1="12" y1="18" x2="12" y2="21.4"/>', s); },
    paperclip: function (s) { return svg('<path d="M20.4 11.2 12.5 19a5 5 0 0 1-7.1-7.1l8-8a3.3 3.3 0 1 1 4.7 4.7l-8 8a1.7 1.7 0 0 1-2.4-2.4l7.4-7.3"/>', s); },
    copy: function (s) { return svg('<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a1.6 1.6 0 0 1-1.6-1.6V4.6A1.6 1.6 0 0 1 4 3h8.8A1.6 1.6 0 0 1 14.4 4.6V5"/>', s); },
    refresh: function (s) { return svg('<path d="M20.5 12a8.5 8.5 0 1 1-2.5-6"/><polyline points="20.5 3.4 20.5 8.4 15.5 8.4"/>', s); },
    speaker: function (s) { return svg('<path d="M11 5 6.5 8.8H3.4v6.4h3.1L11 19z"/><path d="M15.6 9a4 4 0 0 1 0 6"/><path d="M18.2 6.4a7.6 7.6 0 0 1 0 11.2"/>', s); },
    thumbDown: function (s) { return svg('<path d="M10 15v4a2.5 2.5 0 0 0 2.5 2.5L15.5 15h4.1A1.9 1.9 0 0 0 21.5 13l-1-7A1.9 1.9 0 0 0 18.6 4.4H8.5a1.9 1.9 0 0 0-1.9 1.6"/><rect x="2.5" y="4.4" width="4.1" height="10.6" rx="1.3"/>', s); },
    check: function (s) { return svg('<polyline points="20 6.5 9.4 17.5 4 12.2"/>', s); },
    checkDouble: function (s) { return svg('<polyline points="1.5 12.5 6 17 14.5 8"/><polyline points="9 12.5 12 15.5 20.5 6.5"/>', s); },
    x: function (s) { return svg('<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>', s); },
    users: function (s) { return svg('<path d="M16.5 20.5v-1.8a3.6 3.6 0 0 0-3.6-3.6H6.1a3.6 3.6 0 0 0-3.6 3.6v1.8"/><circle cx="9.5" cy="7.8" r="3.6"/><path d="M21.5 20.5v-1.8a3.6 3.6 0 0 0-2.7-3.5"/><path d="M15.3 4.1a3.6 3.6 0 0 1 0 7"/>', s); },
    doc: function (s) { return svg('<path d="M14 2.6H6.6A1.7 1.7 0 0 0 5 4.3v15.4a1.7 1.7 0 0 0 1.6 1.7h10.8a1.7 1.7 0 0 0 1.6-1.7V7.4z"/><polyline points="14 2.6 14 7.6 19 7.6"/><line x1="8.6" y1="13" x2="15.4" y2="13"/><line x1="8.6" y1="16.6" x2="13" y2="16.6"/>', s); },
    layers: function (s) { return svg('<path d="m12 2.6 9.4 4.7L12 12 2.6 7.3z"/><polyline points="2.6 16.7 12 21.4 21.4 16.7"/><polyline points="2.6 12 12 16.7 21.4 12"/>', s); },
    shield: function (s) { return svg('<path d="M12 21.4s7.6-3.8 7.6-9.5V5.6L12 2.6 4.4 5.6v6.3C4.4 17.6 12 21.4 12 21.4z"/>', s); },
    logout: function (s) { return svg('<path d="M9.6 21.4H5.4a1.9 1.9 0 0 1-1.9-1.9V4.5a1.9 1.9 0 0 1 1.9-1.9h4.2"/><polyline points="16.2 16.8 21 12 16.2 7.2"/><line x1="21" y1="12" x2="9.6" y2="12"/>', s); },
    eye: function (s) { return svg('<path d="M1.6 12S5.8 4.4 12 4.4 22.4 12 22.4 12 18.2 19.6 12 19.6 1.6 12 1.6 12z"/><circle cx="12" cy="12" r="3.1"/>', s); },
    key: function (s) { return svg('<circle cx="7.6" cy="16.4" r="3.9"/><path d="m10.4 13.6 8.2-8.2"/><path d="m16.2 7.8 2.2 2.2"/><path d="m19 5 2.2 2.2"/>', s); },
    alert: function (s) { return svg('<circle cx="12" cy="12" r="9.4"/><line x1="12" y1="7.6" x2="12" y2="12.8"/><circle cx="12" cy="16.4" r=".9" fill="currentColor" stroke="none"/>', s); },
    menu: function (s) { return svg('<line x1="3.5" y1="7" x2="20.5" y2="7"/><line x1="3.5" y1="12" x2="20.5" y2="12"/><line x1="3.5" y1="17" x2="20.5" y2="17"/>', s); },
    trash: function (s) { return svg('<polyline points="3.5 6.4 20.5 6.4"/><path d="M18.4 6.4v13.2a1.9 1.9 0 0 1-1.9 1.9H7.5a1.9 1.9 0 0 1-1.9-1.9V6.4"/><path d="M8.6 6.4V4.5a1.9 1.9 0 0 1 1.9-1.9h3a1.9 1.9 0 0 1 1.9 1.9v1.9"/>', s); },
    edit: function (s) { return svg('<path d="M17 3.4a2.4 2.4 0 0 1 3.4 3.4L7.6 19.6l-4.5 1.1 1.1-4.5z"/>', s); },
    bookmark: function (s) { return svg('<path d="M6 3.5h12v17l-6-4-6 4z"/>', s); },
    share: function (s) { return svg('<path d="M12 15V3.5"/><polyline points="7.5 8 12 3.5 16.5 8"/><path d="M5 12v8h14v-8"/>', s); },
    send: function (s) { return svg('<line x1="12" y1="20" x2="12" y2="4"/><polyline points="5 11 12 4 19 11"/>', s); },
    arrowLeft: function (s) { return svg('<line x1="20" y1="12" x2="5" y2="12"/><polyline points="11 6 5 12 11 18"/>', s); },
    retry: function (s) { return Icons.refresh(s); },
    clock: function (s) { return svg('<circle cx="12" cy="12" r="9.4"/><polyline points="12 6.6 12 12 15.6 13.8"/>', s); }
  };

  /* ── Raymond Global lockup ─────────────────────────────────────────────── */
  var markSequence = 0;
  function mark(size, color) {
    var s = escHtml(size || 26);
    var id = "rg-" + (++markSequence);
    var fill = color == null ? "url(#" + id + ")" : escHtml(color);
    return '<svg width="' + s + '" height="' + s + '" viewBox="0 0 32 32" role="img" aria-label="Raymond Global">' +
      '<defs><linearGradient id="' + id + '" x1="0" y1="0" x2="1" y2="1">' +
      '<stop offset="0" stop-color="#8CF06B"/><stop offset="1" stop-color="#3FBF5A"/>' +
      '</linearGradient></defs>' +
      '<rect x="0.5" y="0.5" width="31" height="31" rx="9.5" fill="' + fill + '"/>' +
      '<ellipse cx="16" cy="16" rx="14.2" ry="6.4" transform="rotate(-30 16 16)" ' +
      'fill="none" stroke="#07130A" stroke-opacity=".38" stroke-width="1.6"/>' +
      '<path fill-rule="evenodd" fill="#07130A" ' +
      'd="M9.6 7.8h8.6a5.05 5.05 0 0 1 1.5 9.88l4.9 6.52h-4.35l-4.55-6.1h-2.5v6.1H9.6zM13.2 10.9v3.9h4.9a1.95 1.95 0 0 0 0-3.9z"/>' +
      '</svg>';
  }

  function lockup(size) {
    return '<span class="lockup">' + mark(size || 28) +
      '<span><span class="lockup-name">Raymond Global</span>' +
      '<span class="lockup-sub">POLICY BADGER</span></span></span>';
  }

  /* ── Helpers ────────────────────────────────────────────────────────────── */
  function escHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function el(id) { return document.getElementById(id); }

  function timeNow() {
    var d = new Date();
    return d.getHours().toString().padStart(2, "0") + ":" +
           d.getMinutes().toString().padStart(2, "0");
  }

  /* ── Toasts ─────────────────────────────────────────────────────────────── */
  function toast(message, type) {
    var host = el("toasts");
    if (!host) {
      host = document.createElement("div");
      host.id = "toasts";
      document.body.appendChild(host);
    }
    var node = document.createElement("div");
    node.className = "toast" + (type ? " t-" + type : "");
    node.textContent = message;
    host.appendChild(node);
    requestAnimationFrame(function () {
      requestAnimationFrame(function () { node.classList.add("show"); });
    });
    setTimeout(function () {
      node.classList.remove("show");
      setTimeout(function () { node.remove(); }, 300);
    }, 3600);
  }

  /* ── Modal ──────────────────────────────────────────────────────────────── */
  function openModal(id) {
    var v = el(id);
    if (v) v.classList.add("show");
  }
  function closeModal(id) {
    var v = el(id);
    if (v) v.classList.remove("show");
  }
  // Clicking the veil (but not the modal itself) dismisses.
  document.addEventListener("click", function (e) {
    if (e.target.classList && e.target.classList.contains("modal-veil")) {
      e.target.classList.remove("show");
    }
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      document.querySelectorAll(".modal-veil.show").forEach(function (v) {
        v.classList.remove("show");
      });
    }
  });

  /* ── Rail ───────────────────────────────────────────────────────────────
     active — "home" | "studio" | "users" | "settings" | "logout"
     user   — { username, role } or null; footer — small print                */
  function renderRail({ active = "", user = null, footer } = {}) {
    var role = user && user.role;
    var isAdmin = role === "super_admin" || role === "manager_admin";
    var nav = [
      { key: "home", label: "Ask Policy Badger", icon: Icons.chat, href: "/" }
    ];
    if (isAdmin) {
      nav.push({ key: "studio", label: "Policy Studio", icon: Icons.layers, href: "/admin#studio" });
      nav.push({ key: "users", label: "Team Access", icon: Icons.users, href: "/admin#users" });
    }
    nav.push({ key: "settings", label: "Settings", icon: Icons.settings, href: "/settings" });
    nav.push({ key: "logout", label: "Log Out", icon: Icons.logout, href: "/logout" });
    var navHtml = nav.map(function (n) {
      return '<a class="rail-item' + (active === n.key ? " active" : "") + '" href="' + n.href + '"' +
        (active === n.key ? ' aria-current="page"' : '') + '>' +
        '<span aria-hidden="true">' + n.icon(18) + '</span><span>' + escHtml(n.label) + '</span></a>';
    }).join("");
    var username = String(user && user.username || "");
    var parts = username.trim().split(/[\s._@-]+/).filter(Boolean);
    var initials = parts.length > 1
      ? (Array.from(parts[0])[0] + Array.from(parts[1])[0]).toUpperCase()
      : Array.from(parts[0] || "?").slice(0, 2).join("").toUpperCase();
    var userHtml = user ? '<div class="rail-user">' +
      '<span class="rail-user-avatar" aria-hidden="true">' + escHtml(initials) + '</span>' +
      '<span class="grow"><span class="rail-user-name">' + escHtml(username) + '</span>' +
      '<span class="rail-user-role">' + escHtml(roleLabel(role)) + '</span></span></div>' : '';

    return '<aside class="rail" id="rail" aria-label="Main navigation" tabindex="-1">' +
      '<div class="rail-head">' + lockup(28) +
        '<button type="button" class="icon-btn" id="rail-menu" title="Settings" aria-label="Settings">' +
        Icons.settings(18) + '</button></div>' +
      '<div class="rail-panel">' +
        '<div class="rail-section-label">Workspace</div>' +
        '<nav class="rail-nav" aria-label="Workspace">' + navHtml + '</nav>' +
        '<div class="rail-foot">' + escHtml(footer == null
          ? "Answers come from your company's published policies. Confirm critical decisions with HR." : footer) + '</div>' +
        userHtml +
        '<button type="button" class="rail-cta" id="new-chat-btn"><span>New Question</span>' +
        '<span class="rail-cta-badge" aria-hidden="true">' + Icons.plus(18) + '</span></button>' +
      '</div></aside><div class="rail-scrim" aria-hidden="true"></div>';
  }

  /* Rebinding releases the previous rail's listeners and inert state. */
  var railCleanup = null;
  function bindRail() {
    if (railCleanup) railCleanup();
    var rail = el("rail");
    if (!rail) return;
    var toggle = el("rail-toggle");
    var menu = el("rail-menu");
    var scrim = rail.nextElementSibling;
    if (!scrim || !scrim.classList.contains("rail-scrim")) scrim = null;
    var canvas = document.querySelector(".canvas");
    var mobile = global.matchMedia("(max-width: 820px)");
    var previousFocus = null;
    var canvasInert = canvas ? canvas.inert : false;
    var opened = false;
    var listeners = [];
    function on(target, type, handler) {
      if (!target) return;
      target.addEventListener(type, handler);
      listeners.push(function () { target.removeEventListener(type, handler); });
    }
    function controls() {
      return Array.from(rail.querySelectorAll('a[href], button, input, select, textarea, [tabindex]'))
        .filter(function (node) {
          return node.tabIndex >= 0 && !node.disabled && node.getClientRects().length;
        });
    }
    function sync() {
      var open = mobile.matches && rail.classList.contains("open");
      if (open && !opened) previousFocus = document.activeElement;
      rail.inert = mobile.matches && !open;
      if (canvas) canvas.inert = open || canvasInert;
      if (toggle) {
        toggle.setAttribute("aria-controls", "rail");
        toggle.setAttribute("aria-expanded", String(open));
      }
      if (menu) {
        menu.setAttribute("aria-label", open ? "Close navigation" : "Settings");
        menu.setAttribute("title", open ? "Close navigation" : "Settings");
      }
      if (open && !opened) {
        (controls()[0] || rail).focus();
      } else if (!open && opened && rail.contains(document.activeElement) && mobile.matches) {
        var target = previousFocus && previousFocus.isConnected ? previousFocus : toggle;
        if (target) target.focus();
      }
      opened = open;
    }
    function close() { rail.classList.remove("open"); sync(); }
    on(toggle, "click", function () { rail.classList.toggle("open"); sync(); });
    on(menu, "click", function () {
      if (mobile.matches && opened) close();
      else global.location.href = "/settings";
    });
    on(scrim, "click", close);
    on(rail, "click", function (event) {
      if (event.target.closest("a[href]")) close();
    });
    on(document, "keydown", function (event) {
      if (!opened || event.defaultPrevented) return;
      if (event.key === "Escape") { event.preventDefault(); close(); }
      if (event.key === "Tab") {
        var items = controls();
        var first = items[0] || rail;
        var last = items[items.length - 1] || rail;
        if (!rail.contains(document.activeElement) || document.activeElement === rail ||
            (event.shiftKey && document.activeElement === first) ||
            (!event.shiftKey && document.activeElement === last)) {
          event.preventDefault();
          (event.shiftKey ? last : first).focus();
        }
      }
    });
    function resize() { if (!mobile.matches) rail.classList.remove("open"); sync(); }
    if (mobile.addEventListener) on(mobile, "change", resize);
    else {
      mobile.addListener(resize);
      listeners.push(function () { mobile.removeListener(resize); });
    }
    var observer = new MutationObserver(sync);
    observer.observe(rail, { attributes: true, attributeFilter: ["class"] });
    sync();
    railCleanup = function () {
      observer.disconnect();
      close();
      listeners.forEach(function (remove) { remove(); });
      rail.inert = false;
      if (canvas) canvas.inert = canvasInert;
      if (!rail.isConnected && scrim) scrim.remove();
      railCleanup = null;
    };
  }

  /* ── Session ────────────────────────────────────────────────────────────── */
  var _me = null;
  async function me() {
    if (_me) return _me;
    try {
      var res = await fetch("/api/auth/me");
      if (!res.ok) return null;
      _me = await res.json();
      return _me;
    } catch (e) {
      return null;
    }
  }

  function roleLabel(role) {
    return role === "super_admin" ? "Super Admin"
         : role === "manager_admin" ? "Manager Admin"
         : "Employee";
  }

  /* ── Auto-growing textarea ──────────────────────────────────────────────── */
  function autoGrow(textarea, max) {
    if (!textarea) return;
    var cap = max || 168;
    function fit() {
      textarea.style.height = "auto";
      textarea.style.height = Math.min(textarea.scrollHeight, cap) + "px";
    }
    textarea.addEventListener("input", fit);
    fit();
  }

  global.Badger = {
    Icons: Icons,
    mark: mark,
    lockup: lockup,
    svg: svg,
    escHtml: escHtml,
    el: el,
    timeNow: timeNow,
    toast: toast,
    openModal: openModal,
    closeModal: closeModal,
    renderRail: renderRail,
    bindRail: bindRail,
    me: me,
    roleLabel: roleLabel,
    autoGrow: autoGrow
  };
})(window);
