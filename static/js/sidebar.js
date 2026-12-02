/**
 * sidebar.js — SecureVision sidebar interactions
 * Handles: collapse/expand, mobile overlay, search, user dropdown, notifications
 */
'use strict';

const SIDEBAR      = document.getElementById('sidebar');
const OVERLAY      = document.getElementById('sb-overlay');
const TOGGLE_BTN   = document.getElementById('sb-toggle');
const SEARCH_INPUT = document.getElementById('global-search');
const SEARCH_RES   = document.getElementById('search-results');
const NOTIF_DOT    = document.getElementById('notif-dot');

const COLLAPSED_KEY = 'sv_sidebar_collapsed';
const isMobile = () => window.innerWidth <= 768;

/* ── Sidebar collapse / expand ───────────────────────────────────── */

function setSidebarCollapsed(collapsed) {
  if (isMobile()) return; // mobile uses overlay model, not collapse
  if (collapsed) {
    SIDEBAR.classList.add('collapsed');
  } else {
    SIDEBAR.classList.remove('collapsed');
  }
  try { localStorage.setItem(COLLAPSED_KEY, collapsed ? '1' : '0'); } catch (_) {}
}

function toggleSidebar() {
  if (isMobile()) {
    // Mobile: slide in/out with overlay
    const open = SIDEBAR.classList.toggle('mobile-open');
    if (OVERLAY) OVERLAY.classList.toggle('visible', open);
  } else {
    setSidebarCollapsed(!SIDEBAR.classList.contains('collapsed'));
  }
}

// Restore persisted state on desktop
if (!isMobile()) {
  try {
    if (localStorage.getItem(COLLAPSED_KEY) === '1') {
      SIDEBAR.classList.add('collapsed');
    }
  } catch (_) {}
}

if (TOGGLE_BTN) TOGGLE_BTN.addEventListener('click', toggleSidebar);

// Close mobile sidebar when overlay clicked
if (OVERLAY) {
  OVERLAY.addEventListener('click', () => {
    SIDEBAR.classList.remove('mobile-open');
    OVERLAY.classList.remove('visible');
  });
}

// Handle resize: clean up mobile state if resized to desktop
window.addEventListener('resize', () => {
  if (!isMobile()) {
    SIDEBAR.classList.remove('mobile-open');
    if (OVERLAY) OVERLAY.classList.remove('visible');
  }
});

/* ── Global search ───────────────────────────────────────────────── */

let searchTimer = null;

if (SEARCH_INPUT) {
  SEARCH_INPUT.addEventListener('input', () => {
    clearTimeout(searchTimer);
    const q = SEARCH_INPUT.value.trim();
    if (q.length < 2) { closeSearch(); return; }
    searchTimer = setTimeout(() => runSearch(q), 280);
  });

  SEARCH_INPUT.addEventListener('keydown', e => {
    if (e.key === 'Escape') { closeSearch(); SEARCH_INPUT.blur(); }
  });

  // Close when clicking outside
  document.addEventListener('click', e => {
    if (!SEARCH_INPUT.contains(e.target) && (!SEARCH_RES || !SEARCH_RES.contains(e.target))) {
      closeSearch();
    }
  });
}

function runSearch(q) {
  fetch(`/api/search?q=${encodeURIComponent(q)}`)
    .then(r => r.json())
    .then(results => {
      if (!SEARCH_RES) return;
      if (!results.length) {
        SEARCH_RES.innerHTML = `<div class="sr-empty">No results for "${escH(q)}"</div>`;
      } else {
        SEARCH_RES.innerHTML = results.map(r => `
          <a href="${escH(r.url)}" class="sr-item">
            <div class="sr-icon"><i class="bi ${escH(r.icon)}"></i></div>
            <div>
              <div class="sr-label">${escH(r.label)}</div>
              <div class="sr-sub">${escH(r.type)}${r.sub ? ' · ' + escH(r.sub) : ''}</div>
            </div>
          </a>`).join('');
      }
      SEARCH_RES.classList.add('open');
    })
    .catch(() => closeSearch());
}

function closeSearch() {
  if (SEARCH_RES) { SEARCH_RES.innerHTML = ''; SEARCH_RES.classList.remove('open'); }
}

/* ── User dropdown ───────────────────────────────────────────────── */

const userDropWrap = document.querySelector('.tb-dropdown');
const userDropBtn  = document.getElementById('tb-user-btn');

if (userDropBtn) {
  userDropBtn.addEventListener('click', e => {
    e.stopPropagation();
    userDropWrap.classList.toggle('open');
  });
  document.addEventListener('click', () => {
    if (userDropWrap) userDropWrap.classList.remove('open');
  });
}

/* ── Notification badge (polls /api/stats) ───────────────────────── */

function refreshNotifBadge() {
  fetch('/api/stats')
    .then(r => r.json())
    .then(d => {
      // Topbar notification dot
      if (NOTIF_DOT) {
        NOTIF_DOT.classList.toggle('has-notif', d.unreviewed_events > 0);
      }
      // Sidebar badge on Events
      const evBadge = document.getElementById('sb-badge-events');
      if (evBadge) {
        if (d.unreviewed_events > 0) {
          evBadge.textContent = d.unreviewed_events > 99 ? '99+' : d.unreviewed_events;
          evBadge.style.display = '';
        } else {
          evBadge.style.display = 'none';
        }
      }
      // Sidebar badge on Recordings
      const recBadge = document.getElementById('sb-badge-recordings');
      if (recBadge) {
        if (d.active_recordings > 0) {
          recBadge.textContent = 'REC';
          recBadge.style.display = '';
        } else {
          recBadge.style.display = 'none';
        }
      }
      // Sidebar badge on Alerts
      const alBadge = document.getElementById('sb-badge-alerts');
      if (alBadge) {
        if (d.unreviewed_events > 0) {
          alBadge.textContent = d.unreviewed_events > 99 ? '99+' : d.unreviewed_events;
          alBadge.style.display = '';
        } else {
          alBadge.style.display = 'none';
        }
      }
      // System status indicator
      const sysLabel = document.getElementById('sys-status-label');
      if (sysLabel) {
        sysLabel.textContent = d.active_cameras > 0
          ? `${d.active_cameras} cam${d.active_cameras > 1 ? 's' : ''} live`
          : 'System idle';
      }
    })
    .catch(() => {});
}

refreshNotifBadge();
setInterval(refreshNotifBadge, 8000);

/* ── Keyboard shortcut: Ctrl+K = focus search ────────────────────── */

document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
    e.preventDefault();
    if (SEARCH_INPUT) { SEARCH_INPUT.focus(); SEARCH_INPUT.select(); }
  }
});

/* ── Helper ──────────────────────────────────────────────────────── */
function escH(s) {
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
