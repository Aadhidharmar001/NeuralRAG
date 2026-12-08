from __future__ import annotations

import html
import json
import re
from typing import Dict, List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR ICON SYSTEM (Lucide-style 1.75px stroke SVGs — zero emojis)
# ─────────────────────────────────────────────────────────────────────────────

def svg_icon(name: str, size: int = 16, cls: str = "") -> str:
    """Return a crisp inline SVG icon with consistent stroke weight."""
    paths: Dict[str, str] = {
        "cpu": (
            '<rect x="4" y="4" width="16" height="16" rx="2"/>'
            '<rect x="9" y="9" width="6" height="6"/>'
            '<path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>'
        ),
        "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
        "file": (
            '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>'
            '<polyline points="14 2 14 8 20 8"/>'
        ),
        "globe": (
            '<circle cx="12" cy="12" r="10"/>'
            '<line x1="2" y1="12" x2="22" y2="12"/>'
            '<path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>'
        ),
        "shield_check": (
            '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
            '<path d="m9 12 2 2 4-4"/>'
        ),
        "shield_alert": (
            '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
            '<line x1="12" y1="8" x2="12" y2="12"/>'
            '<line x1="12" y1="16" x2="12.01" y2="16"/>'
        ),
        "sparkles": (
            '<path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/>'
        ),
        "search": (
            '<circle cx="11" cy="11" r="8"/>'
            '<line x1="21" y1="21" x2="16.65" y2="16.65"/>'
        ),
        "database": (
            '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
            '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>'
            '<path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/>'
        ),
        "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
        "layers": (
            '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
            '<polyline points="2 17 12 22 22 17"/>'
            '<polyline points="2 12 12 17 22 12"/>'
        ),
        "book_open": (
            '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>'
            '<path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>'
        ),
        "git_branch": (
            '<line x1="6" y1="3" x2="6" y2="15"/>'
            '<circle cx="18" cy="6" r="3"/>'
            '<circle cx="6" cy="18" r="3"/>'
            '<path d="M18 9a9 9 0 0 1-9 9"/>'
        ),
        "check": '<polyline points="20 6 9 17 4 12"/>',
        "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
        "sliders": (
            '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
            '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
            '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
            '<line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/>'
            '<line x1="17" y1="16" x2="23" y2="16"/>'
        ),
        "microscope": (
            '<path d="M6 18h8"/><path d="M3 22h18"/><path d="M14 22a7 7 0 1 0 0-14h-1"/>'
            '<path d="M9 14h2"/><path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/>'
            '<path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/>'
        ),
        "wrench": (
            '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>'
        ),
        "terminal": '<polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/>',
    }
    body = paths.get(name, paths["sparkles"])
    cls_attr = f' class="{cls}"' if cls else ""
    return (
        f'<svg{cls_attr} width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


def brand_mark_svg(size: int = 36, uid: str = "nrBrand") -> str:
    """Crisp geometric NeuralRAG emblem (neural hex lattice + core node)."""
    return (
        f'<svg class="nr-brand-mark" width="{size}" height="{size}" viewBox="0 0 48 48" '
        f'fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<defs>'
        f'<linearGradient id="{uid}Grad" x1="4" y1="4" x2="44" y2="44" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="#818CF8"/>'
        f'<stop offset="55%" stop-color="#6366F1"/>'
        f'<stop offset="100%" stop-color="#2DD4BF"/>'
        f'</linearGradient>'
        f'<linearGradient id="{uid}Fill" x1="12" y1="10" x2="36" y2="38" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="#6366F1" stop-opacity="0.22"/>'
        f'<stop offset="100%" stop-color="#2DD4BF" stop-opacity="0.08"/>'
        f'</linearGradient>'
        f'</defs>'
        f'<path d="M24 4L41 13.8V34.2L24 44L7 34.2V13.8L24 4Z" '
        f'fill="url(#{uid}Fill)" stroke="url(#{uid}Grad)" stroke-width="2.2" stroke-linejoin="round"/>'
        f'<path d="M24 12L34.5 18V30L24 36L13.5 30V18L24 12Z" '
        f'stroke="rgba(255,255,255,0.22)" stroke-width="1.2" stroke-linejoin="round"/>'
        f'<path d="M24 4V12M41 13.8L34.5 18M41 34.2L34.5 30M24 44V36M7 34.2L13.5 30M7 13.8L13.5 18" '
        f'stroke="rgba(129,140,248,0.45)" stroke-width="1.2"/>'
        f'<circle cx="24" cy="24" r="4.5" fill="url(#{uid}Grad)"/>'
        f'<circle cx="24" cy="12" r="2" fill="#818CF8"/>'
        f'<circle cx="34.5" cy="30" r="2" fill="#2DD4BF"/>'
        f'<circle cx="13.5" cy="30" r="2" fill="#818CF8"/>'
        f'</svg>'
    )


# ─────────────────────────────────────────────────────────────────────────────
# OBSIDIAN INTELLIGENCE STUDIO DESIGN SYSTEM CSS
# ─────────────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg-void: #090B10;
  --bg-rail: #0B0E16;
  --bg-elevated: #0F131C;
  --bg-panel: rgba(15, 19, 28, 0.78);
  --bg-glass: rgba(21, 27, 42, 0.56);
  --bg-glass-hover: rgba(30, 38, 58, 0.72);

  --border-subtle: rgba(255, 255, 255, 0.075);
  --border-medium: rgba(255, 255, 255, 0.14);
  --border-accent: rgba(99, 102, 241, 0.48);

  --accent: #6366F1;
  --accent-bright: #818CF8;
  --accent-dim: rgba(99, 102, 241, 0.14);
  --teal: #2DD4BF;
  --teal-dim: rgba(45, 212, 191, 0.12);
  --teal-border: rgba(45, 212, 191, 0.32);
  --emerald: #10B981;
  --emerald-dim: rgba(16, 185, 129, 0.12);
  --emerald-border: rgba(16, 185, 129, 0.34);
  --amber: #F59E0B;
  --amber-dim: rgba(245, 158, 11, 0.12);
  --amber-border: rgba(245, 158, 11, 0.34);
  --rose: #F43F5E;
  --rose-dim: rgba(244, 63, 94, 0.12);
  --rose-border: rgba(244, 63, 94, 0.34);
  --violet: #A78BFA;
  --violet-dim: rgba(167, 139, 250, 0.12);
  --violet-border: rgba(167, 139, 250, 0.34);

  --text-primary: #F1F5F9;
  --text-secondary: #94A3B8;
  --text-muted: #64748B;

  --radius-sm: 8px;
  --radius-md: 14px;
  --radius-lg: 20px;
  --ease-expo: cubic-bezier(0.16, 1, 0.3, 1);
}

*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp {
  background-color: var(--bg-void) !important;
  color: var(--text-primary) !important;
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
  font-size: 15px;
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
}

/* Atmospheric obsidian backdrop */
.stApp::before {
  content: '';
  position: fixed;
  inset: 0;
  background-image:
    radial-gradient(ellipse 65% 45% at 15% -5%, rgba(99, 102, 241, 0.14) 0%, transparent 65%),
    radial-gradient(ellipse 55% 40% at 88% 105%, rgba(45, 212, 191, 0.09) 0%, transparent 65%),
    radial-gradient(rgba(255, 255, 255, 0.045) 1px, transparent 1px);
  background-size: 100% 100%, 100% 100%, 28px 28px;
  pointer-events: none;
  z-index: 0;
}

/* Streamlit Chrome Cleanup */
[data-testid="stHeader"] {
  background: transparent !important;
  height: 2.25rem !important;
}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"], .stAppDeployButton, [data-testid="stToolbarActions"] { display: none !important; }
[data-testid="stBottom"], [data-testid="stBottomContainer"], [data-testid="stBottomBlockContainer"] {
  background: linear-gradient(to top, rgba(9, 11, 16, 0.96) 55%, rgba(9, 11, 16, 0)) !important;
}

.block-container {
  padding: 0.75rem 2.25rem 4.75rem !important;
  max-width: 1060px !important;
  margin: 0 auto !important;
  position: relative;
  z-index: 1;
}

/* Custom Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.18); border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: rgba(129, 140, 248, 0.55); }

/* ── SIDEBAR RAIL ─────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
  background: var(--bg-rail) !important;
  border-right: 1px solid var(--border-subtle) !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding: 1rem 0.95rem 2rem !important;
}

.nr-sb-brand {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 0.4rem 0.35rem 1.1rem;
  margin-bottom: 0.5rem;
  border-bottom: 1px solid var(--border-subtle);
}
.nr-brand-mark {
  flex-shrink: 0;
  filter: drop-shadow(0 0 14px rgba(99, 102, 241, 0.35));
}
.nr-sb-title {
  font-size: 1.18rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  color: var(--text-primary);
  line-height: 1.15;
}
.nr-sb-sub {
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--teal);
  margin-top: 2px;
}

/* Sidebar Native Container Cards via st-key */
[class*="st-key-sb_card_"] {
  background: rgba(15, 19, 29, 0.72) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-md) !important;
  padding: 0.85rem 0.9rem !important;
  margin-bottom: 0.75rem !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.035) !important;
}
[class*="st-key-sb_card_"]:hover {
  border-color: var(--border-medium) !important;
}

.nr-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.65rem;
}
.nr-card-label {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--text-secondary);
}
.nr-card-label svg { color: var(--accent-bright); }

/* Sidebar File / Domain Item Pills */
.nr-list-item {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 10px;
  background: rgba(9, 11, 16, 0.55);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  transition: border-color 0.2s var(--ease-expo), background 0.2s var(--ease-expo);
  height: 38px;
}
.nr-list-item:hover {
  border-color: var(--border-accent);
  background: rgba(99, 102, 241, 0.08);
}
.nr-list-icon { color: var(--accent-bright); display: inline-flex; flex-shrink: 0; }
.nr-list-icon.ok { color: var(--emerald); }
.nr-list-name {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  color: var(--text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  flex: 1;
}
.nr-list-meta {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.66rem;
  color: var(--text-muted);
  flex-shrink: 0;
}

/* Status Badges */
.nr-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.03em;
  border: 1px solid transparent;
}
.nr-pill.ok { background: var(--emerald-dim); color: var(--emerald); border-color: var(--emerald-border); }
.nr-pill.warn { background: var(--amber-dim); color: var(--amber); border-color: var(--amber-border); }
.nr-pill.err { background: var(--rose-dim); color: var(--rose); border-color: var(--rose-border); }
.nr-pill.rag { background: var(--teal-dim); color: var(--teal); border-color: var(--teal-border); }
.nr-pill.summary { background: var(--violet-dim); color: var(--violet); border-color: var(--violet-border); }
.nr-pill.neutral { background: rgba(255,255,255,0.04); color: var(--text-secondary); border-color: var(--border-subtle); }

.nr-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  animation: nrPulse 2.2s infinite ease-in-out;
}

/* System Diagnostics Grid inside Sidebar */
.nr-stat-grid {
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.nr-stat-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 5px 8px;
  border-radius: 7px;
  background: rgba(9, 11, 16, 0.45);
  border: 1px solid rgba(255, 255, 255, 0.04);
}
.nr-stat-label {
  font-size: 0.72rem;
  color: var(--text-muted);
  font-weight: 500;
}
.nr-stat-value {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.65rem;
  font-weight: 600;
  color: var(--text-primary);
  text-align: right;
  word-break: break-all;
}
.nr-stat-value.ok { color: var(--emerald); }
.nr-stat-value.err { color: var(--rose); }

/* ── RADIO & CONTROLS OVERRIDES ───────────────────────────────────────────── */
div[data-testid="stRadio"] > div { gap: 6px !important; }
div[data-testid="stRadio"] label {
  background: rgba(9, 11, 16, 0.55) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-sm) !important;
  padding: 8px 12px !important;
  color: var(--text-secondary) !important;
  transition: all 0.2s var(--ease-expo) !important;
  cursor: pointer !important;
}
div[data-testid="stRadio"] label:hover {
  border-color: var(--border-accent) !important;
  color: var(--text-primary) !important;
  background: rgba(99, 102, 241, 0.07) !important;
}
div[data-testid="stRadio"] label:has(input:checked) {
  background: linear-gradient(135deg, rgba(99, 102, 241, 0.18), rgba(45, 212, 191, 0.08)) !important;
  border-color: var(--accent) !important;
  color: var(--text-primary) !important;
  box-shadow: 0 0 0 1px rgba(99, 102, 241, 0.25), 0 6px 18px rgba(0, 0, 0, 0.25) !important;
}
div[data-testid="stRadio"] input[type="radio"] { display: none !important; }

/* Selectbox & Inputs */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
  background: rgba(9, 11, 16, 0.65) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-sm) !important;
  color: var(--text-primary) !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
  border-color: var(--border-accent) !important;
}
div[data-baseweb="input"] > div:focus-within {
  border-color: var(--accent-bright) !important;
  box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.18) !important;
}

/* File Uploader */
section[data-testid="stSidebar"] .stFileUploader section {
  background: rgba(9, 11, 16, 0.52) !important;
  border: 1px dashed rgba(129, 140, 248, 0.35) !important;
  border-radius: var(--radius-md) !important;
  padding: 0.75rem !important;
  transition: all 0.25s var(--ease-expo) !important;
}
section[data-testid="stSidebar"] .stFileUploader section:hover {
  border-color: var(--accent-bright) !important;
  background: rgba(99, 102, 241, 0.08) !important;
}

/* Segmented Control (Top Workspace Switcher) */
div[data-testid="stSegmentedControl"] > div {
  background: rgba(15, 19, 28, 0.75) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: 12px !important;
  padding: 3px !important;
}
div[data-testid="stSegmentedControl"] button {
  border-radius: 9px !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
  transition: all 0.2s var(--ease-expo) !important;
}

/* Global Buttons */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  background: rgba(21, 27, 42, 0.72) !important;
  color: var(--text-primary) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-sm) !important;
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
  transition: all 0.22s var(--ease-expo) !important;
  cursor: pointer !important;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
  background: rgba(99, 102, 241, 0.16) !important;
  border-color: var(--accent-bright) !important;
  box-shadow: 0 6px 20px rgba(99, 102, 241, 0.18) !important;
  transform: translateY(-1px);
}
.stButton > button:active { transform: translateY(0) scale(0.985); }
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
  border-color: rgba(129, 140, 248, 0.65) !important;
  color: #FFFFFF !important;
  box-shadow: 0 6px 20px rgba(79, 70, 229, 0.35) !important;
}
.stButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #818CF8 0%, #6366F1 100%) !important;
  box-shadow: 0 8px 26px rgba(99, 102, 241, 0.45) !important;
}

/* ── COMMAND HEADER ───────────────────────────────────────────────────────── */
.nr-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0.65rem 1.1rem;
  margin-bottom: 0.55rem;
  background: linear-gradient(180deg, rgba(17, 22, 34, 0.86) 0%, rgba(12, 16, 25, 0.78) 100%);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-lg);
  backdrop-filter: blur(18px);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 16px 40px rgba(0, 0, 0, 0.28);
  flex-wrap: wrap;
}
.nr-header-left {
  display: flex;
  align-items: center;
  gap: 14px;
}
.nr-header-title {
  font-size: 1.32rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  color: var(--text-primary);
  display: flex;
  align-items: center;
  gap: 8px;
}
.nr-header-ver {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.64rem;
  font-weight: 600;
  color: var(--accent-bright);
  background: var(--accent-dim);
  border: 1px solid rgba(129, 140, 248, 0.3);
  padding: 2px 7px;
  border-radius: 6px;
}
.nr-header-sub {
  font-size: 0.78rem;
  color: var(--text-secondary);
  margin-top: 2px;
}
.nr-telemetry-strip {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.nr-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 10px;
  background: rgba(9, 11, 16, 0.65);
  border: 1px solid var(--border-subtle);
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  color: var(--text-secondary);
}
.nr-chip strong { color: var(--text-primary); font-weight: 600; }
.nr-chip.live {
  background: var(--emerald-dim);
  border-color: var(--emerald-border);
  color: var(--emerald);
  font-weight: 600;
}

/* ── HERO / EMPTY STATE ───────────────────────────────────────────────────── */
.nr-hero {
  position: relative;
  text-align: center;
  padding: 1.05rem 1.25rem 0.95rem;
  margin-bottom: 0.6rem;
  border-radius: var(--radius-lg);
  background:
    radial-gradient(ellipse 70% 60% at 50% 0%, rgba(99, 102, 241, 0.14) 0%, transparent 70%),
    rgba(15, 19, 28, 0.55);
  border: 1px solid var(--border-subtle);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
  overflow: hidden;
  animation: nrFadeUp 0.5s var(--ease-expo) both;
}
.nr-hero-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 3px 10px;
  border-radius: 999px;
  background: rgba(99, 102, 241, 0.12);
  border: 1px solid rgba(129, 140, 248, 0.28);
  color: var(--accent-bright);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  margin-bottom: 0.45rem;
}
.nr-hero-title {
  font-size: clamp(1.5rem, 2.8vw, 2.05rem);
  font-weight: 800;
  letter-spacing: -0.035em;
  line-height: 1.12;
  color: var(--text-primary);
  margin: 0 auto 0.4rem;
  max-width: 680px;
}
.nr-hero-title em {
  font-family: 'Instrument Serif', Georgia, serif;
  font-style: italic;
  font-weight: 400;
  font-size: 1.08em;
  background: linear-gradient(120deg, #818CF8 0%, #2DD4BF 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.nr-hero-sub {
  font-size: 0.84rem;
  color: var(--text-secondary);
  max-width: 560px;
  margin: 0 auto 0.65rem;
  line-height: 1.45;
}
.nr-hero-stats {
  display: inline-flex;
  align-items: center;
  gap: 18px;
  padding: 7px 16px;
  border-radius: 999px;
  background: rgba(9, 11, 16, 0.6);
  border: 1px solid var(--border-subtle);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: var(--text-secondary);
  flex-wrap: wrap;
  justify-content: center;
}
.nr-hero-stats span b { color: var(--text-primary); }

/* Quick-Start Prompt Cards */
[class*="st-key-prompt_card_"] {
  background: linear-gradient(180deg, rgba(18, 24, 38, 0.8) 0%, rgba(13, 17, 27, 0.75) 100%) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-md) !important;
  padding: 0.72rem 0.9rem !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
  transition: transform 0.25s var(--ease-expo), border-color 0.25s var(--ease-expo), box-shadow 0.25s var(--ease-expo) !important;
}
[class*="st-key-prompt_card_"]:hover {
  transform: translateY(-2px);
  border-color: var(--border-accent) !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 14px 32px rgba(0, 0, 0, 0.35) !important;
}
.nr-pcard-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.35rem;
}
.nr-pcard-icon {
  width: 28px;
  height: 28px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--accent-dim);
  border: 1px solid rgba(129, 140, 248, 0.28);
  color: var(--accent-bright);
}
.nr-pcard-icon.teal { background: var(--teal-dim); border-color: var(--teal-border); color: var(--teal); }
.nr-pcard-icon.violet { background: var(--violet-dim); border-color: var(--violet-border); color: var(--violet); }
.nr-pcard-icon.emerald { background: var(--emerald-dim); border-color: var(--emerald-border); color: var(--emerald); }
.nr-pcard-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.63rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-muted);
}
.nr-pcard-title {
  font-size: 0.89rem;
  font-weight: 700;
  color: var(--text-primary);
  margin-bottom: 0.15rem;
}
.nr-pcard-desc {
  font-size: 0.76rem;
  color: var(--text-secondary);
  line-height: 1.42;
  margin-bottom: 0.65rem;
  min-height: 3.2rem;
}

/* ── CONVERSATION STREAM ──────────────────────────────────────────────────── */
.nr-user-row {
  display: flex;
  justify-content: flex-end;
  margin: 1rem 0 0.75rem;
  animation: nrFadeUp 0.28s var(--ease-expo) both;
}
.nr-user-bubble {
  max-width: 78%;
  background: linear-gradient(135deg, rgba(99, 102, 241, 0.22), rgba(79, 70, 229, 0.16));
  border: 1px solid rgba(129, 140, 248, 0.36);
  border-radius: 18px 18px 4px 18px;
  padding: 0.85rem 1.2rem;
  font-size: 0.94rem;
  color: var(--text-primary);
  line-height: 1.6;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.35);
}

/* Assistant Card Container via st-key */
[class*="st-key-ai_card_"] {
  background: linear-gradient(180deg, rgba(16, 21, 32, 0.84) 0%, rgba(12, 16, 25, 0.78) 100%) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-md) !important;
  padding: 1.15rem 1.25rem 0.95rem !important;
  margin-bottom: 1rem !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 12px 32px rgba(0, 0, 0, 0.28) !important;
  animation: nrFadeUp 0.32s var(--ease-expo) both;
}
[class*="st-key-ai_card_"]:hover {
  border-color: var(--border-medium) !important;
}

.nr-ai-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding-bottom: 0.75rem;
  margin-bottom: 0.85rem;
  border-bottom: 1px solid var(--border-subtle);
  flex-wrap: wrap;
}
.nr-ai-id {
  display: flex;
  align-items: center;
  gap: 10px;
}
.nr-ai-avatar {
  width: 30px;
  height: 30px;
  border-radius: 9px;
  background: linear-gradient(135deg, rgba(99, 102, 241, 0.28), rgba(45, 212, 191, 0.22));
  border: 1px solid rgba(129, 140, 248, 0.38);
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--text-primary);
}
.nr-ai-name {
  font-size: 0.85rem;
  font-weight: 700;
  color: var(--text-primary);
}
.nr-ai-meta {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.nr-latency {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  color: var(--text-muted);
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

/* Source Pills Row */
.nr-sources-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-top: 0.85rem;
  padding-top: 0.75rem;
  border-top: 1px solid var(--border-subtle);
}
.nr-sources-lbl {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--text-muted);
  margin-right: 4px;
}
.nr-src-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 10px;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  border: 1px solid;
}
.nr-src-pill.rag { background: var(--teal-dim); color: var(--teal); border-color: var(--teal-border); }
.nr-src-pill.web { background: var(--emerald-dim); color: var(--emerald); border-color: var(--emerald-border); }

/* Evidence Cards inside Expander */
.nr-evidence-card {
  background: rgba(9, 11, 16, 0.68);
  border: 1px solid var(--border-subtle);
  border-left: 3px solid var(--teal);
  border-radius: 10px;
  padding: 0.75rem 0.95rem;
  margin-bottom: 0.55rem;
}
.nr-evidence-card.web { border-left-color: var(--emerald); }
.nr-evidence-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 0.35rem;
}
.nr-evidence-title {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.73rem;
  font-weight: 600;
  color: var(--text-primary);
}
.nr-evidence-score {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.67rem;
  color: var(--teal);
  background: var(--teal-dim);
  padding: 2px 7px;
  border-radius: 999px;
}
.nr-evidence-snippet {
  font-size: 0.81rem;
  color: var(--text-secondary);
  line-height: 1.55;
  white-space: pre-wrap;
}

/* ── WORKFLOW EXECUTION TRACE ─────────────────────────────────────────────── */
.nr-trace {
  background: rgba(13, 17, 27, 0.88);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  padding: 1rem 1.2rem;
  margin: 0.75rem 0 1rem;
  backdrop-filter: blur(16px);
}
.nr-trace-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.85rem;
}
.nr-trace-title {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.71rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--accent-bright);
}
.nr-stepper-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 8px;
}
.nr-step-node {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 0.6rem 0.75rem;
  border-radius: 10px;
  background: rgba(9, 11, 16, 0.55);
  border: 1px solid var(--border-subtle);
  transition: all 0.25s var(--ease-expo);
}
.nr-step-node.done { border-color: var(--emerald-border); background: rgba(16, 185, 129, 0.06); }
.nr-step-node.running {
  border-color: var(--accent-bright);
  background: rgba(99, 102, 241, 0.12);
  box-shadow: 0 0 18px rgba(99, 102, 241, 0.2);
}
.nr-step-node.blocked { border-color: var(--rose-border); background: var(--rose-dim); }
.nr-step-node.skipped { opacity: 0.42; }

.nr-step-badge {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  margin-top: 1px;
  background: rgba(255, 255, 255, 0.05);
  border: 1.5px solid var(--border-medium);
  color: var(--text-muted);
}
.nr-step-node.done .nr-step-badge { border-color: var(--emerald); background: var(--emerald-dim); color: var(--emerald); }
.nr-step-node.running .nr-step-badge { border-color: var(--accent-bright); background: var(--accent-dim); color: var(--accent-bright); animation: nrPulse 1.2s infinite; }
.nr-step-node.blocked .nr-step-badge { border-color: var(--rose); background: var(--rose-dim); color: var(--rose); }
.nr-step-name { font-size: 0.79rem; font-weight: 700; color: var(--text-primary); line-height: 1.25; }
.nr-step-desc { font-size: 0.7rem; color: var(--text-secondary); margin-top: 2px; line-height: 1.3; }
.nr-step-time {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.64rem;
  color: var(--teal);
  margin-top: 3px;
}

/* ── KNOWLEDGE VAULT & METRIC CARDS ───────────────────────────────────────── */
.nr-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  margin-bottom: 1.15rem;
}
.nr-kpi-card {
  background: rgba(15, 19, 28, 0.78);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  padding: 0.95rem 1.05rem;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
}
.nr-kpi-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--text-muted);
  display: flex;
  align-items: center;
  gap: 6px;
}
.nr-kpi-val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.55rem;
  font-weight: 700;
  color: var(--text-primary);
  margin-top: 4px;
  letter-spacing: -0.02em;
}
.nr-kpi-sub {
  font-size: 0.74rem;
  color: var(--text-secondary);
  margin-top: 2px;
}

/* ── EXPANDERS & CODE BLOCKS ──────────────────────────────────────────────── */
div[data-testid="stExpander"] {
  background: rgba(11, 14, 22, 0.65) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-sm) !important;
}
div[data-testid="stExpander"] summary {
  font-size: 0.81rem !important;
  font-weight: 600 !important;
  color: var(--text-secondary) !important;
}
div[data-testid="stExpander"] summary:hover { color: var(--text-primary) !important; }

/* Chat Input Floating Command Bar */
[data-testid="stChatInput"] {
  background: rgba(15, 19, 28, 0.88) !important;
  border: 1px solid var(--border-medium) !important;
  border-radius: 18px !important;
  backdrop-filter: blur(22px) !important;
  box-shadow: 0 14px 40px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
[data-testid="stChatInput"]:focus-within {
  border-color: var(--accent-bright) !important;
  box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2), 0 14px 40px rgba(0, 0, 0, 0.5) !important;
}

/* Markdown Typography Polish inside Assistant Cards */
[class*="st-key-ai_card_"] h1,
[class*="st-key-ai_card_"] h2,
[class*="st-key-ai_card_"] h3 {
  letter-spacing: -0.02em;
  color: var(--text-primary);
  margin-top: 0.9rem;
}
[class*="st-key-ai_card_"] code {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.84em;
  background: rgba(99, 102, 241, 0.12);
  border: 1px solid rgba(129, 140, 248, 0.22);
  padding: 1px 5px;
  border-radius: 5px;
  color: #C7D2FE;
}

@keyframes nrPulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.38; } }
@keyframes nrFadeUp {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}

@media (max-width: 768px) {
  .block-container { padding: 1.1rem 1rem 5.5rem !important; }
  .nr-user-bubble { max-width: 92%; }
}
</style>
"""


# ─────────────────────────────────────────────────────────────────────────────
# HTML COMPONENT BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def build_action_bar_html(content: str) -> str:
    """Self-contained interactive TTS + Copy toolbar for components.html iframe."""
    payload = json.dumps(content)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 2px 0;
    overflow: hidden;
  }}
  .btn {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 30px;
    padding: 0 11px;
    border-radius: 8px;
    border: 1px solid rgba(255, 255, 255, 0.09);
    background: rgba(15, 19, 28, 0.85);
    color: #94A3B8;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.18s cubic-bezier(0.16, 1, 0.3, 1);
  }}
  .btn:hover {{
    color: #F1F5F9;
    border-color: rgba(129, 140, 248, 0.55);
    background: rgba(99, 102, 241, 0.16);
  }}
  .btn.active {{
    color: #2DD4BF;
    border-color: rgba(45, 212, 191, 0.5);
    background: rgba(45, 212, 191, 0.12);
  }}
  .bars {{
    display: none;
    align-items: flex-end;
    gap: 2px;
    height: 11px;
  }}
  .btn.active .bars {{ display: inline-flex; }}
  .bars span {{
    width: 2px;
    background: #2DD4BF;
    border-radius: 2px;
    animation: eq 0.9s infinite ease-in-out;
  }}
  .bars span:nth-child(1) {{ height: 5px; animation-delay: 0s; }}
  .bars span:nth-child(2) {{ height: 11px; animation-delay: 0.18s; }}
  .bars span:nth-child(3) {{ height: 7px; animation-delay: 0.36s; }}
  @keyframes eq {{
    0%, 100% {{ transform: scaleY(0.4); }}
    50% {{ transform: scaleY(1); }}
  }}
</style>
</head>
<body>
  <button class="btn" id="ttsBtn" type="button" title="Read response aloud">
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>
      <path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>
    </svg>
    <span id="ttsLbl">Listen</span>
    <span class="bars"><span></span><span></span><span></span></span>
  </button>

  <button class="btn" id="copyBtn" type="button" title="Copy markdown to clipboard">
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
    </svg>
    <span id="copyLbl">Copy Markdown</span>
  </button>

  <script>
    const rawText = {payload};
    const ttsBtn = document.getElementById('ttsBtn');
    const ttsLbl = document.getElementById('ttsLbl');
    const copyBtn = document.getElementById('copyBtn');
    const copyLbl = document.getElementById('copyLbl');

    ttsBtn.addEventListener('click', () => {{
      if (!('speechSynthesis' in window)) {{
        ttsLbl.textContent = 'TTS Unsupported';
        return;
      }}
      if (window.speechSynthesis.speaking) {{
        window.speechSynthesis.cancel();
        ttsBtn.classList.remove('active');
        ttsLbl.textContent = 'Listen';
        return;
      }}
      const clean = rawText
        .replace(/```[\\s\\S]*?```/g, ' code block ')
        .replace(/[#*_`~>]/g, '')
        .replace(/\\s+/g, ' ')
        .trim();
      const utt = new SpeechSynthesisUtterance(clean);
      utt.rate = 1.02;
      utt.onend = () => {{
        ttsBtn.classList.remove('active');
        ttsLbl.textContent = 'Listen';
      }};
      utt.onerror = () => {{
        ttsBtn.classList.remove('active');
        ttsLbl.textContent = 'Listen';
      }};
      window.speechSynthesis.speak(utt);
      ttsBtn.classList.add('active');
      ttsLbl.textContent = 'Stop';
    }});

    copyBtn.addEventListener('click', async () => {{
      try {{
        await navigator.clipboard.writeText(rawText);
        copyBtn.classList.add('active');
        copyLbl.textContent = 'Copied';
        setTimeout(() => {{
          copyBtn.classList.remove('active');
          copyLbl.textContent = 'Copy Markdown';
        }}, 1800);
      }} catch (e) {{
        const ta = document.createElement('textarea');
        ta.value = rawText;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
        copyBtn.classList.add('active');
        copyLbl.textContent = 'Copied';
        setTimeout(() => {{
          copyBtn.classList.remove('active');
          copyLbl.textContent = 'Copy Markdown';
        }}, 1800);
      }}
    }});
  </script>
</body>
</html>"""


def build_langgraph_svg(source_mode: str, last_source_type: Optional[str] = None) -> str:
    """Render a self-contained interactive HTML+SVG LangGraph topology diagram."""
    is_summary = last_source_type == "summary"
    is_web = source_mode == "web_only" or last_source_type in ("web", "web_no_trusted", "web_no_trusted_config")

    def box_style(active: bool, color: str = "#818CF8") -> tuple[str, str]:
        if active:
            return ("rgba(99,102,241,0.18)" if color == "#818CF8" else "rgba(45,212,191,0.16)", color)
        return ("rgba(15,19,28,0.88)", "rgba(255,255,255,0.16)")

    sum_fill, sum_stroke = box_style(is_summary, "#A78BFA")
    ret_fill, ret_stroke = box_style(not is_summary and source_mode != "web_only", "#2DD4BF")
    web_fill, web_stroke = box_style(is_web or source_mode == "hybrid", "#10B981")
    gen_fill, gen_stroke = box_style(not is_summary, "#818CF8")

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F1F5F9;
    overflow: hidden;
  }}
  .wrap {{
    background: rgba(15, 19, 28, 0.84);
    border: 1px solid rgba(255, 255, 255, 0.085);
    border-radius: 16px;
    padding: 16px 20px;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  }}
  .head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 12px;
    gap: 10px;
  }}
  .title {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    font-weight: 700;
    color: #F1F5F9;
  }}
  .policy {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #94A3B8;
  }}
  .policy b {{ color: #2DD4BF; }}
  svg.graph {{ display: block; width: 100%; height: 224px; }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="head">
      <div class="title">
        <span style="color:#818CF8; display:inline-flex;">{svg_icon("git_branch", 15)}</span>
        LangGraph Execution Topology
      </div>
      <div class="policy">Active policy: <b>{html.escape(source_mode.upper())}</b></div>
    </div>
    <svg class="graph" viewBox="0 0 820 220" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="rgba(148,163,184,0.7)" />
        </marker>
      </defs>
      <path d="M 122 110 L 184 110" stroke="rgba(148,163,184,0.48)" stroke-width="1.8" marker-end="url(#arr)"/>
      <path d="M 294 96 C 330 96, 330 48, 372 48" fill="none" stroke="{sum_stroke}" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arr)"/>
      <path d="M 294 122 C 330 122, 330 162, 372 162" fill="none" stroke="{ret_stroke}" stroke-width="1.8" marker-end="url(#arr)"/>
      <path d="M 508 48 L 690 48 L 690 92" fill="none" stroke="{sum_stroke}" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arr)"/>
      <path d="M 508 162 L 560 162" stroke="{web_stroke}" stroke-width="1.8" marker-end="url(#arr)"/>
      <path d="M 440 136 C 440 102, 570 102, 642 112" fill="none" stroke="{gen_stroke}" stroke-width="1.6" marker-end="url(#arr)"/>
      <path d="M 692 162 L 722 162 L 722 146" fill="none" stroke="{web_stroke}" stroke-width="1.8" marker-end="url(#arr)"/>

      <rect x="18" y="88" width="104" height="44" rx="10" fill="rgba(99,102,241,0.14)" stroke="#818CF8" stroke-width="1.5"/>
      <text x="70" y="108" text-anchor="middle" fill="#F1F5F9" font-size="11" font-weight="700">START</text>
      <text x="70" y="123" text-anchor="middle" fill="#94A3B8" font-size="9" font-family="JetBrains Mono, monospace">User Query</text>

      <rect x="186" y="84" width="108" height="52" rx="10" fill="rgba(15,19,28,0.9)" stroke="rgba(129,140,248,0.5)" stroke-width="1.5"/>
      <text x="240" y="106" text-anchor="middle" fill="#F1F5F9" font-size="11" font-weight="700">Intent Router</text>
      <text x="240" y="122" text-anchor="middle" fill="#818CF8" font-size="9" font-family="JetBrains Mono, monospace">route_from_start</text>

      <rect x="374" y="22" width="134" height="52" rx="10" fill="{sum_fill}" stroke="{sum_stroke}" stroke-width="1.6"/>
      <text x="441" y="44" text-anchor="middle" fill="#F1F5F9" font-size="11" font-weight="700">summarize_node</text>
      <text x="441" y="60" text-anchor="middle" fill="#A78BFA" font-size="9" font-family="JetBrains Mono, monospace">Single-Pass / MapReduce</text>

      <rect x="374" y="136" width="134" height="52" rx="10" fill="{ret_fill}" stroke="{ret_stroke}" stroke-width="1.6"/>
      <text x="441" y="158" text-anchor="middle" fill="#F1F5F9" font-size="11" font-weight="700">retrieve_node</text>
      <text x="441" y="174" text-anchor="middle" fill="#2DD4BF" font-size="9" font-family="JetBrains Mono, monospace">Chroma Top-K + Filter</text>

      <rect x="562" y="136" width="130" height="52" rx="10" fill="{web_fill}" stroke="{web_stroke}" stroke-width="1.6"/>
      <text x="627" y="158" text-anchor="middle" fill="#F1F5F9" font-size="11" font-weight="700">web_search_node</text>
      <text x="627" y="174" text-anchor="middle" fill="#10B981" font-size="9" font-family="JetBrains Mono, monospace">Tavily + Trust Policy</text>

      <rect x="644" y="94" width="156" height="50" rx="10" fill="{gen_fill}" stroke="{gen_stroke}" stroke-width="1.6"/>
      <text x="722" y="115" text-anchor="middle" fill="#F1F5F9" font-size="11" font-weight="700">generate_node → END</text>
      <text x="722" y="131" text-anchor="middle" fill="#94A3B8" font-size="9" font-family="JetBrains Mono, monospace">Groq Fallback Chain</text>
    </svg>
  </div>
</body>
</html>"""


def _clean_pdf_glyphs(text: str) -> str:
    """Replace all Unicode Private Use Area PDF bullet glyphs with clean bullets."""
    return re.sub(r"[\ue000-\uf8ff]+", "•", text)


def render_evidence_cards_html(source_details: List[dict]) -> str:
    """Render structured evidence cards for the citation drawer."""
    blocks = []
    for item in source_details:
        kind = item.get("kind", "rag")
        label = html.escape(str(item.get("label", "Source")))
        snippet = html.escape(_clean_pdf_glyphs(str(item.get("snippet", "")).strip()))
        score = item.get("score")
        if isinstance(score, (int, float)):
            score_badge = f'<span class="nr-evidence-score">relevance {score:+.3f}</span>'
        else:
            score_badge = ""
        cls = "web" if kind == "web" else "rag"
        blocks.append(
            f'<div class="nr-evidence-card {cls}">'
            f'<div class="nr-evidence-head">'
            f'<span class="nr-evidence-title">{label}</span>'
            f'{score_badge}'
            f'</div>'
            f'<div class="nr-evidence-snippet">{snippet}</div>'
            f'</div>'
        )
    return "".join(blocks)
