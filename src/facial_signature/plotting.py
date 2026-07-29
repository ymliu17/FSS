"""Shared figure style for the manuscript figures (Figure 2 and Figure 3).
Unifies font (Calibri via its metric-compatible open twin Carlito), size, and the
two-cohort colour theme so every panel reads as one system.
  BREATHE (internal) -> #517177 ;  PSOPT (external) -> #CBCEC1
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

def _register_fonts() -> str:
    """Register any bundled/configured font files and return the family to use.

    The font directory comes from ``figures.font_dir`` in config/analysis_config.yaml
    (optional). If no Carlito font is found, matplotlib's default sans-serif is used
    and figures still render -- only the typeface differs from the published ones.
    """
    family = "Carlito"
    try:
        from facial_signature.config import analysis_settings, repo_root
        cfg = analysis_settings().get("figures", {}) or {}
        candidates = []
        if cfg.get("font_dir"):
            d = Path(str(cfg["font_dir"])).expanduser()
            candidates.append(d if d.is_absolute() else repo_root() / d)
        candidates.append(repo_root() / "config" / "fonts")
        for d in candidates:
            if d.is_dir():
                for f in sorted(d.glob("*.ttf")):
                    try:
                        fm.fontManager.addfont(str(f))
                    except Exception:
                        pass
    except Exception:
        pass
    available = {f.name for f in fm.fontManager.ttflist}
    if family not in available:
        family = "DejaVu Sans"
    return family


_FONT_FAMILY = _register_fonts()

# Calibri is proprietary and not installable here; Carlito is metric-compatible
# (identical widths, near-identical glyphs) and is the standard Calibri substitute.
plt.rcParams.update({
    "font.family": _FONT_FAMILY,
    "font.size": 16,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# ---- two-cohort theme ----
TEAL = "#517177"      # BREATHE / internal (primary)
TEAL_T = "#93a8ac"    # BREATHE light tint (secondary within-BREATHE series)
SAGE = "#CBCEC1"      # PSOPT / external (primary)
SAGE_DK = "#7e8a72"   # PSOPT darker (2nd series / line visibility)
GRAY = "#9e9e9e"      # neutral comparator / reference series
GRAY_L = "#d7d7d7"    # light neutral (histogram bars, CI bands)
INK = "#333333"       # text / axis ink
