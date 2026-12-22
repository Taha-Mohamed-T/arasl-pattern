"""One palette for the whole dashboard.

The Streamlit theme (`.streamlit/config.toml`), the page CSS, every matplotlib figure and
the confusion-matrix colormap all read from this file, so the tabs look like one app
instead of seven.

Palette: deep teal (primary), muted amber (accent), sage (secondary) and a warm grey
(neutral) on a warm off-white surface. Calm, low chroma, readable at projector size.
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PALETTE = {
    "ink": "#1F2A37",
    "muted": "#5B6773",
    "primary": "#2F5D62",
    "primary_soft": "#7FA6A4",
    "accent": "#C08552",
    "accent_soft": "#E3C4A8",
    "neutral": "#8D99AE",
    "good": "#3F7D5C",
    "bad": "#A9583F",
    "surface": "#FBFBF9",
    "surface_alt": "#EDF1EC",
    "border": "#D9DFD6",
}

# Order used for every multi-series chart: primary metric first, then accent, then sage.
SERIES = [PALETTE["primary"], PALETTE["accent"], PALETTE["primary_soft"], PALETTE["neutral"]]

# Single sequential scale for matrices and heat maps (light surface -> deep teal).
CMAP = LinearSegmentedColormap.from_list(
    "arasl_teal",
    ["#FBFBF9", "#DCE7E3", "#A8C3BE", "#6F9793", "#2F5D62", "#1B3A3E"],
)


def setup_matplotlib():
    """Apply the shared figure style once, at import of the app."""
    plt.rcParams.update({
        "figure.facecolor": PALETTE["surface"],
        "axes.facecolor": PALETTE["surface"],
        "savefig.facecolor": PALETTE["surface"],
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": PALETTE["ink"],
        "axes.labelsize": 9.5,
        "axes.labelcolor": PALETTE["muted"],
        "axes.edgecolor": PALETTE["border"],
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": PALETTE["border"],
        "grid.linewidth": 0.7,
        "grid.alpha": 0.85,
        "axes.axisbelow": True,
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def bar_colors(n):
    """Colours for n bars, cycling the series order."""
    return [SERIES[i % len(SERIES)] for i in range(n)]


CSS = """
<style>
  .block-container {padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1180px;}
  h1 {color: #1F2A37; font-weight: 700; letter-spacing: -0.01em; margin-bottom: .1rem;}
  h2, h3 {color: #1F2A37; font-weight: 600; letter-spacing: -0.01em;}
  h3 {margin-top: .6rem;}
  [data-testid="stCaptionContainer"] p {color: #5B6773; font-size: 0.83rem; line-height: 1.45;}
  [data-testid="stSidebar"] {background: #EDF1EC; border-right: 1px solid #D9DFD6;}
  [data-testid="stSidebar"] h3 {font-size: 0.95rem;}
  .stTabs [data-baseweb="tab-list"] {gap: .25rem; border-bottom: 1px solid #D9DFD6;}
  .stTabs [data-baseweb="tab"] {height: 2.6rem; padding: 0 .85rem; color: #5B6773;}
  .stTabs [aria-selected="true"] {color: #2F5D62; font-weight: 600;}
  .stTabs [data-baseweb="tab-highlight"] {background-color: #2F5D62;}
  hr {border-color: #D9DFD6;}
  [data-testid="stMetricValue"] {color: #2F5D62;}
  code {color: #1B3A3E;}
</style>
"""


def inject_css():
    """Page-level styling that the theme config cannot express (tab highlight, spacing)."""
    import streamlit as st
    st.markdown(CSS, unsafe_allow_html=True)
