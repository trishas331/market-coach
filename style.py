"""Look and feel: fonts, colors, chart theme, and the calm-market hero."""

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ------------------------------- palette --------------------------------------
INK = "#1C2536"      # main text
MUTED = "#5B6577"    # secondary text
MIST = "#F2F4F7"     # page background
LINE = "#DDE2EA"     # borders, grid
BLUE = "#2563A6"     # primary / series 1 (validated pair with OCHRE)
OCHRE = "#B8742A"    # series 2 / coaching accent
NOTE_BG = "#FBF1DC"  # coaching note background
GAIN = "#2E7D5B"     # gains (always shown with a + sign)
LOSS = "#B4382F"     # losses (always shown with a − sign)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Young+Serif&display=swap');

html, body, .stApp, .stMarkdown, button, input, textarea, select,
[data-testid="stWidgetLabel"], [data-testid="stMetricLabel"] {{
    font-family: 'Atkinson Hyperlegible', system-ui, sans-serif;
}}
.stApp {{ background: {MIST}; color: {INK}; }}
.block-container {{ max-width: 1120px; padding-top: 2.2rem; padding-bottom: 4rem; }}
header[data-testid="stHeader"] {{ background: transparent; }}

h1, h2, h3, .hero-line, .wordmark {{
    font-family: 'Young Serif', Georgia, serif !important;
    font-weight: 400 !important;
    color: {INK};
    letter-spacing: -0.01em;
}}
h2 {{ font-size: 1.75rem !important; }}
h3 {{ font-size: 1.3rem !important; }}
p, li {{ line-height: 1.6; max-width: 72ch; }}

/* Hero: the one memorable element */
[data-testid="stMarkdownContainer"] .wordmark {{ font-size: 1.05rem; color: {MUTED}; margin-bottom: 1.4rem; }}
[data-testid="stMarkdownContainer"] p.hero-line {{
    font-size: clamp(1.9rem, 4.2vw, 2.9rem);
    line-height: 1.12;
    max-width: 24ch;
    margin: 0 0 .6rem 0;
}}
[data-testid="stMarkdownContainer"] p.hero-sub {{ color: {MUTED}; font-size: 1.05rem; max-width: 60ch; margin-bottom: .4rem; }}
[data-testid="stMarkdownContainer"] p.hero-figures {{ color: {MUTED}; font-size: .95rem; margin-bottom: 1.6rem; }}
.hero-figures b {{ color: {INK}; font-weight: 700; }}
.hero-calm p.hero-line {{ color: {INK}; }}
.hero-alert p.hero-line {{ color: {OCHRE}; }}

/* Tabs: quiet underline */
[data-baseweb="tab-list"] {{ gap: 1.4rem; border-bottom: 1px solid {LINE}; }}
[data-baseweb="tab"] {{ padding: .6rem 0; font-size: 1rem; color: {MUTED}; background: transparent; }}
[data-baseweb="tab"][aria-selected="true"] {{ color: {INK}; font-weight: 700; }}
[data-baseweb="tab-highlight"] {{ background-color: {BLUE}; height: 2px; }}

/* Metrics: figures in the serif, no shadows */
[data-testid="stMetric"] {{
    background: #fff; border: 1px solid {LINE}; border-radius: 10px; padding: .9rem 1.1rem;
}}
[data-testid="stMetricLabel"] {{ color: {MUTED}; font-size: .9rem; }}
[data-testid="stMetricValue"] {{ font-family: 'Young Serif', Georgia, serif; font-size: 1.8rem; color: {INK}; }}

/* Lessons */
[data-testid="stExpander"] details {{ background: #fff; border: 1px solid {LINE}; border-radius: 10px; }}
[data-testid="stExpander"] summary p {{ font-size: 1.05rem; font-weight: 700; }}

/* Coaching notes */
.coach-note {{
    background: {NOTE_BG}; border-left: 3px solid {OCHRE}; border-radius: 6px;
    padding: .8rem 1rem; margin: .6rem 0 1rem; color: {INK}; max-width: 72ch;
}}

[data-testid="stSidebar"] {{ background: #fff; border-right: 1px solid {LINE}; }}
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {{
    border-radius: 8px; font-weight: 700;
}}
:focus-visible {{ outline: 2px solid {BLUE} !important; outline-offset: 2px; }}
.fine-print {{ color: {MUTED}; font-size: .85rem; max-width: 80ch; }}
@media (max-width: 640px) {{
    .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
    [data-baseweb="tab-list"] {{ gap: .9rem; overflow-x: auto; }}
}}
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)
    pio.templates["coach"] = go.layout.Template(layout=dict(
        font=dict(family="Atkinson Hyperlegible, system-ui, sans-serif", color=INK, size=13),
        title=dict(font=dict(family="Young Serif, Georgia, serif", size=17, color=INK), x=0),
        colorway=[BLUE, OCHRE],
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fff",
        xaxis=dict(gridcolor="#EEF1F5", linecolor=LINE, zeroline=False, ticks=""),
        yaxis=dict(gridcolor="#EEF1F5", linecolor=LINE, zeroline=False, ticks=""),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#fff", bordercolor=LINE, font=dict(color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, title_text=""),
        margin=dict(l=8, r=8, t=64, b=8),
    ))
    pio.templates.default = "plotly_white+coach"


def note(text):
    """A coaching note, set apart in the accent color."""
    st.markdown(f'<div class="coach-note">{text}</div>', unsafe_allow_html=True)


def signed(pct, digits=1):
    """Percent with an explicit +/− so gains and losses never rely on color alone."""
    sign = "+" if pct >= 0 else "−"
    return f"{sign}{abs(pct):.{digits}f}%"


def hero(closes, app_name, bench="VTI"):
    """One sentence that tells you how to feel about the market today."""
    st.markdown(f'<div class="wordmark">{app_name}</div>', unsafe_allow_html=True)
    s = None
    if closes is not None and bench in getattr(closes, "columns", []):
        s = closes[bench].dropna()
    if s is None or len(s) < 2:
        line, sub, figs, mood = ("Learn first, invest second.",
                                 "Live prices aren't loading right now. The lessons and checklist still work.",
                                 "", "calm")
    else:
        day = (s.iloc[-1] / s.iloc[-2] - 1) * 100
        dd = (s.iloc[-1] / s.max() - 1) * 100
        figs = (f"The whole US market moved <b>{signed(day)}</b> today and is "
                f"<b>{abs(dd):.0f}%</b> below its 1-year high.")
        if dd <= -20:
            line, mood = f"The market is {abs(dd):.0f}% below its high. This is when patience pays.", "alert"
            sub = ("Drops this big have happened many times, and the market has always eventually "
                   "recovered, sometimes after years. Selling now locks in the loss.")
        elif dd <= -10:
            line, mood = f"The market is {abs(dd):.0f}% below its high. Stick to your plan.", "alert"
            sub = "A drop like this happens roughly every year or two. Don't make big moves on a bad day."
        elif day <= -2:
            line, mood = "Rough day. One day doesn't change a long-term plan.", "alert"
            sub = "Short drops are normal. Check your plan, not the price."
        elif day >= 2:
            line, mood = "Big up day. You don't need to chase it.", "calm"
            sub = "Buying because something just jumped is the most common beginner mistake."
        else:
            line, mood = "The market is calm today.", "calm"
            sub = "A good day to learn something, not to make big moves."
    st.markdown(
        f'<div class="hero-{mood}"><p class="hero-line">{line}</p>'
        f'<p class="hero-sub">{sub}</p>'
        + (f'<p class="hero-figures">{figs}</p>' if figs else "") + "</div>",
        unsafe_allow_html=True)
