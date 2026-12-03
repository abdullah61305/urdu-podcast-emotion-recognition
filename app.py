import os
import re
import time
import unicodedata
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

st.set_page_config(page_title="Urdu podcast emotions", page_icon="🎙️", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))

COLOURS = {"neutral": "#85868b", "anger": "#f2786b", "happy": "#f3c969", "sad": "#5fb2f2",
           "hopeful": "#7fd8a6", "sarcastic": "#f49d70", "contempt": "#b39cf0", "excited": "#f28ab8",
           "surprise": "#7fe0e8", "sympathetic": "#a9dcff", "disgust": "#c4f26a", "fear": "#d77ad6"}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito+Sans:wght@400;500;600;700&display=swap');

html, body, .stApp, .stApp p, .stApp label, .stApp input, .typing, .chip, .hint, .title, .sub, .pill span, .kicker, .section {
    font-family: "Avenir Next", "Avenir", "Nunito Sans", ui-sans-serif, system-ui, sans-serif;
}
.stApp {
    background:
        radial-gradient(620px 420px at 14% 22%, rgba(38,98,128,0.30), transparent 70%),
        radial-gradient(560px 380px at 86% 78%, rgba(88,52,120,0.24), transparent 70%),
        #08080a;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3.5rem; max-width: 1100px; }

.title { font-size: 2.5rem; font-weight: 700; letter-spacing: -0.025em; line-height: 1.1; color: #f5f5f6; text-align: center; }
.title em { font-style: normal; background: linear-gradient(160deg, #e8f6ff, #a9dcff 48%, #5fb2f2);
            -webkit-background-clip: text; background-clip: text; color: transparent; }
.sub { color: #a3a3ab; font-size: 1.02rem; text-align: center; margin: 0.5rem 0 2rem 0; }

.st-key-composer, [data-testid="stProgress"] { max-width: 720px; width: 100%; margin-left: auto !important; margin-right: auto !important; }
.landing { height: 17vh; }
.center { text-align: center; }
.st-key-composer {
    background: rgba(32,32,36,0.62); border-radius: 26px; padding: 22px 22px 16px 24px;
    backdrop-filter: blur(26px) saturate(150%); -webkit-backdrop-filter: blur(26px) saturate(150%);
    box-shadow: inset 0 0 0 1px rgba(214,228,255,0.13), inset 0 1px 0 rgba(255,255,255,0.08), 0 24px 70px rgba(0,0,0,0.5);
    border: none !important;
}
.typing { color: #85868b; font-size: 16px; line-height: 1.55; white-space: nowrap; overflow: hidden; }
.typing i { display: inline-block; width: 2px; height: 1.05em; margin-left: 2px; vertical-align: -2px;
            background: #a9dcff; animation: blink 1s steps(1) infinite; }
@keyframes blink { 50% { opacity: 0; } }

[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,0.03); border: 1px dashed rgba(214,228,255,0.16);
    border-radius: 16px; transition: border-color .25s, box-shadow .25s;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: rgba(169,220,255,0.55); box-shadow: 0 0 0 6px rgba(255,255,255,0.035); }
[data-testid="stFileUploaderDropzone"] button {
    border-radius: 10px; border: none; color: #fff;
    background: linear-gradient(180deg, rgba(255,255,255,0.16), rgba(255,255,255,0.08));
    box-shadow: inset 0 0 0 1px rgba(255,255,255,0.2);
}

.chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.chip { display: inline-flex; align-items: center; gap: 7px; height: 32px; padding: 0 11px;
        border-radius: 10px; font-size: 12.5px; font-weight: 500; color: #9d9da4;
        background: linear-gradient(180deg, rgba(255,255,255,0.085), rgba(255,255,255,0.04));
        box-shadow: inset 0 0 0 1px rgba(255,255,255,0.06); }
.chip.on { color: #fff; background: linear-gradient(180deg, rgba(255,255,255,0.16), rgba(255,255,255,0.08));
           box-shadow: inset 0 0 0 1px rgba(255,255,255,0.2); }
.chip b { color: #fff; font-weight: 600; }
.chip .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

.hint { text-align: center; font-size: 12px; color: #a3a3ab; margin: 14px 0 6px 0; }
.hint kbd { font: inherit; font-size: 11px; padding: 1px 6px; border-radius: 5px; color: #e2e2e7;
            background: rgba(20,20,24,0.7); box-shadow: inset 0 0 0 1px rgba(255,255,255,0.14); }

.pill { position: relative; overflow: hidden; display: inline-flex; align-items: center;
        padding: 10px 20px; border-radius: 999px; margin: 10px 0 4px 0;
        background: rgba(32,32,36,0.62); box-shadow: inset 0 0 0 1px rgba(214,228,255,0.13);
        backdrop-filter: blur(16px); }
.pill::before { content: ""; position: absolute; inset: -40%; filter: blur(22px); opacity: 0.45;
                background: linear-gradient(90deg, #f49d70, #7fd8a6, #5fb2f2, #d77ad6, #f49d70);
                background-size: 200% 100%; animation: aurora 3.5s linear infinite; }
.pill span { position: relative; font-weight: 600; font-size: 14px; color: transparent;
             background: linear-gradient(90deg, #ffffff 30%, #85868b 50%, #ffffff 70%);
             background-size: 200% 100%; -webkit-background-clip: text; background-clip: text;
             animation: glint 2s linear infinite; }
@keyframes aurora { from { background-position: 0% 0; } to { background-position: 200% 0; } }
@keyframes glint { from { background-position: 200% 0; } to { background-position: -200% 0; } }

[data-testid="stProgress"] [role="progressbar"] > div { height: 4px; border-radius: 4px; background: rgba(255,255,255,0.08); }
[data-testid="stProgress"] [role="progressbar"] > div > div > div { background: linear-gradient(90deg, #5fb2f2, #e8f6ff); }

.card { background: rgba(32,32,36,0.62); border-radius: 22px; padding: 16px 18px; margin-top: 18px;
        backdrop-filter: blur(26px); box-shadow: inset 0 0 0 1px rgba(214,228,255,0.13), 0 24px 70px rgba(0,0,0,0.45); }
.kicker { font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #a9dcff; margin-bottom: 10px; }

.section { font-size: 1.1rem; font-weight: 650; letter-spacing: -0.01em; margin: 2rem 0 0.7rem 0; color: #f5f5f6; }

[data-testid="stDownloadButton"] button {
    border-radius: 11px; height: 40px; padding: 0 18px; border: none; font-weight: 600; color: #06233a;
    background: linear-gradient(160deg, #e8f6ff, #a9dcff 48%, #5fb2f2);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.55), 0 4px 16px rgba(95,178,242,0.42);
    animation: ready 2.4s ease-in-out infinite; transition: transform .3s;
}
[data-testid="stDownloadButton"] button p { color: #06233a; font-weight: 600; }
[data-testid="stDownloadButton"] button:hover { transform: scale(1.04); color: #06233a; }
@keyframes ready { 50% { box-shadow: inset 0 1px 0 rgba(255,255,255,0.55), 0 4px 26px rgba(95,178,242,0.42), 0 0 0 6px rgba(255,255,255,0.04); } }

[data-testid="stDataFrame"] { border-radius: 18px; overflow: hidden; box-shadow: inset 0 0 0 1px rgba(214,228,255,0.13); }
[data-testid="stImage"], [data-testid="stPyplot"] img { border-radius: 18px; }
[data-testid="stAlert"] { border-radius: 16px; }
</style>
""", unsafe_allow_html=True)


# same text cleaning as in the notebook
def fix_text(s):
    s = unicodedata.normalize("NFC", s).replace("ي", "ی").replace("ك", "ک")
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"((?:\S+\s+){0,3}?\S+)(?:\s+\1){5,}", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


class Net(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n))

    def forward(self, x):
        return self.layers(x)


# loads only once, then streamlit keeps it in memory
@st.cache_resource(show_spinner=False)
def load():
    pack = torch.load(os.path.join(HERE, "emotion_model.pt"), map_location="cpu")
    tok = AutoTokenizer.from_pretrained(pack["encoder"])
    enc = AutoModel.from_pretrained(pack["encoder"]).eval()
    net = Net(pack["net"]["layers.0.weight"].shape[1], len(pack["emotions"]))
    net.load_state_dict(pack["net"])
    net.eval()
    return pack, tok, enc, net


def embed(texts, pack, tok, enc, bar, pill):
    out = []
    for i in range(0, len(texts), 16):
        batch = tok(texts[i:i + 16], padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            h = enc(**batch).last_hidden_state
        if pack["pooling"] == "mean":
            m = batch["attention_mask"].unsqueeze(2).float()
            v = (h * m).sum(1) / m.sum(1)
        else:
            v = h[:, 0]
        out.append(F.normalize(v, dim=1))
        done = min(i + 16, len(texts))
        bar.progress(done / len(texts))
        pill.markdown(f'<div class="center"><div class="pill"><span>Listening to clip {done} of {len(texts)}…</span></div></div>', unsafe_allow_html=True)
    return torch.cat(out)


def dark(fig, ax):
    fig.patch.set_facecolor("#141418")
    ax.set_facecolor("#141418")
    for side in ax.spines.values():
        side.set_color("#2a2a30")
    ax.tick_params(colors="#a3a3ab")
    ax.xaxis.label.set_color("#a3a3ab")
    ax.yaxis.label.set_color("#a3a3ab")
    ax.grid(color="#222228", linewidth=0.7)
    ax.set_axisbelow(True)


if st.session_state.get("csv") is None:
    st.markdown('<div class="landing"></div>', unsafe_allow_html=True)
st.markdown('<div class="title">How does this podcast <em>feel</em>?</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Drop in one Urdu episode and follow its emotions, clip by clip.</div>', unsafe_allow_html=True)

with st.container(key="composer"):
    st.markdown('<div class="typing">An episode CSV with start times and Urdu transcripts…<i></i></div>', unsafe_allow_html=True)
    up = st.file_uploader("episode csv", type="csv", label_visibility="collapsed", key="csv")
    st.markdown('<div class="chips"><span class="chip on">🎙️ Emotion per clip</span><span class="chip">📈 5 minute trend</span>'
                '<span class="chip">⏱️ Timeline</span><span class="chip">⚡ e5-base + MLP · CPU</span></div>', unsafe_allow_html=True)
st.markdown('<div class="hint">needs <kbd>start_s</kbd> + <kbd>transcript</kbd> columns · 12 emotions</div>', unsafe_allow_html=True)

if up is None:
    st.stop()

try:
    ep = pd.read_csv(up, encoding="utf-8-sig", keep_default_na=False)
except Exception:
    st.error("This file could not be read as a CSV.")
    st.stop()

missing = [c for c in ["start_s", "transcript"] if c not in ep.columns]
if missing:
    st.error("Missing column: " + ", ".join(missing) + ". The file must have both start_s and transcript.")
    st.stop()

ep["start_s"] = pd.to_numeric(ep["start_s"], errors="coerce")
if ep["start_s"].isna().any():
    st.error("Some start_s values are empty or not numbers.")
    st.stop()

ep = ep.sort_values("start_s").reset_index(drop=True)
ep["text"] = ep["transcript"].astype(str).apply(fix_text)
has = ep["text"] != ""
if not has.any():
    st.error("All transcripts are empty.")
    st.stop()

pill = st.empty()
pill.markdown('<div class="center"><div class="pill"><span>Warming up the model…</span></div></div>', unsafe_allow_html=True)
pack, tok, enc, net = load()
names = pack["emotions"]

start = time.time()
bar = st.progress(0.0)
vec = embed([pack["prefix"] + t for t in ep.loc[has, "text"]], pack, tok, enc, bar, pill)
with torch.no_grad():
    probs = torch.softmax(net(vec), 1).numpy()
bar.empty()
pill.empty()

ep["emotion"] = "no text"
ep.loc[has, "emotion"] = [names[i] for i in probs.argmax(1)]
ep.loc[has, "confidence"] = probs.max(1).round(2)
ep["minute"] = (ep["start_s"] / 60).round(1)
lab = ep[has].copy()
lab["bin"] = (lab["start_s"] // 300).astype(int) * 5

# summary card
emotional = lab[lab["emotion"] != "neutral"]
top = emotional["emotion"].value_counts().index[0] if len(emotional) else "none"
st.markdown(
    f'<div class="card"><div class="kicker">✓ Episode ready</div><div class="chips">'
    f'<span class="chip"><b>{len(ep)}</b> clips</span>'
    f'<span class="chip"><b>{ep["start_s"].max() / 60:.0f}</b> minutes</span>'
    f'<span class="chip"><b>{(lab["emotion"] != "neutral").mean() * 100:.0f}%</b> not neutral</span>'
    f'<span class="chip on"><span class="dot" style="background:{COLOURS.get(top, "#85868b")}"></span>most common emotion <b>{top}</b></span>'
    f'<span class="chip">done in <b>{time.time() - start:.0f}s</b></span>'
    f'</div></div>', unsafe_allow_html=True)

# table + download
st.markdown('<div class="section">Prediction for every clip</div>', unsafe_allow_html=True)
table = ep[["start_s", "minute", "transcript", "emotion", "confidence"]]
st.dataframe(table, use_container_width=True, height=360, hide_index=True,
             column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f"),
                            "transcript": st.column_config.TextColumn("transcript", width="large")})
st.download_button("Download predictions  ↓", table.to_csv(index=False).encode("utf-8-sig"),
                   "emotion_predictions.csv", "text/csv", on_click="ignore")

left, right = st.columns(2)

# share of each emotion in every 5 minutes
with left:
    st.markdown('<div class="section">Emotion trend · 5 minute bins</div>', unsafe_allow_html=True)
    share = pd.crosstab(lab["bin"], lab["emotion"], normalize="index")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    dark(fig, ax)
    for e in names:
        if e in share:
            ax.plot(share.index, share[e], marker="o", markersize=4, linewidth=2, color=COLOURS[e], label=e)
    ax.set_xlabel("minute of the episode")
    ax.set_ylabel("share of clips")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=3, frameon=False, labelcolor="#d4d4d8")
    st.pyplot(fig)

# one dot per clip
with right:
    st.markdown('<div class="section">Emotion timeline · one dot per clip</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    dark(fig, ax)
    y = [names.index(e) for e in lab["emotion"]]
    ax.plot(lab["start_s"] / 60, y, color="#2c2c34", linewidth=0.8, zorder=1)
    ax.scatter(lab["start_s"] / 60, y, c=[COLOURS[e] for e in lab["emotion"]], s=26, zorder=2,
               edgecolors="#141418", linewidths=0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("minute of the episode")
    st.pyplot(fig)

st.markdown('<div class="hint">' + pack["encoder"] + ' · ' + pack["pooling"] + ' pooling · MLP with focal loss + class-balanced sampler, trained on human labels</div>', unsafe_allow_html=True)
