"""Something Sounds Off: Streamlit client.

    streamlit run client/app.py            (from the repository root, with the server running)

Set the server address with the SSOFF_SERVER environment variable or a Streamlit secret of the same name;
it defaults to http://127.0.0.1:8000.
"""
import hashlib
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api  # noqa: E402
import charts  # noqa: E402
from content import FIX, HEARD, LABEL, ORDER, TERMS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "data" / "examples"
# Optional, local only: the ML project's data/raw folder, so the app can play the real test recordings.
# They are our own voices, so they are not in this repository.
REAL_AUDIO = Path(os.environ["SSOFF_REAL_AUDIO"]) if os.environ.get("SSOFF_REAL_AUDIO") else None

st.set_page_config(page_title="Something Sounds Off", page_icon="🎙️", layout="wide")


def default_server() -> str:
    try:
        return st.secrets["SSOFF_SERVER"]
    except Exception:
        return os.environ.get("SSOFF_SERVER", "https://sounds-off-server-ond7.onrender.com")


@st.cache_data(ttl=600, show_spinner=False)
def get_info(base: str) -> dict:
    return api.model_info(base)


@st.cache_data(ttl=3600, show_spinner="Listening...")
def get_check(base: str, digest: str, filename: str, data: bytes) -> dict:
    """Cached by (server, file contents): checking the same clip twice does not send it twice."""
    return api.check_audio(base, filename, data)


def pct(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def describe(text: str) -> None:
    st.caption(f"**Chart description:** {text}")


def terms(*keys: str) -> None:
    """A closed box of plain-language meanings, so the page stays short for readers who already know them."""
    with st.expander("What do these words mean?", icon="📖"):
        for k in keys:
            name, meaning = TERMS[k]
            st.markdown(f"**{name}.** {meaning}")


# --- sidebar ---------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Something Sounds Off")
    st.caption("A defect checker for voice recordings.")
    base = st.text_input("Model server", default_server()).rstrip("/")
    try:
        info = get_info(base)
        st.success(f"Server is up. Model: {info['version']}", icon="✅")
    except api.ServerError as e:
        info = None
        st.error(str(e))
    st.caption("The server does the listening; this page only shows what it sends back.")

if info is None:
    st.title("Something Sounds Off")
    st.warning("The app needs its model server. Start it (see the README), or check the address in the sidebar.")
    st.stop()

m = info["metrics"]


TABS = {"check": "🎧 Check a recording", "how": "📊 How well it works", "fail": "⚠️ Where it fails",
        "about": "ℹ️ About"}


def go(tab: str) -> None:
    st.session_state["tab"] = TABS[tab]
    st.session_state["scroll_top"] = True


def link(label: str, tab: str, icon: str) -> None:
    """A text link that opens another tab (the professor's mid-term note: let a number lead to the view behind it)."""
    st.button(f"{label} →", icon=icon, type="tertiary", on_click=go, args=(tab,), key=f"go-{tab}-{label}")


# ===================================================================================================
def page_check() -> None:
    st.markdown("Record a few seconds, upload a sound file from your phone or computer, or try an example. The app "
                "names the most likely problem (clean, wind, hum, clipping or background noise), shows you what it "
                "heard, and suggests a fix.")
    link("First time here? Read what the app is for and how it works", "about", "ℹ️")

    how = st.radio("Input", ["Upload a file", "Record in the browser", "Try an example"], horizontal=True,
                   label_visibility="collapsed")
    name, data = None, None
    if how == "Upload a file":
        f = st.file_uploader("Any audio file (WAV, MP3, M4A, FLAC, OGG, AAC, WEBM), 1 second to 2 minutes",
                             type=["wav", "mp3", "m4a", "flac", "ogg", "aac", "webm"])
        if f:
            name, data = f.name, f.getvalue()
    elif how == "Record in the browser":
        rec = st.audio_input("Speak for about 5 seconds")
        if rec:
            name, data = "browser_recording.wav", rec.getvalue()
    else:
        options = {}
        if REAL_AUDIO:
            for p in sorted((REAL_AUDIO / "team" / "real_test").glob("*/*")):
                if p.parent.name in LABEL:
                    options[f"Real recording ({LABEL[p.parent.name]}): {p.stem}"] = p
        for p in sorted(EXAMPLES.glob("*.wav")):
            options[f"Synthetic example: {LABEL.get(p.stem.split('_')[-1], p.stem)}"] = p
        pick = st.selectbox("Example", list(options))
        name, data = options[pick].name, options[pick].read_bytes()
    if data:
        st.audio(data)

    if data and st.button("Check this recording", type="primary"):
        st.session_state["result"] = (name, hashlib.sha256(data).hexdigest(), data)
    saved = st.session_state.get("result")
    if not saved:
        return
    if data and saved[1] != hashlib.sha256(data).hexdigest():
        return  # a new clip is loaded but not checked yet
    name, digest, data = saved
    try:
        r = get_check(base, digest, name, data)
    except api.ServerError as e:
        st.error(str(e))
        return

    p, conf, rw = r["prediction"], r["confidence"], r["real_world"]
    st.divider()
    st.caption(f"Result for **{name}**")
    left, right = st.columns([1.05, 1])
    with left:
        trusted = conf >= 0.8 and (rw["label_precision"] is None or rw["label_precision"] >= 0.5)
        st.markdown(f"### {'Most likely' if trusted else 'Possibly'}: **{LABEL[p]}**")
        st.markdown(f"**What it heard:** {HEARD[p]}")
        if trusted:
            st.markdown(f"**What to do:** {FIX[p]}")
        elif p == "clean":
            st.markdown("**What to do:** listen to it first. The model leans towards clean but is not sure.")
        else:
            st.markdown(f"**What to do:** listen to it first. If you hear it too: {FIX[p][0].lower() + FIX[p][1:]}")
        if r["note"]:
            st.warning(r["note"], icon="⚠️")
            link("See real recordings the model got wrong", "fail", "⚠️")
    with right:
        st.markdown("#### How sure is it?")
        c1, c2, c3 = st.columns(3)
        c1.metric("Model says", f"{conf:.0%}")
        c2.metric("Real: same level", pct(rw["band_accuracy"]),
                  help=f"Of our real test recordings where the model was {rw['confidence_band']} confident, "
                       f"this share was labelled correctly (n = {rw['band_n']}).")
        c3.metric(f"Real: '{p}'", pct(rw["label_precision"]),
                  help=f"Of our real test recordings the model called {LABEL[p].lower()}, this share really "
                       f"were (n = {rw['label_n']}).")
        st.caption(f"**Model says:** its own confidence. **Real: same level:** how often answers this confident "
                   f"were right on our {m['real_n']} real recordings. **Real: '{p}':** how often a '{p}' answer was "
                   "right there. The model learned only from synthetic defects, so go by the lower of the two real "
                   "numbers.")
        link("How we measured these numbers", "how", "📊")

    st.markdown("#### How the model split its vote")
    st.markdown("The model gives every kind of problem a probability, and the five add up to 100%. One tall bar means "
                "a clear answer; two bars of similar height mean it could not decide between them.")
    st.altair_chart(charts.probabilities(r["probabilities"]), width="stretch")
    second = sorted(r["probabilities"].items(), key=lambda kv: -kv[1])[1]
    describe(f"Bar chart of the model's probability for each of the five classes. {LABEL[p]} is highest at "
             f"{conf:.0%}; the runner-up is {LABEL[second[0]]} at {second[1]:.0%}.")

    a, b = st.columns(2)
    with a:
        st.markdown("#### What the model listened to")
        st.markdown("The server keeps only the 3 seconds with the most talking and turns them into this picture of "
                    "the sound. You can often spot the problem yourself here.")
        st.altair_chart(charts.spectrogram(r["spectrogram"]), width="stretch")
        describe(f"Spectrogram of the 3 seconds the model analysed (from {r['audio']['analysed_start_s']:.1f} s of a "
                 f"{r['audio']['duration_s']:.1f} s file): time across, pitch up, brighter is louder. Hum shows as "
                 "a straight line at the bottom, wind as a low smear, noise as a haze over everything, clipping "
                 "as extra brightness up high.")
    with b:
        st.markdown("#### Where your clip sits among the clips the model knows")
        st.markdown("Each dot is a clip, placed so that clips that sound alike sit close together. If your clip lands "
                    "inside one colour's cloud, the answer is easy for the model; between clouds or far away, it is "
                    "guessing.")
        st.altair_chart(charts.clip_map(info["map_points"], r["map_xy"], p), width="stretch")
        describe("Scatter plot that squeezes the 38 audio measurements into two axes (PCA). Faint dots are "
                 "synthetic training clips; outlined shapes are real recordings (circle: model right, cross: "
                 "model wrong). The black diamond is your clip. A clip far from every cloud is unlike anything "
                 "the model trained on, so trust the answer less.")
        link("Why real recordings land in the wrong cloud", "fail", "⚠️")
    terms("confidence", "synthetic", "spectrogram", "features", "pca")
    st.caption(f"Model {r['model_version']}, answered in {r['latency_ms']:.0f} ms.")


# ===================================================================================================
def page_how() -> None:
    st.markdown("The model learned from **synthetic** defects: clean speech with wind, hum, clipping or noise added "
                f"by a script. Then we tested it on **{m['real_n']} real phone recordings** it had never heard, each "
                "labelled by two people listening separately. This page shows how it did on each, and whether you can "
                "believe the confidence it reports.")
    rel = info["reliability"]
    top = rel[-1]
    rest = [b for b in rel[:-1] if b["n"]]
    rest_acc = sum(b["accuracy"] * b["n"] for b in rest) / max(1, sum(b["n"] for b in rest))
    best = [LABEL[c] for c, v in info["real_precision"].items() if (v["precision"] or 0) >= 0.9 and v["n"] >= 5]
    st.info(f"**In short:** trust an answer the model gives at {top['name']} confidence "
            f"(right {pct(top['accuracy'])} of the time on real recordings, {top['n']} clips); below that it was "
            f"right only {pct(rest_acc)}. Its most dependable answers are: {', '.join(best) or 'none'}. "
            "Treat any other answer as 'something may be off, listen to it'.", icon="💡")

    st.markdown("#### The scores")
    st.markdown("Each score runs from 0 to 1. The last two numbers are there for comparison: a model that always "
                "gives the most common answer, and the plain share of real clips it got right.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Score on synthetic test clips", f"{m['synthetic_macro_f1']:.2f}", help="Macro-F1, 0 to 1.")
    k2.metric("Score on real recordings", f"{m['real_macro_f1']:.2f}",
              help=f"Macro-F1. 95% interval {m['real_macro_f1_ci95'][0]:.2f} to {m['real_macro_f1_ci95'][1]:.2f}.")
    k3.metric("Always guessing one class", f"{m['majority_baseline_real_macro_f1']:.2f}", help="Majority-class baseline.")
    k4.metric("Real clips right", f"{m['real_accuracy']:.0%}")
    st.caption("Scores are Macro-F1, which averages how well each of the five classes is found, so a rare class "
               f"counts as much as a common one. Real score 95% interval: {m['real_macro_f1_ci95'][0]:.2f} to "
               f"{m['real_macro_f1_ci95'][1]:.2f}.")

    if info.get("gap_table"):
        st.markdown("#### The synthetic-to-real gap, for every model we tried")
        st.markdown("Before settling on one model we tried three kinds, each trained two ways. All of them did well on "
                    "synthetic clips and much worse on real ones, so the gap comes from the training data, not from a "
                    "bad choice of model.")
        st.altair_chart(charts.gap(info["gap_table"]), width="content")
        describe("Bars for three models and two training recipes. Blue is the score on synthetic test clips, orange "
                 "the score on real recordings with a 95% interval. Every orange bar is far below its blue bar.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### What it calls each real recording")
        st.markdown("Read across a row: for recordings that really had that problem, where did the model's answers "
                    "go? Dark squares on the diagonal are good.")
        st.altair_chart(charts.confusion(info["confusion_real"]), width="stretch")
        worst = min(ORDER, key=lambda c: info["real_precision"][c]["recall"] or 0)
        describe("Confusion matrix on the real recordings. Each row is the true defect, each column what the model "
                 f"said; cells show the share of the row (hover for counts). The weakest class is {LABEL[worst]}, found "
                 f"{pct(info['real_precision'][worst]['recall'])} of the time.")
    with c2:
        st.markdown("#### Is its confidence honest?")
        st.markdown("This is where the numbers on the result screen come from. For each level of confidence, how "
                    "often was the model actually right?")
        st.altair_chart(charts.reliability(info["reliability"]), width="stretch")
        describe("Bars show, for each confidence band, how often the model was right on real recordings, with the "
                 "number of clips. The dashed diagonal is where confidence would equal accuracy; bars below it mean "
                 "the model is overconfident.")
    link("Listen to the mistakes behind these numbers", "fail", "⚠️")

    st.markdown("#### Per class, on real recordings")
    st.markdown("'Found' asks how many of the real problems it caught. 'Right when it says so' asks how many of its "
                "answers were true. A low second number means that answer is often a false alarm.")
    st.dataframe(pd.DataFrame([{"Class": LABEL[c], "Real clips": v["support"], "Found (recall)": pct(v["recall"]),
                                "Right when it says so (precision)": pct(v["precision"])}
                               for c, v in info["real_precision"].items()]), hide_index=True, width="stretch")
    st.markdown("#### Which measurements matter")
    st.markdown("The model never hears the sound directly; it sees 38 numbers measured from it. These are the ones it "
                "relies on most when judging real recordings.")
    st.altair_chart(charts.importance(info["importance"]), width="stretch")
    describe(f"Bars for the {len(info['importance'])} audio features whose shuffling hurts the real-world score most "
             f"(permutation importance). The top one is {info['importance'][0]['feature']}.")
    terms("synthetic", "macro_f1", "interval", "confusion", "reliability", "precision", "recall", "importance")
    link("Try it on your own recording", "check", "🎧")


# ===================================================================================================
def page_fail() -> None:
    st.markdown("These are the real recordings the model got wrong, most confident mistakes first. They show where "
                "training on synthetic defects falls short: real wind, hum and noise do not sound exactly like the "
                "versions a script adds, and phones clean up some problems before the model ever hears them.")
    fails = pd.DataFrame(info["failures"])
    if fails.empty:
        st.info("No mistakes recorded.")
    else:
        st.dataframe(fails.assign(true=fails["true"].map(LABEL), predicted=fails["predicted"].map(LABEL),
                                  confidence=fails["confidence"].map(pct))[["id", "true", "predicted", "confidence"]]
                     .rename(columns={"id": "Recording", "true": "Really", "predicted": "Model said",
                                      "confidence": "Confidence"}), hide_index=True, width="stretch")
        st.caption("**Really** is what two people heard when they listened separately. **Model said** and "
                   "**Confidence** are the model's answer. A wrong answer at high confidence is the most misleading "
                   "kind, which is why the result screen also shows how often real answers were right.")
        playable = [f for f in info["failures"] if REAL_AUDIO and (REAL_AUDIO / f.get("file", "")).is_file()]
        if not REAL_AUDIO:
            st.caption("The real recordings are our own voices, so they are not shipped with the app.")
        if playable:
            pick = st.selectbox("Listen to one", [f["id"] for f in playable])
            row = next(f for f in playable if f["id"] == pick)
            st.audio((REAL_AUDIO / row["file"]).read_bytes())
            st.caption(f"Really {LABEL[row['true']]}; the model said {LABEL[row['predicted']]} at {row['confidence']:.0%}.")
    link("See how often each answer is right", "how", "📊")
    st.markdown("#### Limits")
    for line in info["limits"]:
        st.markdown(f"- {line}")
    terms("synthetic", "confidence")
    link("Check your own recording", "check", "🎧")


# ===================================================================================================
def page_about() -> None:
    st.markdown(f"""
**What it is for.** Podcasters, video editors and anyone recording voice run into four common problems. Each needs a
different fix, so knowing *which* one a recording has saves listening time.

**How it works.** This page sends your audio to a model server (FastAPI). The server picks the 3 seconds with the most
talking, measures 38 things about the sound and runs a support vector machine trained on {info['trained_on']}. It
answers with every class's probability, so you can see how sure it is, and the app adds how often answers like it were
right on real recordings.

**How to use it.**
1. On **Check a recording**, upload any sound file, record in the browser, or pick an example.
2. Read the answer together with **How sure is it?** If the two real numbers are low, listen before you fix anything.
3. Go to **How well it works** to see where those numbers come from, and **Where it fails** to see real mistakes.

**Data.** Clean speech and wind and noise recordings from Freesound (Creative Commons), with defects mixed in by
script; real test recordings made by the two of us on our phones.

**Built by** Eungdap Kim and Jinyi Zhou, for DATS 6401 (Visualization of Complex Data) and CSCI 6364 (Machine Learning)
at George Washington University, Fall 2026.
""")
    link("Check a recording now", "check", "🎧")
    st.markdown("#### Words used in this app")
    for name, meaning in TERMS.values():
        st.markdown(f"**{name}.** {meaning}")


st.title("Something Sounds Off")
st.markdown("#### Find out what is wrong with a voice recording, and how much to trust the answer.")
tab_check, tab_how, tab_fail, tab_about = st.tabs(list(TABS.values()), key="tab", on_change="rerun")
with tab_check:
    page_check()
with tab_how:
    page_how()
with tab_fail:
    page_fail()
with tab_about:
    page_about()
if st.session_state.pop("scroll_top", False):
    # After a link switches tabs, jump back to the tab bar so the new tab is read from its start.
    components.html("<script>const d = window.parent.document; "
                    "(d.querySelector('[data-testid=stMain]') || d.scrollingElement).scrollTo(0, 0);</script>",
                    height=0)
