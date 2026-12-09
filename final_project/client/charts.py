"""Altair charts for the client. Each returns a chart; the app puts a written description under it."""
from __future__ import annotations

import altair as alt
import pandas as pd

from content import COLOR, LABEL, ORDER

SHORT = {"clean": "Clean", "wind": "Wind", "hum": "Hum", "clipping": "Clipping", "noise": "Noise"}

CLASS_SCALE = alt.Scale(domain=[LABEL[c] for c in ORDER], range=[COLOR[c] for c in ORDER])
INK2 = "#52514e"


def probabilities(probs: dict) -> alt.Chart:
    d = pd.DataFrame({"Class": [LABEL[c] for c in ORDER], "Probability": [probs[c] for c in ORDER]})
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Class:N", sort=[LABEL[c] for c in ORDER], title=None),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Model's probability"),
        color=alt.Color("Class:N", scale=CLASS_SCALE, legend=None),
        tooltip=["Class:N", alt.Tooltip("Probability:Q", format=".1%")])
    text = bars.mark_text(align="left", dx=4, color="#0b0b0b").encode(text=alt.Text("Probability:Q", format=".0%"),
                                                                     color=alt.value("#0b0b0b"))
    return (bars + text).properties(height=200)


def spectrogram(spec: dict) -> alt.Chart:
    rows = [{"t": t, "band": b, "db": spec["db"][b][j]} for b in range(len(spec["hz"]))
            for j, t in enumerate(spec["seconds"])]
    d = pd.DataFrame(rows)
    hz = spec["hz"]
    ticks = [b for b in range(0, len(hz), 8)]
    label_expr = "{" + ",".join(f"'{b}': '{(hz[b] / 1000):.1f} kHz'" if hz[b] >= 1000 else f"'{b}': '{hz[b]:.0f} Hz'"
                                for b in ticks) + "}[datum.value]"
    return alt.Chart(d).mark_rect().encode(
        x=alt.X("t:O", title="Time in the analysed 3 seconds", axis=alt.Axis(values=[t for i, t in enumerate(spec["seconds"]) if i % 10 == 0], format=".1f", labelAngle=0)),
        y=alt.Y("band:O", sort="descending", title="Pitch", axis=alt.Axis(values=ticks, labelExpr=label_expr)),
        color=alt.Color("db:Q", scale=alt.Scale(scheme="cividis", domain=[-80, 0]), title="dB"),
        tooltip=[alt.Tooltip("t:Q", title="seconds"), alt.Tooltip("db:Q", title="dB")]).properties(height=260)


def clip_map(points: list[dict], you: list[float] | None, you_label: str | None) -> alt.Chart:
    d = pd.DataFrame(points)
    d["Class"] = d["label"].map(LABEL)
    train = alt.Chart(d[d["set"] == "synthetic training clip"]).mark_circle(size=14, opacity=0.25).encode(
        x=alt.X("x:Q", title="Map axis 1 (PCA)"), y=alt.Y("y:Q", title="Map axis 2 (PCA)"),
        color=alt.Color("Class:N", scale=CLASS_SCALE, legend=alt.Legend(title="Class", orient="right", symbolOpacity=1)),
        tooltip=[alt.Tooltip("Class:N", title="Synthetic clip")])
    real = alt.Chart(d[d["set"] == "real recording"]).mark_point(size=60, filled=False, strokeWidth=1.8).encode(
        x="x:Q", y="y:Q", color=alt.Color("Class:N", scale=CLASS_SCALE),
        shape=alt.Shape("correct:N", scale=alt.Scale(domain=[True, False], range=["circle", "cross"]),
                        legend=alt.Legend(title="Real recording", labelExpr="datum.value ? 'model right' : 'model wrong'")),
        tooltip=[alt.Tooltip("id:N", title="Real clip"), alt.Tooltip("Class:N", title="True"),
                 alt.Tooltip("predicted:N", title="Model said")])
    layers = [train, real]
    if you is not None:
        me = pd.DataFrame({"x": [you[0]], "y": [you[1]], "who": [f"Your clip ({LABEL[you_label]})"]})
        layers += [alt.Chart(me).mark_point(shape="diamond", size=420, filled=True, color="#0b0b0b", stroke="white",
                                            strokeWidth=2).encode(x="x:Q", y="y:Q", tooltip=["who:N"]),
                   alt.Chart(me).mark_text(dy=-20, fontWeight="bold", fontSize=13).encode(x="x:Q", y="y:Q", text="who:N")]
    return alt.layer(*layers).properties(height=430).interactive()


def gap(table: list[dict]) -> alt.Chart:
    names = {"logreg": "Logistic Regression", "random_forest": "Random Forest", "svm_rbf": "SVM (RBF)", "majority": "Majority"}
    rows = []
    for r in table:
        if r["model"] == "majority":
            continue
        lo, hi = (float(v) for v in str(r["real 95% CI"]).split(" to "))
        rows += [{"Recipe": r["recipe"], "Model": names.get(r["model"], r["model"]), "Test set": "Synthetic",
                  "Macro-F1": r["synthetic F1"], "lo": None, "hi": None},
                 {"Recipe": r["recipe"], "Model": names.get(r["model"], r["model"]), "Test set": "Real recordings",
                  "Macro-F1": r["real F1"], "lo": lo, "hi": hi}]
    d = pd.DataFrame(rows)
    scale = alt.Scale(domain=["Synthetic", "Real recordings"], range=["#2a78d6", "#eb6834"])
    base = alt.Chart(d).encode(x=alt.X("Test set:N", title=None, sort=["Synthetic", "Real recordings"],
                                       axis=alt.Axis(labels=False, ticks=False)))
    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0, 1]), title="Macro-F1"), color=alt.Color("Test set:N", scale=scale,
                                                                               legend=alt.Legend(orient="top", title=None)),
        tooltip=["Recipe:N", "Model:N", "Test set:N", alt.Tooltip("Macro-F1:Q", format=".2f")])
    err = base.mark_rule(color="#0b0b0b").encode(y="lo:Q", y2="hi:Q")
    lab = base.mark_text(dy=-8).encode(y=alt.Y("top:Q"), text=alt.Text("Macro-F1:Q", format=".2f")).transform_calculate(
        top="datum.hi ? datum.hi : datum['Macro-F1']")
    return (bars + err + lab).properties(width=120, height=210).facet(
        column=alt.Column("Model:N", title=None), row=alt.Row("Recipe:N", title="Trained on"))


def confusion(conf: dict) -> alt.Chart:
    labels, m = conf["labels"], conf["matrix"]
    rows = []
    for i, t in enumerate(labels):
        total = sum(m[i]) or 1
        for j, p in enumerate(labels):
            rows.append({"True": SHORT[t], "Predicted": SHORT[p], "n": m[i][j], "share": m[i][j] / total})
    d = pd.DataFrame(rows)
    order = [SHORT[c] for c in labels]
    base = alt.Chart(d).encode(x=alt.X("Predicted:N", sort=order, axis=alt.Axis(labelAngle=0)),
                               y=alt.Y("True:N", sort=order))
    heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("share:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), title="Share of row",
                        legend=alt.Legend(format="%")),
        tooltip=["True:N", "Predicted:N", "n:Q", alt.Tooltip("share:Q", format=".0%")])
    text = base.mark_text(fontSize=13).encode(
        text=alt.Text("share:Q", format=".0%"),
        color=alt.condition(alt.datum.share > 0.55, alt.value("white"), alt.value("#0b0b0b")))
    return (heat + text).properties(height=330)


def reliability(bands: list[dict]) -> alt.Chart:
    d = pd.DataFrame([b for b in bands if b["accuracy"] is not None])
    d["top"] = d["high"].clip(upper=1.0)
    d["mid"] = (d["low"] + d["top"]) / 2
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color=INK2).encode(
        x=alt.X("x:Q", title="How confident the model said it was", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("y:Q", title="Actually right (real clips)", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])))
    pts = alt.Chart(d).mark_bar(opacity=0.85, color="#eb6834", stroke="white", strokeWidth=2).encode(
        x="low:Q", x2="top:Q", y="accuracy:Q", y2=alt.datum(0),
        tooltip=[alt.Tooltip("name:N", title="Confidence"), alt.Tooltip("accuracy:Q", format=".0%", title="Right"),
                 alt.Tooltip("n:Q", title="Clips")])
    lab = alt.Chart(d).mark_text(dy=-8).encode(x="mid:Q", y="accuracy:Q",
                                               text=alt.Text("label:N")).transform_calculate(
        label="format(datum.accuracy, '.0%') + '  (n=' + datum.n + ')'")
    return (pts + diag + lab).properties(height=300)


def importance(rows: list[dict]) -> alt.Chart:
    d = pd.DataFrame(rows)
    return alt.Chart(d).mark_bar(cornerRadiusEnd=3, color="#2a78d6").encode(
        y=alt.Y("feature:N", sort="-x", title=None),
        x=alt.X("importance:Q", title="Drop in real-world macro-F1 when this feature is shuffled"),
        tooltip=["feature:N", alt.Tooltip("importance:Q", format=".3f"), alt.Tooltip("sd:Q", format=".3f")]
    ).properties(height=320)
