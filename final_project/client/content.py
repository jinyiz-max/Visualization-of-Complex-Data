"""Words the app shows: what each defect is, how to fix it, and the colours that stand for each class."""

ORDER = ["clean", "wind", "hum", "clipping", "noise"]
LABEL = {"clean": "Clean", "wind": "Wind rumble", "hum": "Mains hum", "clipping": "Clipping", "noise": "Background noise"}
# Checked for colour-blind readers; every chart also names the class in text, so colour is never the only cue.
COLOR = {"clean": "#2a78d6", "wind": "#1baf7a", "hum": "#eb6834", "clipping": "#e34948", "noise": "#6250d6"}

HEARD = {
    "clean": "No defect stands out. The speech sounds like it was recorded in a quiet room.",
    "wind": "Low, uneven rumble: wind hitting the microphone.",
    "hum": "A steady low tone at 50 or 60 Hz: usually a power or grounding problem.",
    "clipping": "The loud parts are cut flat: the recording level was too high.",
    "noise": "Steady background sound (fan, air conditioning, traffic) under the voice.",
}
FIX = {
    "clean": "Nothing to fix. Keep the recording as it is.",
    "wind": "Apply a high-pass filter around 80 to 120 Hz. Next time, use a foam windscreen or turn away from the wind.",
    "hum": "Apply a notch filter at 50 or 60 Hz and its harmonics (a 'de-hum' tool). Next time, try another outlet "
           "or unplug chargers near the microphone.",
    "clipping": "Run a de-clipper. Clipping cannot be fully undone, so re-record if you can, with the input gain lower.",
    "noise": "Use noise reduction (spectral denoise). Next time, switch off the fan or move away from the source.",
}

# Plain-language meanings for the technical words the app uses. Each page shows the ones it needs, and the About
# page shows them all.
TERMS = {
    "confidence": ("Confidence", "The model's own guess of how likely its answer is, from 0% to 100%. It is not a "
                   "promise: a model can be 95% sure and still wrong."),
    "synthetic": ("Synthetic vs real", "Synthetic clips are clean speech with a defect added by a script, so we know "
                  "the right answer exactly. Real clips are phone recordings we made ourselves. The model learned only "
                  "from synthetic clips, then we tested it on the real ones."),
    "spectrogram": ("Spectrogram", "A picture of sound. Time runs left to right, pitch runs bottom to top, and "
                    "brighter means louder. Each defect leaves its own mark on it."),
    "features": ("Audio measurements (MFCC and friends)", "Before the model sees a clip, the server turns it into 38 "
                 "numbers: how bright or dull it sounds, how noisy, how peaky, and 13 'MFCC' numbers that describe the "
                 "overall shape of the sound the way an ear would hear it."),
    "pca": ("PCA (the clip map)", "A way to squeeze many numbers into two so they fit on a flat chart. Clips that sound "
            "alike land close together. The two axes have no simple meaning on their own."),
    "svm": ("Support vector machine", "The kind of model used here. It draws boundaries between the five kinds of "
            "clip in the space of the 38 measurements, and reports how far a clip is from each boundary as a "
            "probability."),
    "macro_f1": ("Macro-F1", "A score from 0 to 1 for how well the model finds each kind of defect, averaged so a rare "
                 "defect counts as much as a common one. 1 is perfect; always guessing the most common answer scores "
                 "about 0.1 here."),
    "precision": ("Precision ('right when it says so')", "Of the clips the model gave a certain label, the share that "
                  "really had it. Low precision for 'noise' means a 'noise' answer is often a false alarm."),
    "recall": ("Recall ('found')", "Of the clips that really had a defect, the share the model caught."),
    "confusion": ("Confusion matrix", "A grid of true answer (rows) against the model's answer (columns). The diagonal "
                  "is where it was right; everything else shows what it mixes up."),
    "reliability": ("Reliability (is the confidence honest?)", "Group answers by how confident the model was, then "
                    "check how often each group was right. If the model says 90% and is right 90% of the time, its "
                    "confidence is honest."),
    "interval": ("95% interval", "With only 121 real clips the score could easily be a bit higher or lower by luck. "
                 "The interval is the range the true score probably falls in."),
    "importance": ("Permutation importance", "Shuffle one measurement across all clips and see how much the score "
                   "drops. A big drop means the model leans on that measurement."),
}
