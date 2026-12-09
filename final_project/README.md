# Something Sounds Off

A defect checker for voice recordings. DATS 6401 (Visualization of Complex Data) final project, Fall 2026, GWU.
Eungdap Kim and Jinyi Zhou. Built on our CSCI 6364 (Machine Learning) project of the same name.

## 1. What the app does

You give it a voice recording (upload a file, record in the browser, or pick an example). It tells you whether the
recording is clean or has one of four common problems (wind rumble, mains hum, digital clipping or background
noise), what that sounds like, and how to fix it.

It also tells you **how far to trust the answer**. The model learned only from synthetic defects, and on real
recordings it is right about half the time, so every answer comes with:

* the probability of each class,
* how often answers at that confidence level were right on our 121 real test recordings,
* how often that particular label was right on real recordings, with a warning when it is unreliable,
* the spectrogram of the 3 seconds the model listened to, and where the clip sits on a 2-D map of the training and
  real clips.

Two more tabs show how well the model works on real recordings (synthetic-to-real gap, confusion matrix,
confidence-vs-accuracy chart, feature importance) and where it fails (its most confident mistakes). An About tab
explains the app and the technical words it uses.

After the mid-term feedback, links inside each tab now switch to the tab behind a number: "How we measured these
numbers" under the result, "Why real recordings land in the wrong cloud" next to the clip map, and links back from each tab. Every tab now has a short plain-language note above each
chart and a "What do these words mean?" box for terms like Macro-F1 and PCA.

The app has two parts: a **FastAPI server** (`server/`) that holds the trained model and does all the audio work, and a
**Streamlit client** (`client/`) that sends recordings to it and draws what comes back.

## 2. Where it runs

* **Locally** (the required way): the server at `http://127.0.0.1:8000` (API docs at `/docs`) and the client at
  `http://localhost:8501`. Section 4 says how.
* **Online:** client on Streamlit Community Cloud at <https://sounds-off.streamlit.app/>, server on Render at <https://sounds-off-server.onrender.com> (try `/health`). The
  free Render server sleeps when nobody uses it, so the first check after a quiet spell can take about a minute.

## 3. What is in the repository

```
server/                  FastAPI model server
  main.py                endpoints: /health, /model-info, /predict (JSON features), /predict/audio (a recording)
  audio_features.py      the 38 features, copied from the ML project so training and serving match
  model/bundle.joblib    the trained model plus everything the app reports about it
  requirements.txt
client/                  Streamlit client
  app.py                 the four tabs and the links between them
  api.py                 calls to the server, with readable error messages
  charts.py              the Altair charts
  content.py             wording: what each defect sounds like and how to fix it
  requirements.txt
data/                    training and test features, real-recording features and labels, experiment results,
                         example clips (see data/README.md)
scripts/build_model.py   trains the model and measures it on the real recordings
tests/                   pytest: server contract and bad-input handling, client error handling
requirements-dev.txt     everything, for rebuilding the model and running the tests
```

## 4. How to run it locally

Needs Python 3.10 to 3.12. From a fresh clone:

```bash
git clone https://github.com/DABI-K/sounds-off-app.git
cd sounds-off-app
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r server/requirements.txt -r client/requirements.txt

# terminal 1: the server
cd server
uvicorn main:app --port 8000

# terminal 2 (activate the same .venv): the client
streamlit run client/app.py
```

Open the address Streamlit prints. The sidebar shows whether the client can reach the server.

* M4A, AAC and WEBM files (common from phones) also need `ffmpeg` (`brew install ffmpeg` on a Mac). WAV, FLAC, OGG and
  MP3 work without it.
* Run the tests: `pip install -r requirements-dev.txt && pytest -q`.
* Rebuild the model from the committed data: `python scripts/build_model.py`.
* Optional, for us only: `SSOFF_REAL_AUDIO=<ML-Project>/data/raw streamlit run client/app.py` lets the client play our
  real test recordings, which are not in this repository.

### Deploying it (optional)

1. **Server on Render:** New > Blueprint, pick this repository. `render.yaml` builds `server/Dockerfile` (which
   includes ffmpeg) as a free web service. Its address ends in `.onrender.com`; `/health` should answer.
2. **Client on Streamlit Community Cloud:** New app, this repository, branch `main`, main file `client/app.py`,
   Python 3.12. Under Advanced settings > Secrets add `SSOFF_SERVER = "https://<your-render-address>"`.

## 5. Limits

* **It was trained only on synthetic defects.** On held-out synthetic clips it scores 0.78 macro-F1; on 121 real
  phone recordings, 0.48 (95% interval 0.41 to 0.56). Always guessing the most common class scores 0.09.
* **Trust depends on the answer.** At 80% confidence or more it was right 88% of the time on real recordings (48 clips);
  below that, about 30%. Clipping is found 97% of the time and a "clean" answer was always right, but real hum is
  mostly called noise, and a "noise" answer was right only 31% of the time.
* **The real test set is small and narrow:** 121 clips from two speakers on their own phones, with only 14 wind and 19
  noise clips, often several takes in one place.
* **One label per recording.** A recording with two problems gets one answer, and the model only listens to the 3
  seconds with the most talking.
* **The online server is a free Render instance:** it sleeps after about 15 minutes idle and has little memory, so it
  is slow to wake and not meant for many users at once.
* **Probabilities come from Platt scaling on synthetic data.** They are not calibrated for real audio; the app shows the
  real-recording hit rate next to them for that reason.
* The gap chart shows the mean over 10 seeds from the ML project; the app's own model is the seed-0 SVM, measured
  separately.

## 6. AI use

As the course AI policy requires: we used AI tools (Claude, from Anthropic) throughout this project. Claude helped
write the code for the server, client and build script, the app text, this README and drafts of the slides. The
research question, the data collection and labelling, and the experiments come from our own CSCI 6364 project. We
reviewed the code and decided what to keep, and we can explain each part in our own words. We also used and adapted
code from the DATS 6401 lecture materials (the Week 11 client and Week 12 server examples).
