# Something Sounds Off: video script (about 3 minutes)

**Format:** a product demo for a stakeholder, a podcast producer deciding whether their team should use the tool.
The app runs in the browser throughout. **No code and no terminal on screen.**
**Roles:** Eungdap speaks the whole time. Jinyi runs the website and says nothing. Lines in **bold brackets** are
Jinyi's cues: do the action as Eungdap reaches that point, and pause speaking while a check is loading.
**Timing:** about 300 spoken words. At a normal pace that is about 3 minutes with the clicks and uploads; read slowly,
it still lands near 4, inside the 3 to 5 minute limit.

## Before you record

1. Use the public app, https://sounds-off.streamlit.app/, so nothing needs starting. Open it about a minute before
   you record and check one clip, because the free server sleeps and the first check takes about 30 seconds.
2. Open the app in a clean browser window, zoomed to 110 to 125% so text is readable on video.
3. Have these ready:
   - **Main clip:** record a new 5 to 8 second phone voice memo where you speak too loudly, close to the mic, so it
     clips. If it doesn't come out as clipping, use the backup instead and keep going.
   - **Backup main clip:** `ML-Project/data/raw/team/real_test/clipping/clipping_A_phone_29.wav` (the model is
     100% sure, and right). Upload it with **Upload a file**.
   - **Honesty clip:** `ML-Project/data/raw/team/real_test/clean/clean_A_phone_02.wav`, a clean recording of ours that the model calls background
     noise at 93%, which is a confident mistake.
4. Record the screen with QuickTime (File > New Screen Recording) or Zoom, on Jinyi's computer, with Eungdap's
   microphone as the audio. Do one practice run together so the clicks match the words.

## Script

**0:00 to 0:25. The problem**

**[Jinyi: app open on "Check a recording", scrolled to the top.]**                                                        打开第一个页面，滑倒最上面

> If you edit podcasts or videos, you know these four problems: wind on the mic, electrical hum, clipping, and
> background noise. Each needs a different fix, and today you find out which one by listening. Something Sounds Off
> listens for you. It names the problem, tells you how to fix it, and tells you how far to trust its answer.

**0:25 to 1:25. One task from start to finish: a guest's recording that sounds wrong**

> Say a guest sends us this voice memo, and it sounds harsh. Let's check it.

**[Jinyi: Upload a file > the main clip (or the backup). Play two seconds, then press Check this recording.]**             加载clipping的文件（在桌面），然后播放两秒，然后check

> Most likely clipping: the loud parts are cut flat. And it tells us the fix: run a de-clipper, and next time turn
> the gain down. Now, how sure is it? The model says 100%. The next two numbers come from our own real recordings:
> answers this confident were right 88% of the time, and every clipping answer was right.

**[Jinyi: scroll slowly past the probability bars, the spectrogram and the map.]**                                              慢慢下滑

> Below, you can see the three seconds it listened to, and where this clip sits among everything it has heard.
> Right in the clipping cloud.

**1:25 to 2:05. When the model is wrong, the app says so**

**[Jinyi: scroll back up. Upload a file > the honesty clip (clean_A_phone_02.wav) > Check this recording.]**              然后上滑到顶部，重新上传clean的文件，直接check

> This one is actually clean. The model is 93% sure it's background noise, and it's wrong. But look: the app says
> "Possibly", shows that noise answers were right only 31% of the time, and tells us to listen first. It never hides
> a weak answer behind a confident number.

**2:05 to 2:40. How we know**

**[Jinyi: click "How we measured these numbers". It opens How well it works. Scroll to the confidence chart as
Eungdap says "this chart".]**                                                                                       点 howsure isit的下面   然后划到confidence chart

> After our mid-term feedback, every number links to the tab that explains it. On fake test clips the model scores
> 0.78; on real recordings, 0.48. But this chart is the takeaway: when it's 80% sure or more, it was right 88% of the
> time.

**2:40 to 3:00. The recommendation**

**[Jinyi: click "Try it on your own recording" at the bottom to return to the first tab.]**                         划到第二个页面的底下，然后点 try it on oneonw

> So for your team: use it today to catch clipping, and as a quick flag for which recordings to listen to. Next, we'd
> add a little real audio to training to fix its biggest mistakes. Try it at sounds-off dot streamlit dot app.
> Thanks for watching.

## Checks before you upload

- Length is 3 to 5 minutes, the app is visible the whole time, and no code or terminal is shown.
- The numbers you say match the app on screen. They come from the model, so they will not change between takes.
- If your new main clip gets a different answer, say what the app shows. An honest result is the point of the demo.
