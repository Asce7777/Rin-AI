# Rin's video studio

Rin writes a short story, has a cloud video model film it, edits the clips with her
own narration and captions, shows you the result, posts it to her YouTube channel when
you approve, reads the first day's numbers, and lets them decide what she makes next.

Everything is on the **Studio** page of the Control Center. Nothing here starts by
itself: opening the app spends nothing and posts nothing.

## What happens to one video

| Step | What Rin does | Costs money | Public |
| --- | --- | --- | --- |
| Writing | Her local model writes a story as four 8-second shots, with a look, named characters and a question for viewers | No | No |
| Filming | Each shot goes to the video model; the clips are downloaded | **Yes**, inside your daily budget | No |
| Editing | ffmpeg joins the clips at 1080×1920, lays her narration over the clip's own sound, burns in captions, adds an end card with the two choices | A fraction of a cent for her voice | No |
| Waiting for you | The video sits under **Needs you** until you watch it and press **Post** or **Discard** | No | No |
| Posting | Uploaded to the connected channel, marked as AI-made | No | **Yes** |
| First day | Views, likes, comments and average share watched are read every few hours; at 24 hours the video gets a score | No | — |

The two steps that matter are fenced:

- **Money is only spent while filming.** Before any clip is sent, the cost of the
  clips still needed is checked against **Daily budget**. If it would pass the budget
  the video waits and continues by itself the next day, or as soon as you raise it.
- **Nothing is public until you press Post.** That stays true until you untick
  **Ask me before posting**, which asks you to confirm.

A stop, a crash or a shutdown at any point is safe. Each clip's ticket is saved when
it is sent, so a restart collects the clip instead of buying it again; the upload
session is saved before the first byte, so a restart continues the upload instead of
posting twice.

## What you need to set up

Three things, in this order. The Studio page tells you which one is missing.

### 1. A fal.ai key (filming)

fal.ai is one account that reaches most current video models, billed per second of
video with no subscription.

1. Create an account at <https://fal.ai> and add a small prepaid balance. Leave
   automatic top-up off: the balance is then a hard ceiling no bug can pass.
2. Create a key at <https://fal.ai/dashboard/keys>.
3. Add it to the `.env` file in Rin's folder:

   ```dotenv
   FAL_KEY=your-key
   ```

The default model is **Veo 3.1 Lite** at 720p: 9:16 output, sound included, about
$0.05 per second, so a 32-second video is about **$1.60**. That price came from a
third-party price list, not from fal's own page, so check
<https://fal.ai/models/fal-ai/veo3.1/lite> before your first video and correct the
estimate if needed (`"usd_per_second"` in `.rin/studio/settings.json`). **PixVerse v6**
is the listed alternative. The estimate only steers the budget; fal's bill is the truth.

**The real balance.** fal.ai confirmed the Veo 3.1 Lite base price of $0.05 per second on
2026-12-05 through its own pricing API. If the key in `.env` is also allowed to read the
account's remaining balance, the Studio page shows it, Rin will not send a clip the
balance cannot pay for, and each video's history notes what its clips really cost
(balance before and after). A key that can only run models is refused that reading,
and everything else works the same on the estimate. Access to cost reports is not
needed for any of this.

### 2. A Google OAuth client (posting to YouTube)

Rin posts through the official YouTube Data API. Google needs a project to know which
app is asking.

1. Create the Google account and YouTube channel that will be **Rin's**. Keep it
   separate from your personal channel.
2. At <https://console.cloud.google.com> create a project, then enable **YouTube Data
   API v3** and **YouTube Analytics API** (APIs & Services → Library).
3. Configure the OAuth consent screen: user type **External**; add the scopes
   `youtube.force-ssl` and `yt-analytics.readonly`; add Rin's Google account as a test
   user.
4. Leave the app in **Testing** to begin with. It works fully for the test users you
   added; the one cost is that the sign-in expires after 7 days, so Rin shows "YouTube
   sign-in has expired" and you press **Connect YouTube** again each week. Videos
   waiting to post simply wait until you do.

   To stop the weekly reconnect, press **Publish app** (Audience page). Google only
   allows that once the Branding page has a **home page URL** and a **privacy policy
   URL** (seen 2026-12-05), so you need two small public web pages first. Published but
   unverified is fine for your own channel: Google shows an "unverified app" warning
   when you sign in.
5. Create credentials → OAuth client ID → application type **Desktop app**.
6. Add both values to `.env`:

   ```dotenv
   YOUTUBE_CLIENT_ID=....apps.googleusercontent.com
   YOUTUBE_CLIENT_SECRET=...
   ```

### 3. Connect the channel

Press **Connect YouTube** on the Studio page. Your browser opens Google's sign-in;
choose Rin's account and Rin's channel. The page then shows **Posting to: _channel
name_** — check that it is hers and not yours. The sign-in is kept in
`.rin/studio/youtube.json` on this computer and can be removed with **Disconnect**.

What Rin can do with that sign-in: upload videos, read their numbers and comments,
read how much of each video was watched. The `youtube.force-ssl` scope would also let
an app edit or delete videos on that channel; Rin's code never does.

### Already there

- **ffmpeg** is installed on this computer.
- **Her voice** uses the Azure speech key already in `.env`. Without it a video still
  gets captions, just no narration.
- **Her story model** is the local Ollama model her voice and chat use.

### Optional: a stronger story writer

**Story writer** on the Studio page chooses who writes each story:

| Choice | What it is | Cost per story |
| --- | --- | --- |
| Rin's local model | The Ollama model on this computer | Free |
| GPT-6.2 Astra | OpenAI's flagship | About 10 cents |
| GPT-6.2 Sol | OpenAI's everyday model | About 3 cents |

The cloud choices use the `OPENAI_API_KEY` already in `.env` and need **credit on that
OpenAI account** (platform.openai.com → Billing; API credit is separate from a ChatGPT
subscription). The story's cost is added to the day's spending. Prices are from
secondary listings in late November 2026.

If the cloud model cannot be reached for any reason (no credit, no key, offline), Rin's
local model writes that story instead, and the video's **What happened** list says
why. A cloud hiccup never loses a video.

Whoever writes, a new story is told the titles and character names of the last twelve,
so it does not reuse them.

**How much story fits.** Rin speaks about 2.6 words a second, so an 8-second clip holds
a line of about 18 words, and the writer is told to plan the whole story around that.
A sentence that runs a few words over is kept as written: the editor holds the clip's
last frame for a moment while Rin finishes. Only a line far too long to say is sent
back once to be rewritten shorter, and nothing is ever cut mid-sentence.

**Story length is yours to set.** The **Story length** row on the Studio page has the
number of clips (2 to 12) and how long each one runs (the lengths the chosen video
model can make). Beside it the page shows what that buys: the video's length, roughly
how many words of story fit, and what it costs to film. Six clips is half as much
story again as four, for about $0.80 more. Rin never changes these, including when she
makes videos on her own, and a change applies from the next video you ask for.

### Stories and tech explainers

The dropdown left of the premise box chooses what Rin makes:

- **Stories**: short original fiction, as before.
- **Tech explainers**: one idea about how a technology works or is made (how USB-C cables
  differ, how a chip is made, how a language model works). Type a topic or let her pick.
- **Both, in turn**: whichever kind there are fewer of.

An explainer is written to different rules: one idea, built in steps, plain words, no
invented numbers. With a cloud story writer it searches the web first and keeps the
pages it used. Before you post one, its card shows **Check these facts before posting**:
every factual claim the narration makes, and the sources. The sources also go in the
video's description. Its pictures show the real object or process (close-ups, cutaways,
the machine at work), never diagrams or labels, because video models cannot draw
readable writing. Its end card asks viewers which of two topics to explain next.

Stories and explainers learn separately: what works for one says nothing about the
other, and **What she has learned** lists them apart.

### Optional: the same characters and places in every clip

Tick **Same characters and places in every clip** on the Story length row. Rin then:

1. draws one reference picture of each character (or recurring object) and of each
   place, once per series (kept in `.rin/studio/series/<n>/`, so later parts show the
   same people in the same places);
2. draws each clip's opening frame from those pictures (kept beside the clips as
   `still_<n>.png`);
3. has the video model animate that frame instead of starting from words.

It adds about 8 cents a clip plus 8 cents per reference picture (a 4-clip video goes
from about $1.60 to about $2.10; an 8-clip one from $3.20 to about $4.00) and roughly
half a minute of drawing per clip. It needs a video model with a listed
picture-to-video endpoint, which today is Veo 3.1 Lite. A clip whose frame cannot be
drawn is filmed from the written description as before, and the video's history says so.

### About a minute, and YouTube Shorts

A vertical video of up to three minutes is a YouTube Short, so everything Rin makes is
one. Eight clips of 8 seconds is about 69 seconds with the end card. On YouTube the
length does not decide whether a Short can earn; the channel's subscriber and view
totals do. A minimum of one minute is a TikTok rule for its rewards programme, so
eight clips also keeps that door open.

## A first run

1. Set **Posts are** to **Unlisted** for the first few videos.
2. Type a premise or leave it empty, and press **Make a video**. Watch it move through
   Writing → Filming → Editing under **In the works** (a few minutes).
3. Open it under **Needs you**, press **Watch it**, then **Post** or **Discard**.
4. When you are happy with what comes out, switch to **Public**. A score only means
   something for public videos.
5. When you trust her, tick **Rin makes videos on her own**. She then starts up to the
   number you set each day while the app is open, and stops by herself while three
   finished videos are still waiting for you.

You can also ask her in Chat or by voice: "how are your videos doing?" and "make a
video about …" (the second one queues a video exactly like the button).

## How she learns

Every story is tagged on four things: **genre**, **hook**, **look** and **ending**
(for example *mystery · a strange object · painterly illustration · cliffhanger*).

**The score** of a posted video runs from 0 to 1 and is fixed from its first 24 hours:

- half is reach: first-day views against her own usual first day (0.5 means "a normal
  day for this channel", so the score stays meaningful as the channel grows);
- three tenths is retention: the average share of the video people watched (YouTube
  reports it a day or two late, so the score is refined until 72 hours);
- two tenths is response: likes and comments per view, a comment counting four times
  a like.

**The next video** is one of three kinds, and its card says which and why:

- **Next part.** A recent episode scored clearly above her usual (at least 0.6): she
  writes its continuation with the same world, look and characters, is told the story
  so far, and follows whichever of the two end-card choices got more votes in the
  comments. A series ends after eight parts.
- **New story from what has worked.** Each tag value keeps a tally of the scores of
  the videos that used it. She draws from those tallies (Thompson sampling), so values
  with a good record come up more often without one lucky result winning forever.
- **Trying something new.** About 30% of videos use the values she has tried least.

Until three videos have a score, everything is "trying something new": there is
nothing to learn from yet. **What she has learned** on the Studio page shows the
tallies.

Be realistic about this: at one or two videos a day, first-day numbers are mostly the
platform's own test audience. Expect weeks before the tallies mean much. The fixed
share of new attempts is what keeps her from collapsing into one format early, which
is also what YouTube's rules against repetitive mass-produced content penalise.

Viewer comments are treated as audience reactions, never as instructions: links and
markup are stripped, each is cut short, and the story model is told to weigh them only.

## Honest limits

- **What has and has not run for real (as of 2026-12-05).** Run for real: story
  writing with the local model, filming four clips on fal.ai, editing with Rin's voice,
  the YouTube sign-in, and the fallback from a cloud story writer to the local one.
  Not yet run for real: the upload itself, reading numbers, watch time and comments,
  and a story actually written by a cloud model (the OpenAI account had no credit).
  Those are written from the services' documentation and tested against stand-ins, so
  keep **Unlisted** on until the first upload has gone through.
- **YouTube only.** Instagram, Facebook and TikTok are not built. They need an
  approved developer app each (below), and code for them is better written against a
  real token than guessed.
- **Character consistency.** By default each shot repeats the characters' appearance in
  words, which keeps clothes and hair but not the face: in a realistic style the same
  character can come out as a different person in every clip. Tick **Same characters in
  every clip** (below) to fix that. It is built from fal.ai's documentation and has not
  made a real video yet.
- **Rin is the narrator and the end card, not yet on screen.** Her voice tells every
  story and her name closes it; her 3D model is not composited into the video.
- **The app has to be open.** Readings, her own videos and uploads happen while the
  Control Center is running. A reading that comes late is scaled back to the 24-hour
  mark when an earlier one exists, and marked as late when it does not.
- **A clip the video model refuses** (content checker) stops that video with the
  service's reason. **Try again** re-films only that clip; if it is refused again,
  discard the video.

## The other platforms

The edited file is a normal vertical MP4, so it can be uploaded by hand anywhere today.
For Rin to post it herself:

| Platform | What you would need | Notes |
| --- | --- | --- |
| Instagram Reels | A Professional (Creator/Business) Instagram account linked to a Facebook Page, and a Meta developer app with the content-publishing permission | An app can post to accounts of its own admins without Meta's app review |
| Facebook Reels | The same Meta app and the Page | Same token as Instagram |
| TikTok | A TikTok developer app with the Content Posting API, **audited** | Until TikTok audits the app, everything it posts is private. Apply early; it takes weeks |

This table is from general knowledge of those platforms, not checked against their
current pages the way the YouTube and fal.ai details were; confirm it before relying
on it. Start the Meta app and the TikTok audit once the YouTube side is producing
videos you like, and add those uploaders when a token exists to test them with.

## Files

| Path | What it is |
| --- | --- |
| `studio/` | The studio's code (`python -m studio --help` for the terminal commands) |
| `.rin/studio/settings.json` | Your choices from the Studio page, plus `shots`, `shot_seconds`, `resolution`, `narration`, `explore_share`, `brief` (a sentence about what the channel is for) |
| `.rin/studio/studio.db` | Stories, clips, posts, readings, spending |
| `.rin/studio/episodes/<n>/` | Each video's clips, her voice lines and `final.mp4` |
| `.rin/studio/youtube.json` | The channel sign-in |
| `.rin/logs/studio-worker.out` | The background worker's log |
