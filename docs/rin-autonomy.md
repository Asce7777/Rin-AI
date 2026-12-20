# Rin: job applications

Rin applies to jobs on **Lockheed Martin** and **Northrop Grumman**. Both run the
same careers platform (Eightfold), so one piece of code handles both, and adding
another Eightfold employer is one record in `autonomy/eightfold/tenants.py`.

## How to use it

Open **Start Rin.cmd** and go to **Jobs**.

1. **Find jobs.** Pick the employer, type keywords (and a city or state if you
   like), press Search. You get the 100 newest openings at a time (*Load 100
   more* for the next hundred). Above the list you can sort by *Newest first*
   or *Best fit first*, keep only what was posted in the last 24 hours / 3 / 7 /
   14 / 30 days, and hide senior or intern titles, roles you already applied
   to, and postings outside the U.S. (all three hidden by default). You can
   also paste a job link.

   The **FIT** column shows two numbers for each role Rin has scored: the share
   of its basic qualifications you meet, then how well the work matches what
   you want. A tick means both reach your thresholds. Click a role to see the
   reasons line by line on the right; *Tick matches* selects every match shown.
2. **Tick roles and press Apply to selected.** Rin opens the application form in
   her own browser window, attaches your resume, answers every question from
   your saved facts, signs, submits, and waits for the site's confirmation.
   *Practice run* does all of that except pressing Submit, and saves a screenshot
   of the filled form so you can see exactly what she would send.
3. **Watch In progress.** The banner and the list show the job she is on and her
   current step (opening the form, attaching the resume, answering, signing,
   submitting).
4. **Needs you** lists every job that stopped, with the one action that fixes it:

   | What you see | What it means | The fix |
   | --- | --- | --- |
   | Sign-in needed | Rin's browser is signed out of the employer | Usually nothing to press: when her Chrome window is showing, Rin opens the employer's sign-in page in that same window and waits up to five minutes for you (the banner says so). Sign in there and she carries on by herself. If you miss it, or her browser is hidden, **Sign in to …** opens the sign-in page; it closes itself once you are in, and every waiting job continues. |
   | Needs your answer | The form asked something Rin has no saved answer for (or would not take the answer she had) | Answer it right there. She saves it and reuses it on every later form that asks the same thing. Some questions only appear once an earlier one is answered, so she may ask a second time on the same form. |
   | Certification to accept | The form shows certification text you have not accepted | Read it once per employer and accept. |
   | Setup needed | No resume, contact details or signing name saved yet | **Signing and answers** |
   | Didn't go through | Something failed before anything was sent | **Try again** |
   | Check the employer site | Submit was pressed but no confirmation was seen | Rin never resends on her own. Check your applications on the site, then choose *It was sent* or *Not sent — try again*. |

5. **Sent** lists every application the employer has on file - the ones Rin
   sent and the ones you sent yourself - with the employer's current status:
   *Received*, *Under review*, *Action needed* (for example "Additional
   information needed"), *Rejected* or *Position closed*. Filter the list by
   status; select a row for the employer's exact wording and a button that
   opens your applications on their site. When something is waiting on you, the
   banner at the top of the Jobs page says so. Statuses are read when you sign
   in, at the start of every run, every six hours while Rin is open, and when
   you press **Refresh from employers**.

**When a form stops her, it stays on screen.** If Rin stops on a form (a question
for you, certification text to accept, or something that did not go through
before anything was sent) and no other job is waiting, her Chrome window stays
on that form for 15 minutes with everything she filled in. You can:

- answer in the Jobs page (or press **Try again**): she carries on in the same
  form from where she stopped, without loading it again, and keeps anything you
  typed into the form yourself;
- finish the form by hand in her window and press Submit: once the employer's
  confirmation shows, the job moves to *Sent* as *You applied*;
- do nothing: after 15 minutes the window closes and the job waits under *Needs
  you* as before. Your answer still works later; she just opens the form again.

She does not wait like this while other jobs are queued (she gets on with them)
or when her browser is hidden.

If you close Rin's browser window while she is working, she reopens it once and
starts that job again. Close it a second time and she stops; the remaining jobs
wait under *Needs you* with **Try again**. To stop her on purpose, use **Stop**.

### Auto-apply

Switch on **Auto-apply** at the top of *Find jobs* and Rin looks for new
postings on her own (every 3 hours while the app is open, or right away with
*Check now*) and applies to the ones that fit. It is off until you turn it on,
and it asks you to confirm first.

A posting is applied to automatically only when all of these hold:

- it is in the U.S., was posted within the last 14 days, and its title is not
  senior, lead, manager, student or intern;
- **every degree and years-of-experience line** in its Basic Qualifications is
  met. A degree above the one asked counts for experience the way both
  employers count it: a Master's for 2 years, a Doctorate for 5. So an E1/E2
  role asking for "a Bachelor's and 2 years" is met by a Master's and 0 years;
- you meet at least **70% of its Basic Qualifications** overall;
- the work is at least a **70% match** for what you said you want.

Degree, experience, clearance and citizenship lines are decided by plain rules
from your saved facts. Tools, subject knowledge and how close the work is to
your interests are judged by Rin's local language model reading your resume;
nothing leaves this computer. If Ollama is not running, Rin starts it herself
(only on this computer) and asks again; if the model still does not answer,
nothing is scored and nothing is auto-applied.

Both employers' sites limit how fast their listings can be read. When one
starts refusing requests, Rin stops asking that employer for the rest of the
check instead of pushing on, and the result line says how many postings were
left unread; the next check picks them up. To stay under the limit, a check
that follows a complete one reads only the newest page of each search until it
reaches postings it has already seen, and reads every page again once a day.
The reason is recorded in `.rin/logs/apply.log` with the site's status code.

**What Rin looks for** (next to the switch) holds everything this uses: your
highest degree, field and years of experience, the kinds of work you want, the
searches Rin runs, which employers, the two thresholds, and how often to check.
The daily limit under *Signing and answers* applies to auto-apply too; matches
beyond it wait for the next day. Northrop Grumman allows 50 open applications
per account, so auto-apply stops queuing Northrop jobs when you reach that. Every job auto-apply queues says so in its
history, with its scores.

### When Rin runs

Rin runs only when you start her with **Start Rin.cmd**. Nothing of hers is
registered to start with Windows: no startup shortcut, scheduled task or
service. Once she is shut down, nothing of hers is running.

While her window is open she does two things without being asked, and each has
a switch:

- **Auto-apply** (top of *Find jobs*): looks for matching postings every few
  hours and applies. Off unless you turn it on.
- **Status refresh** (*Signing and answers*): re-reads your application
  statuses from the employer sites every 6 hours, in a hidden browser. On by
  default; with it off, statuses are read only when you sign in, when Rin
  applies, or when you press *Refresh from employers*.

Ollama, the program that runs Rin's language model, is separate software with
its own "start with Windows" entry. It idles until something asks it for an
answer.

### Shutting Rin down

**Shut down Rin** (bottom of the left sidebar) stops everything she is doing and
closes her: applications in progress, auto-apply checks, her Chrome window,
voice and Discord. It also frees the graphics memory her model was using.
Closing the window with the X does exactly the same.

If she is in the middle of an application you are asked first:

- **Finish this one, then shut down** - she completes and submits it, then
  stops. Anything still waiting stays in the queue.
- **Stop now** - she drops it before sending and it goes back in the queue.
  If she is already on the Submit step she finishes that first, so an
  application is never left half-sent.

Next time you open Rin, applications left waiting are not started silently: the
Jobs page says how many are waiting and offers **Continue** or **Remove them**.
**Stop** on the Jobs banner does the same without closing Rin. From a terminal:
`python -m autonomy.eightfold stop` (after the current application) or
`stop --now`.

If you tick *Keep running when window closes* in the tray menu, the X only hides
the window and Rin keeps working; **Shut down Rin** and the tray's *Quit Rin*
still shut her down.

You can also ask Rin directly. In voice or Discord chat: "apply to this job
&lt;link&gt;", "search Northrop for systems engineer jobs", "how are my applications
going?". On Discord: `jobs search lockheed systems engineer`,
`jobs apply <link>`, `jobs status` (with your command prefix).

### Rin uses her own browser

Rin drives her own Google Chrome profile stored in `.rin/lm-browser/chrome-profile`.
It is separate from your everyday Chrome: your tabs, history and extensions are
not touched. (Earlier versions used Microsoft Edge; that old profile in
`.rin/lm-browser/profile` is no longer used and can be deleted.)
**Being signed in to Lockheed Martin in your everyday browser does not sign Rin
in.** Sign in in Rin's own Chrome window when she asks (or with the *Sign in
to …* button on the Jobs page). Both employers end a session after about 20 to
30 idle minutes, so expect to sign in once at the start of each sitting; Rin
does not try to keep the session alive in between. Rin never sees, types or stores
your password or MFA code; you enter them yourself in the window.

Northrop Grumman requires an account to apply at all. Lockheed Martin's form
also opens without one, but Rin only applies when your account is signed in so
the application lands in your account.

## What Rin will and will not do

- **Facts only.** Every answer comes from something you saved: your application
  answers (`.rin/application-settings.json`), your contact details, or an answer
  you gave when a form asked something new (`.rin/apply/answers.json`). If a
  required question has no saved answer she stops and asks. She never guesses.
- **What the site fills in stays.** A signed-in account's form mostly completes
  itself from your profile and the resume on file. Rin waits for that to finish,
  uses the resume already selected instead of uploading another copy, leaves
  every field that already holds the right value untouched, and only answers
  what is still empty. If a pre-filled answer contradicts one of your saved
  facts, your saved fact wins and the job history says so. Each job's history
  shows how many fields the site had already filled and how many Rin answered.
- **Country-specific questions** (work authorization, visa sponsorship) are
  answered from your United States facts only for jobs located in the United
  States.
- **Voluntary self-identification** questions are answered with the "do not wish
  to answer" option when your saved preference says so.
- **Signature.** The certification and typed-signature fields are filled only
  after you have accepted that employer's certification text, with the legal
  name saved under *Signing and answers*. (A Lockheed Martin certification you
  granted in the previous system was carried over.)
- **No duplicates.** A job that was sent, that the site reports as already
  applied, or that you marked as applied yourself is never applied to again.
  Rin reads the list of applications on your employer account (the same list as
  the site's *Applications* page) when you sign in and at the start of every
  run, so jobs you applied to by hand are known too: they show as *Already
  applied* in Find jobs and in Sent, cannot be ticked, and are skipped without
  opening their form. If one slips through anyway, the site's own "You have
  already applied for this position" answer is recognised within a second or two.
- **No silent retries after Submit.** If the confirmation is not seen, the job
  waits for you.
- **A daily limit** (25 by default, change it under *Signing and answers*).
- **No anti-bot tricks.** Rin uses a normal, visible browser window and the
  site's own form. If the site rejects a submission she reports what it said.

## Where things live

| Path | Contents |
| --- | --- |
| `autonomy/eightfold/` | The whole application system (about 1,500 lines) |
| `.rin/apply/apply.sqlite3` | The queue: one row per job, with its history |
| `.rin/apply/answers.json` | Answers you gave to new questions |
| `.rin/apply/authorization.json` | Your signing name and accepted certification text |
| `.rin/apply/settings.json` | Show-browser switch, daily limit |
| `.rin/apply/match.json` | What Rin looks for: degree, experience, interests, searches, thresholds, the auto-apply switch |
| `.rin/apply/shots/` | Screenshots of filled forms and confirmations |
| `.rin/logs/apply.log` | What happened and why (never your answers) |
| `.rin/job-profile.json`, `.rin/application-settings.json` | Your imported resume and saved facts |

`autonomy/eightfold/` in one line each:

- `tenants.py` — employers and job links
- `api.py` — the careers sites' public job search
- `facts.py` — your saved facts, answers and signing authorization
- `answers.py` — question wording → answer rules
- `form.py` — reads the live form and fills fields
- `browser.py` — Rin's Chrome profile, sign-in detection, the sign-in window
- `account.py` — what the signed-in account already has: applied-or-not for one job, and every application with its status
- `match.py` — how well a posting fits you: degree/experience rules plus the local model
- `scout.py` — auto-apply: find new postings, score them, queue the matches
- `apply.py` — one application, start to finish
- `store.py` — the queue and history
- `worker.py`, `launch.py` — drains the queue; started on demand, exits when done

## Command line

Everything the Jobs page does is also available from a terminal:

```powershell
.venv\Scripts\python.exe -m autonomy.eightfold search northrop "systems engineer" --location California
.venv\Scripts\python.exe -m autonomy.eightfold apply <job link> --practice
.venv\Scripts\python.exe -m autonomy.eightfold signin lockheed
.venv\Scripts\python.exe -m autonomy.eightfold sync
.venv\Scripts\python.exe -m autonomy.eightfold fit <job link>
.venv\Scripts\python.exe -m autonomy.eightfold scout
.venv\Scripts\python.exe -m autonomy.eightfold status
```

To import a different resume or change saved facts, see
`.venv\Scripts\python.exe -m autonomy --help`.

## Troubleshooting

- **"Sign-in needed" right after signing in.** Open `.rin/logs/apply.log`. If the
  employer changed its page so Rin cannot recognise the signed-in state, the log
  says so; the detection lives in `AUTH_STATE` in `autonomy/eightfold/browser.py`.
- **A question Rin should have known.** The wording did not match a rule. Answer
  it once in *Needs you* and it is remembered; to make it a built-in rule, add a
  line to `_RULES` in `autonomy/eightfold/answers.py`.
- **A role's fit looks wrong.** Click it in *Find jobs* to see each line's
  verdict and reason, or run `python -m autonomy.eightfold fit <job link>`.
  Degree, experience and clearance wording is handled in `judge_by_rule` in
  `autonomy/eightfold/match.py`; `tests/test_eightfold_match.py` lists the
  phrasings it is known to read correctly.
- **Northrop Grumman asks you to accept its terms.** Its form ends with a
  tick-box, "I willingly accept the Terms and Conditions…". Rin treats that as
  a certification: the first Northrop application stops under *Needs you* with
  the text to read, and she ticks the box only after you accept it (once).
- **A question with several tick-boxes** (Northrop's "Ethnicity") is one
  question: Rin ticks the option that matches your saved preference, or asks
  you once and shows the options to pick from.
- **A second page after Submit.** If an employer shows a further page of the
  application after the first Submit, Rin completes and submits it the same
  way, and the job's history says so. A confirmation dialog with *Continue* is
  recognised as the confirmation. After every Submit, `.rin/logs/apply.log`
  records which buttons were on screen and whether the submit request was
  sent, and a screenshot is saved in `.rin/apply/shots/`.
- **The same question keeps coming back.** An answer you give in *Needs you*
  now takes priority over Rin's built-in answer for that exact question, so a
  form with unusual options (for example a Canadian posting) is asked once.
- **The form looks different.** Run a *Practice run* and open the screenshot.
  `tests/test_eightfold_apply.py` runs the whole flow against a local copy of the
  form structure and is the place to reproduce a change.

## What was removed, and why

The earlier application system had about sixty stacked conditions between "apply"
and the browser (review packets, per-packet certification, standing consent bound
to a hash of the whole profile, byte-exact posting and form comparisons, a
regex re-check of the model's fit verdicts). Its own records showed the result:
7,246 postings discovered, 5 apply requests, **0 submission attempts**. Any saved
setting or chat message changed the profile hash and invalidated everything.
It was hard-wired to Lockheed Martin, ran only inside the Discord bot process,
and reported every failure with the same sentence.

It was replaced rather than repaired. Also removed with it: the model-scored
"campaign" (discovery now uses the site's own search), the phone/Tailscale
sign-in viewer and phone workspace, Indeed leads, and the Discord commands
`lm`, `autoapply`, `application` and `indeed`.
