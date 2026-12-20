# Rin on your desktop

Rin can live on your desktop as a small 3D figure: she walks along the bottom of
the screen, runs, climbs the side of a window and sits on top of it, walks along
window tops, hops down, lies around, naps, and reacts to you and to what you
open. She does this on her own; you can also pick her up, pet her, and ask her
for things.

## Bringing her out

- **Dashboard → Bring Rin onto the desktop.** She steps out in about three
  seconds. No microphone, voice session or language model is started for this.
  **Send Rin home** puts her away.
- Tick **Bring her out when this app opens** to have her appear with the app.
- Starting a **voice session** still shows her (unless you unticked *Show Rin's
  desktop avatar* on the Voice & audio page). If she is already out, the voice
  session joins the same body and leaves it running when it ends.

While she is out she costs about 7% of the graphics card and 0.9 GB of video
memory on this computer (measured before self-shadowing was added; see *What was
checked*).

## What she does on her own

| | |
| --- | --- |
| Wanders and runs | Walks to somewhere new along the floor; breaks into a run for long distances or when she feels like it |
| Climbs | Walks to the side of a window that has room on top, climbs it, steps onto the edge, walks to a spot and sits or lies there |
| Uses window tops | Strolls along the window she is on, swings her feet, looks around, hops down again |
| Rests | Sits on the floor, lies down, stretches, yawns |
| Naps | When she is tired, and when you have been away from the keyboard and mouse for four minutes; she wakes, stretches and waves when you come back |
| Notices windows | Looks at a window that opens or comes to the front, and often goes over to it or climbs onto it |
| Notices you | Waves if your pointer lingers beside her; jumps if it shoots past |
| Rides along | Sitting on a window, she moves with it; if it closes or gets covered she falls to whatever is below |

**How lively** she is has three settings (Dashboard, her right-click menu, or
the tray icon):

| Setting | She does something | Notes |
| --- | --- | --- |
| Calm | every 16–34 s, mostly small | Sleeps while a voice session waits for its wake word |
| Lively (default) | every 6–14 s, about half of it going somewhere | |
| Playful | every 3–8 s | Comes over to new windows and to you more readily |

She stops what she is doing and attends as soon as a conversation starts, and
she hides while a full-screen app (a game, a film) is in front, returning a
moment after it leaves. Untick **Step aside for full-screen apps** to keep her
on top of those.

While a voice session is only waiting for its wake word she is off duty: she
roams as above (unless set to Calm), and her companion's lens stays dim to show
she is not listening yet.

## What you can do to her

| Do this | She |
| --- | --- |
| Click her | takes it as a pat |
| Rub the pointer back and forth across her head | is petted (hearts) |
| Click her several times quickly | bounces; keep poking and she shrugs you off and walks away, grumpy for a while |
| Double-click | waves |
| Drag | is carried; let go and she falls to the window or floor below. Flick as you let go to toss her. Hold Shift to have her land lying down |
| Shake her about while carrying | gets dizzy |
| Ctrl + mouse wheel over her | grows or shrinks |
| Right-click | menu: things to ask her, how lively she is, poses, stay put / roam |

Right-click → **Pass all clicks through** makes her untouchable, for when she is
standing on something you need to click; the tray icon turns it back on.

## Asking her for things

From the Dashboard's **Ask her to** buttons, her right-click menu (**Rin, go…**),
the tray icon, or by voice in a voice session:

| Ask | By voice | She |
| --- | --- | --- |
| Explore | "go explore", "walk around" | climbs a window or wanders off |
| Come here | "come here" | walks over to your pointer and waves |
| Chase pointer | "chase my mouse", "play with me" | chases the pointer along the floor for 40 seconds |
| Climb | "climb onto a window" | climbs a window with room on top |
| Run around | "run around" | runs to the far side of the screen |
| Dance | "dance for me" | dances |
| Nap | "take a nap" | lies down and sleeps until you come back to her |
| Get down | "hop down" | jumps down from the window she is on |

"Be calm", "be lively" and "be playful" change how lively she is. The older
requests still work: "sit on a window", "lie down", "wave to me", "stay here",
"hide yourself".

## What she can and cannot see

To move about she reads, a few times a second, the position and size of your
open windows, where the pointer is, how long since you last touched the keyboard
or mouse, and a broad category for each window ("browser", "editor", "media",
"chat", "creative", "terminal"…) taken from the program's file name. She does
not read window titles into memory, does not capture the screen, and does not
see what you type. She never clicks, types or changes anything in another
program by herself; pressing a named button for you remains a separate, explicit
voice request.

In a voice session with screen awareness switched on, what she says about your
screen comes from that feature (see [the companion guide](rin-companion.md)); her
body only gets a nudge to look at, and perhaps walk over to, the window in front.

## Limits worth knowing

- A maximised window has no top to sit on (there is no room above it), so with
  everything maximised she keeps to the floor: the strip above the taskbar.
- She is drawn on top of your windows and her body catches clicks. If she is in
  the way, drag her aside, or use **Pass all clicks through**.
- She climbs a window's side and steps onto its edge; she does not understand
  tabs, buttons or anything inside a window.
- Walking along a window top needs room to stand under the top of the screen. On
  a window that is too high up she sits where she climbed on.

## Settings

| Where | Setting |
| --- | --- |
| Dashboard | Bring her out / send her home, how lively, bring her out when the app opens, step aside for full-screen apps |
| Voice & audio | Show her when a voice session starts |
| `.env` | `RIN_AVATAR_HEIGHT` (pixels, default 440), `RIN_AVATAR_FPS`, `RIN_AVATAR_SHADOWS=0` to turn off her self-shadowing if she costs too much |

## Where things live

| Piece | File |
| --- | --- |
| What she decides to do | `avatar/life.py` |
| How she moves (routes, climbing, falling, window tops) | `avatar/behavior.py`, `avatar/physics.py` |
| Windows, pointer, app categories | `avatar/environment.py`, `avatar/world.py` |
| Mouse interaction | `avatar/touch.py`, `avatar/pickup.py` |
| The desktop host | `avatar/renderer3d.py` |
| Bringing her out from the app | `rin_app/body.py`, the Dashboard in `rin_app/window.py` |
| Voice phrases | `avatar/commands.py`, `tools/avatar_control.py` |
| Her model and look | [rin-v6-model.md](rin-v6-model.md) |

## What was checked, and what was not

On 2026-12-01, on this computer, with her real desktop body:

- left alone she sat, ran to a window, climbed it, fidgeted, hopped down, walked
  along a window top, wandered; asked, she climbed, chased the pointer, napped
  and ran a lap; all at 60 frames per second;
- the app's own path (the Dashboard's button) brought her out in 3 seconds, took
  requests, and sent her home with nothing left running;
- she stepped aside by herself when a full-screen game came to the front.

Simulated only (twenty-minute runs on a synthetic desktop, plus the automated
tests): the long-run mix of activities at each liveliness level, napping when
you are away and greeting you when you return, and the rule that she never walks
on air or leaves the screen.

Not checked by anyone yet: everything done with the mouse on her (petting by
stroking, poking, tossing, shaking, Ctrl+wheel), which only you can do; her
behaviour during a real voice session, including roaming while it waits for the
wake word; two monitors; and her frame rate with self-shadowing on, because a
full-screen game was running when I reached that step. If she stutters, set
`RIN_AVATAR_SHADOWS=0`.

### Corrections on 2026-12-03

A review that replayed her real movement code against moving windows found
cases where she broke the "never on air" rule above; these are fixed and each
has a test in `tests/test_desktop_body.py`:

- A window that is dragged, closed, minimised or maximised **while she is
  walking to it or climbing it** no longer leaves her climbing empty air or
  snapping across the screen. She notices, drops, and looks at where it went.
- Clicking, stroking or asking her for something **mid-climb or mid-hop** no
  longer leaves her hovering: she comes down first, then does what was asked.
- Anything that leaves her with nothing underneath (the tray's *Move to* Top
  Left / Center / Cursor, a seam between monitors) ends in a fall to the floor
  instead of standing in the air. Picking the same *Move to* place twice works.
- Side-by-side monitors whose bottoms are at different heights are separate
  floors; she stays on her own instead of running across at the wrong height.
- She only lies down or dozes on a window top when there is room; otherwise she
  shuffles along to where there is, or stays sitting.
- She stands up before setting off (no more sliding along while still getting
  up), and chasing your pointer no longer lurches to a stop each second.
- Hops, the startle jump and the celebration bounce now actually leave the
  ground (the window used to follow her feet up and cancel them), and the hop
  starts from standing with a visible crouch.
- Stroking works when she sits on the floor or lies down (the zone follows her
  outline, not the top of her window); she waves at a parked pointer once, not
  every half minute; **Quit desktop body** in the tray no longer brings her
  straight back.

These were measured in simulation and in the hidden renderer only. A full-screen
game was in front again, so nothing was drawn on your screen: how the new hop
and the stroke zone look and feel is yours to judge. The hop row in
[the v6 model guide](rin-v6-model.md) predates this change.
