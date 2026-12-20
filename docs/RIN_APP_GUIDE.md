# Rin Control Center

Double-click **Start Rin.cmd**. It is the only launcher: jobs, voice, Discord,
Rin on your desktop, the 3D workshop, audio setup and employer sign-in are all
inside the app that opens. Opening the app does not start the microphone, load speech models, or
contact any site.

The app uses an instrument-panel look in her colours: teal for what is live, amber for what needs you, red only for faults. The ring gauges on the Dashboard turn amber and then red as a reading climbs.

## The six pages

- **Dashboard** — what Rin is doing right now, how many applications are sent,
  in progress, or waiting on you, this computer's CPU, memory, GPU and disk at a
  glance, Rin herself (bring her onto the desktop, set how lively she is, ask her
  for things; see [Rin on your desktop](rin-desktop-life.md)), her room camera
  when one is set up ([Rin's room camera](rin-room-camera.md)), and the start/stop
  controls for voice and Discord.
- **Chat** — type to Rin and read her replies. Same brain, memory and tools as
  her voice; no microphone or avatar. See
  [Rin as a companion and a right hand](rin-companion.md).
- **Jobs** — find roles at Lockheed Martin and Northrop Grumman, tell Rin to
  apply, watch her progress, and fix whatever needs you in one step. See
  [Rin: job applications](rin-autonomy.md).
- **Studio** — ask Rin for a short story video, watch it, post it to her YouTube
  channel, and see what the first day's numbers taught her. See
  [Rin's video studio](rin-studio.md).
- **Voice & audio** — microphone, speakers, speech-recognition profile, desktop
  avatar, and how talkative Rin is.
- **Activity** — session log and setup diagnostics.

## What runs, and when

| Service | Started by | What it is |
| --- | --- | --- |
| Voice | **Start** (with *Voice* selected) or **Start voice** | The conversation session and desktop avatar |
| Rin on the desktop | **Bring Rin onto the desktop** (or automatically, if you tick *Bring her out when this app opens*) | Her 3D body on your desktop, with her own behaviour. No microphone or model. **Send Rin home** or **Stop all** closes it |
| Chat | Sending your first message on the Chat page | Rin's brain and tools for typed conversation. **End chat** (or **Stop all**) closes it and frees her model from the graphics card unless voice is using it |
| Discord | **Start Discord** | Rin on Discord, plus her named automations. Optional. |
| Job applications | Asking Rin to apply (Jobs page, voice, or Discord) | A short-lived worker that fills in the queued applications and exits when the queue is empty |
| Video studio | **Make a video** on the Studio page, asking Rin for one, or (if you tick it) Rin herself | A short-lived worker that writes, films, edits, uploads and reads numbers, then exits. Shutting Rin down stops it; whatever it was doing resumes next time |
| 3D workshop | **Open 3D workshop** | The interactive model viewer |
| Room camera | Opening the app (untick *Turn it on when this app opens* to change that), or **Turn on** in the Dashboard's Room camera strip. Only where `.env` names the camera project | The depth camera's own program: who and what is in the room and how far away. No model, no graphics card. **Turn off**, **Stop all** or closing the app stops it; **Pause** keeps it running but handing out nothing |

Job applications do **not** need Discord or voice to be running.

Closing the window stops the voice session, chat, Discord, Rin's desktop body and the room camera that were started here.
Applications Rin is already sending finish on their own; use **Stop** on the Jobs
page to halt after the current one. To keep voice or Discord running with the
window closed, right-click Rin's tray icon and enable **Keep running when window
closes** (off by default each launch).

If Discord was started from a console (`.venv\Scripts\python.exe -m autonomy phone`),
the app shows it as running elsewhere and does not take control of it; stop it in
that console.

Launching **Start Rin.cmd** again brings the existing window forward instead of
opening a second one.

## Your first session

1. Open **Voice & audio** and choose your microphone and speakers/headphones. **Windows default** follows your Windows audio settings. **Refresh devices** updates the list without recording audio.
2. Choose a transcription profile and whether to show Rin's desktop avatar, then select **Save preferences**.
3. Optionally use **Measure microphone** while Rin is stopped. Follow the prompts in **Activity**: remain quiet for 4 seconds, then speak normally for 8 seconds. This local level check saves no recording and does not transcribe or upload audio. **Cancel microphone check** ends it early. Save changed device preferences before measuring.
4. Return to **Dashboard**, choose voice, and start it. Check the voice/avatar status and the Activity log while models load. An uncached speech model may need an initial download.

Use **Stop voice** to end the voice session and close its desktop avatar and
managed workshop. **Restart voice** applies saved voice settings. **Stop all**
stops voice and Discord together. Allow cleanup to complete.

## Speech recognition and privacy

The app starts speech recognition locally. A fresh app profile selects **Balanced · Large v3 Turbo** unless an explicit existing local model or CPU configuration is present, in which case **Existing configuration** preserves it. Saved app preferences take precedence on subsequent launches.

| Profile | Intended use |
| --- | --- |
| Fast · Small | A lightweight baseline for comparison. |
| Balanced · Large v3 Turbo | A useful starting point for recognition quality and speed. |
| English · Distil Large v3.5 | An English specialist to compare with Turbo on your voice. |
| Accuracy · Large v3 | The full decoder, with higher processing cost and latency. |
| Existing configuration | Your project's existing local recognizer settings. |

**Configured model** describes the selected setup before loading. Once the session reports its actual recognizer, **Active transcription** reflects that state, including a reported CPU fallback during model initialization. Activity diagnostics report whether the selected model is cached locally. Recognition quality depends on your microphone, room, and speech; compare profiles using the same phrases.

**Allow cloud transcription if local recognition fails** is off by default. Enabling it explicitly permits audio to be sent to the configured cloud transcription provider when the local recognizer fails, and may incur usage charges. Leave it off to keep transcription local. This setting controls transcription only: Rin's existing brain and text-to-speech providers are preserved and may themselves use cloud services.

## Avatar and Blender

The Dashboard's **RIN // MODEL** panel shows a still of the selected model. **Bring Rin onto the desktop** is the main button: she steps out and lives on your desktop ([what she does there](rin-desktop-life.md)). **Load live model here** instead shows her full 3D model, animated, inside the panel: drag to turn her, click her to be greeted. It is a viewer only, uses the graphics card while loaded, and **Unload** (or closing the app) releases it.

**Open 3D workshop** launches the fuller model viewer, with every action and expression, without starting a voice session. The Control Center manages this workshop and closes it when you stop voice or quit Rin.

**Open model in Blender** opens the selected authoring `.blend` through its Windows file association. Blender is an independent editing session and remains open when Rin closes, protecting unsaved authoring work. If Windows cannot open it, associate `.blend` files with Blender. See [the v6 model guide](rin-v6-model.md) for her materials, jacket joints, companion and how the model is rebuilt, and [the v5 guide](rin-v5-model.md) for the twist joints and hand controls. Editing the Blender file does not automatically export or replace the runtime model.

## Preferences, checks, and troubleshooting

Preferences are stored in `.rin/settings.json` inside this project. The app does not rewrite `.env`; service credentials and advanced settings remain there. Saved audio/profile choices are passed to Rin's next session. If you change one of those while Rin is running (microphone, speakers, speech profile, cloud fallback, avatar on/off, talkativeness, step aside), the app shows that a restart is needed; liveliness and "bring her out when this app opens" apply at once and show no such notice. A setting the app no longer recognises in `.rin/settings.json` is ignored on its own; the rest of your preferences are kept. **Refresh devices** asks Windows afresh, so a headset plugged in after the app opened appears without relaunching.

Reminders and alerts are spoken by the voice session whenever one is running. With only Chat open they appear in the Chat page, with a tray notification and a taskbar flash when that page is not in front.

**Activity → Run diagnostics** checks device capabilities, dependencies, GPU information, and local speech-model availability. It does not record audio, download a speech model, or start a conversation. Only **Measure microphone** performs the explicit level measurement.

The Activity log shows startup progress, errors, and shutdown status. **Copy log** copies the visible log for troubleshooting; **Clear view** clears this display. If an audio device is marked unavailable, reconnect it or choose another endpoint, save, and restart Rin. If the app itself cannot launch, check `.rin/app-error.log` and ensure this project's Python environment includes `requirements-avatar.txt`. Errors that happen while the app is open are appended to `.rin/logs/app.log`.

Launching a shortcut again brings the existing Control Center forward for this project/profile instead of creating a second session.
