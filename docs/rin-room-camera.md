# Rin's room camera

Rin can see the room she is in through the OAK-D Pro depth camera. The camera is
its own project (the folder `Oak Project`, next to this one) with its own program
and its own Python environment. Rin does not copy anything from it: one line in
`.env` says where it is, and everything else follows from that folder.

    RIN_PERCEPTION_HOME=C:\Users\User\Documents\Oak Project

Remove that line and Rin has no camera: no tools, no panel on the Dashboard,
nothing started.

## What Rin gets from it

- **Who and what is in view, and how far away.** People, chairs, screens and the
  other things the camera's detector knows, each with a distance and a direction.
- **Depth without a name.** How near the nearest surface is in seven directions
  across what the camera faces: a wall or a shelf has no name and is in the way
  all the same. This is the slot a radar will later add to.
- **Who it is, for faces she was shown.** A person whose face was enrolled is
  listed by name. Everybody else is "a face the camera does not know".
- **A photo on request.** When you ask what she sees, she takes a photo and has
  her own local vision model describe it.

These reach her in three ways:

| | What | When |
| --- | --- | --- |
| A line in her prompt | "ROOM CAMERA: One person is in view, 0.8 m away… Nearest surface: 0.7 m" | Every voice and typed turn while the camera is on. Background awareness; she is told to mention it only when it matters |
| Tools | `check_room`, `look_through_camera`, `remember_face`, `forget_face` | When you ask ("is anyone here?", "what do you see?", "remember my face") |
| Spoken notices | "Welcome back.", somebody the camera does not know coming in, a fault of the camera | Voice sessions only, and only while she is awake (asleep, waiting for her wake word, she says only urgent things) |

## Turning it on and off

The Dashboard has a **Room camera** strip (only when the `.env` line is there):

- **Turn on / Turn off** starts and stops the camera program. The app owns it:
  closing the app, **Stop all** and **Shut down Rin** stop it too.
- **Pause / Resume** is the camera program's privacy mode. While paused it hands
  out nothing about the room: no measurements, no photos, no names.
- **Turn it on when this app opens** is ticked by default.

A camera program you started by hand (`python -m camera run` in the camera
project) is used as it is and left running when the app closes; the strip says so.

## Teaching her your face

Sit in front of the camera, within about 1.5 m, alone in the picture, looking at
it, and say or type **"Rin, remember my face"**. It takes a few seconds. Or, in
the camera project: `python -m camera face add Nathan` (and `face list`,
`face forget Nathan`).

Use the name Rin knows you by (`RIN_USER_ID`), so that she recognises her owner:
that is who gets "Welcome back." after being away for ten minutes or more.
A different name can be set with `RIN_PERCEPTION_OWNER`.

What is stored is a list of numbers per face (`data/faces.json` in the camera
project), never a photo.

**A face is not a key.** A name says who is in view of the camera. It never says
who is speaking or typing, it unlocks nothing, and Rin is told so wherever a name
reaches her. Who may use her tools is decided the way it always was.

## What stays on this computer

- Photos never leave it. `look_through_camera` refuses to hand a photo to a
  model that is not on your own machines.
- The camera tools work from voice and typed chat on this computer only. Asked
  over Discord, they refuse.
- The sentence about the room is text in Rin's prompt, and so is what `check_room`
  answers. If a turn is answered by the cloud model (chat mode `auto` or `cloud`,
  or the cloud fallback), that text goes to that provider with the rest of the
  prompt, like her screen context does. Set `RIN_CHAT_MODE=local` and
  `RIN_BRAIN_FALLBACK_TO_CLOUD=0` to keep it local.

## Settings

All optional, in `.env`:

| Setting | Meaning |
| --- | --- |
| `RIN_PERCEPTION_HOME` | The camera project's folder. The one setting that is needed |
| `RIN_PERCEPTION_OWNER` | The name your face is enrolled under, if it is not your `RIN_USER_ID` |
| `RIN_PERCEPTION_FACES=0` | Leave out `remember_face` and `forget_face` |
| `RIN_PERCEPTION_MOUNT=1` | The camera sits on a motor mount and Rin may turn it: adds `move_camera` |
| `RIN_PERCEPTION_URL`, `RIN_PERCEPTION_TOKEN` | A camera program on another machine, instead of the one in the folder |
| `RIN_PERCEPTION_VISION_URL` and friends | A different local model for describing photos (see the camera project's `integrations/rin/README.md`) |

The camera's own settings (frame rate, face thresholds, the depth scan) are in the
camera project: `config/camera.example.toml` lists them.

## Not built yet

- **The mount.** The camera project can follow a person with a pan/tilt mount and
  Rin has a tool for it, but only against a simulated mount: there is no motor
  yet. When the frame is built, set its driver in the camera project's
  `config/camera.toml` and `RIN_PERCEPTION_MOUNT=1` here.
- **Radar.** The scene has a place for it (`obstacles.sources`, `status.radar`);
  nothing reads a radar yet.
- **A drone or a robot.** Nothing here moves anything. What Rin has is the
  perception such a thing needs: where people and obstacles are, in metres, in a
  fixed frame (x forward, y left, z up).

## Where the code is

| | |
| --- | --- |
| `runtime/room_camera.py` | Finds the camera project, loads its plugin, makes the prompt line and the notices |
| `rin_app/camera.py` | The app's switch: starts, watches, pauses and stops the camera program |
| `Oak Project/integrations/rin/rin_perception_tools.py` | The tools themselves, and the wording of everything the camera tells Rin |
| `Oak Project/docs/rin_integration.md` | The camera program's side: its HTTP API and what each field means |
