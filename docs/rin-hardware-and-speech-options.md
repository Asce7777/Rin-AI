# Rin: microphone, transcription, and a small physical companion

Research checked October 27, 2026. Prices are USD before tax/shipping. Exact
manufacturer prices are marked; ranges are planning allowances, not live quotes.
No hardware was purchased, microphones recorded, or paid transcription calls
made for this comparison. Accuracy and latency still need your voice and room.

Your stated preference is **across-the-room, hands-free audio, with local STT
first and optional cloud fallback**. That favors an AEC speakerphone or array
placed toward the conversation area. The tiny robot remains a possibility,
not a committed hardware purchase or completed integration.

## Recommended order

1. Verify Rin is opening the intended headset input and compare a short clean
   recording with Rin's transcript. A different model cannot recover syllables
   the capture/VAD pipeline has already removed.
2. Prioritize a USB speakerphone with acoustic echo cancellation (AEC), or an
   AEC array with its playback routed correctly. Place it toward where you
   actually speak, away from PC fans, walls, and vibrating surfaces. Across-room
   success must be measured at your actual distance; no range is guaranteed.
3. Benchmark a larger local Whisper model using the same recordings before
   replacing the current recognizer. Keep cloud transcription an explicit option.
4. Prototype a stationary screen/camera companion whose brain remains on the PC.
   Add remote audio after the face and camera work reliably; add motors later.

## What this project already provides

At the start of this review, local STT was `faster-whisper` with `small`, CUDA,
float16, beam size 1. The optional cloud path used OpenAI Realtime transcription.
Capture uses 16 kHz mono audio, WebRTC VAD, onset pre-roll, and continuation logic.
`audio/microphone.py` implements rumble/noise reduction; its docstring explicitly
says it is **not echo cancellation**. Barge-in thresholds reduce false triggers
but do not remove Rin's voice from the microphone signal.

Speech-to-text answers **what was said**. `voice/recognizer.py` separately handles
**who spoke**. Better STT does not automatically fix speaker identity. A new mic,
stronger processing, or different room can warrant fresh enrollment/calibration.
Do not lower identity thresholds just to make a new microphone pass.

The existing `avatar/transport.py` sends authenticated loopback UDP state and
mouth envelopes. It deliberately does not transport microphone recordings or
conversation text. `robot/transport.py` is currently a mock actuator interface
with arm/takeoff/goto methods; it is not a remote audio/video implementation.

## External microphone choices

| Situation | Candidate | Optional budget | Why it fits / main tradeoff |
| --- | --- | --- | --- |
| Simplest hands-free trial; place it nearer the conversation area | [Jabra Speak2 55](https://www.jabra.com/business/speakerphones/jabra-speak-series/jabra-speak2-55) over USB | $150–200 allowance; regional quote needed | Manufacturer specifies four microphones, full duplex, and AEC. Use it for both input and Rin's playback. Wider pickup also hears more of the room; test your actual across-room position. |
| Experiment with far-field pickup and later reuse it in a robot base | [Seeed ReSpeaker XVF3800 USB 4-Mic Array](https://www.seeedstudio.com/ReSpeaker-XVF3800-USB-Mic-Array-p-6488.html) | Manufacturer listing checked: $60.99 for the selected board; speaker/enclosure extra | USB, onboard AEC/beamforming, and configurable processing. More integration than a speakerphone; not a ready-made speaker. |
| Optional alternative only if you return to close desk use | [Samson Q2U](https://samsontech.com/products/microphones/usb-microphones/q2u/) USB/XLR dynamic cardioid | $60–100 mic allowance; $20–40 for a convenient arm if needed | USB avoids an audio-interface purchase. Directional pickup and close placement favor your voice. It has headphone monitoring but does not suit your stated across-room goal or provide AEC for separate speakers. |
| Spend nothing first | Keep the current headset and isolate capture issues | $0 | Confirm the actual input, listen for clipped/quiet syllables, compare processing settings, and re-test before buying. |

For a close mic, start roughly 10–15 cm from your mouth, a little off-axis to
reduce plosives, with a windscreen. Adjust placement and gain using actual
recordings. Proximity and pickup pattern matter more than the word “dynamic”:
turning down gain alone reduces both voice and background noise. A boom arm is
useful because it keeps distance consistent and avoids keyboard vibration.

Run the speakerphone or array as **both** the recording and playback device.
AEC needs the playback reference corresponding to the sound reaching the mic;
buying an AEC mic while playing Rin through unrelated PC speakers can defeat
that benefit. XMOS documents the need for a reference signal and convergence
time in its [XVF3800 hardware guide](https://www.xmos.com/documentation/XM-014888-PC/html/modules/fwk_xvf/doc/user_guide/02_setting_up_the_hardware.html).
Seeed documents [external speaker connections and USB playback](https://wiki.seeedstudio.com/respeaker_xvf3800_faq/).

The XVF3800's processed channels should be compared with your own audio; there
is no universally best channel in all rooms. Start with Rin's extra DSP off or
standard when evaluating hardware-processed input, then compare against the
current setting. Stacking several noise suppressors/AGCs can damage soft speech.
Seeed's [setup and controls](https://wiki.seeedstudio.com/respeaker_xvf3800_introduction/)
describe the available hardware processing. Manufacturer pickup-distance claims
are not guarantees of transcription accuracy in your room.

The Q2U lists native 44.1/48 kHz capture while Rin consumes 16 kHz. Check that the
selected Windows audio backend can open or resample the device correctly; if
not, a capture/resampling adapter is needed. A USB plug alone does not establish
that this exact pipeline has been tested.

## Transcription improvements and alternatives

| Option | Fit for Rin | Main tradeoff / implementation work |
| --- | --- | --- |
| Keep `small`, fix capture/device/VAD first | Lowest effort; preserves local privacy and current behavior | Model errors may remain, but this establishes whether the bottleneck is actually STT. |
| `large-v3-turbo` in faster-whisper | First local quality candidate to compare | Same backend family, larger download and VRAM demand; measure contention with Rin's brain, vision, and avatar. |
| `distil-large-v3` for English | Second local speed/quality candidate | Supported by faster-whisper; still needs measured short-turn and uncommon-name accuracy. |
| NVIDIA `parakeet-tdt-0.6b-v3` | A different local recognizer worth a controlled comparison | New adapter/dependencies. NVIDIA's card covers 25 languages and lists Linux as the supported/preferred OS; do not promise a drop-in Windows install. |
| OpenAI `gpt-transcribe` | Cloud candidate matching Rin's committed-turn workflow | Decodes after commit; needs internet, paid audio submission, model/event validation, and session-context handling. |
| OpenAI `gpt-live-transcribe` | Candidate if partial live text and streaming latency matter | Streams text before final commit; higher listed cost. The current runtime waits for a final turn, so partial text alone will not automatically speed replies. |
| Deepgram Flux | Candidate if turn-taking is the main frustration | New provider adapter and event mapping. Its integrated end-of-turn logic must become a deliberate owner of endpointing rather than fighting Rin's existing VAD/continuation logic. |

The upstream [faster-whisper documentation](https://github.com/SYSTRAN/faster-whisper)
shows CUDA/CPU quantization options and distillation support; its
[model mapping](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/utils.py)
includes `large-v3-turbo`. NVIDIA's [Parakeet v3 model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
documents input requirements and deployment options. Their published benchmarks
do not establish which is best for your headset, accent, names, or GPU workload.

There is a cloud maintenance deadline: OpenAI lists `gpt-4o-mini-transcribe`
among models shutting down **February 26, 2027**. Its old Realtime beta interface
was already removed on May 12, 2026. See [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations).
The [GA migration guide](https://developers.openai.com/api/docs/guides/realtime#beta-to-ga-migration)
requires removing `OpenAI-Beta: realtime=v1`; changing only a model name is not
a complete compatibility check.

The current [OpenAI transcription guide](https://developers.openai.com/api/docs/guides/realtime-transcription)
documents 24 kHz PCM, explicit audio commits, and final transcript events for
both candidates. `gpt-transcribe` uses earlier transcribed turns as context;
reconnect/reset behavior therefore deserves attention when switching speakers
or privacy modes. [Deepgram Flux's guide](https://developers.deepgram.com/docs/flux/quickstart)
uses `/v2/listen`, recommends 16 kHz raw audio and 80 ms chunks, and exposes
turn events that require a different adapter.

| Cloud model | Listed USD per audio minute | 30 audio minutes/day × 30 days |
| --- | ---: | ---: |
| OpenAI `gpt-transcribe` | $0.0045 | $4.05 |
| OpenAI `gpt-live-transcribe` | $0.017 | $15.30 |
| Deepgram Flux English | $0.0065 promotional | $5.85 |
| Deepgram Nova-3 monolingual streaming, a simpler STT alternative | $0.0048 promotional | $4.32 |

Rates from [OpenAI pricing](https://developers.openai.com/api/docs/pricing) and
[Deepgram pricing](https://deepgram.com/pricing), checked on the date above.
Totals are arithmetic examples, exclude LLM/TTS/vision and taxes, and assume
900 billed audio minutes. Sending continuous room audio can change the bill
substantially. Confirm the chosen provider's billing and retention settings
before enabling it. Local STT avoids per-minute API charges but uses PC resources.

### A useful comparison, before changing defaults

Use the same 20–30 short recordings for every candidate: normal sentences,
“Rin,” personal vocabulary, numbers, “yes/no,” soft speech, a pause mid-thought,
keyboard/fan noise, and interruptions during Rin playback. Keep recording local
until intentionally testing a cloud provider. Compare:

- Word errors and missing first/last words against a human transcript.
- Wrong or dropped names/numbers and incorrect command execution.
- End of speech to final transcript, then to first audible reply; include VAD
  and continuation delay, not just model decode time.
- False turns on silence or Rin's voice, and missed real interruptions.
- GPU memory and response time while the normal avatar and brain are running.

Choose the smallest/least costly candidate meeting those targets. A larger
beam or more aggressive filtering can improve one metric while worsening
latency or short replies. Do not assume every error is fixed by changing STT.

## A tiny Rin screen-and-camera companion

The practical design is a **thin client for the same Rin session**: the PC owns
conversation state, memory, tools, STT, vision, and TTS; the device supplies
sensors and presents expressions/audio. This gives continuity of her persona
and state without requiring a large AI model inside the tiny enclosure.

```mermaid
flowchart LR
    C[Camera snapshots] --> G[Authenticated media gateway on PC]
    M[Microphone + playback-reference AEC] --> G
    G --> R[Existing Rin session, memory, tools, STT and vision]
    R --> G
    G --> S[Device speaker]
    G --> F[Expression, gaze and mouth state]
    F --> D[Tiny display with local 2D face animation]
```

This is a proposed architecture, not an implemented network feature. Keep the
existing loopback avatar channel local; a new gateway should authenticate a
paired device, bound message size/rate, and adapt its own network timestamps.
The current same-PC monotonic timestamps cannot be compared directly across
machines. A remote client should never receive API keys or the memory database.

### Build choices

| Prototype | Optional budget | Best use / limitation |
| --- | --- | --- |
| Spare phone in a small enclosure/stand | $0–30 beyond a phone you already own | Prove face, mic, speaker, and camera interactions together before buying boards. A browser client still needs development and HTTPS permissions. |
| Pi Zero 2 W + small SPI display + camera | Approximately $100–170 complete basic bench prototype | Familiar Linux/Python environment, local 2D expressions, Wi-Fi. This allowance uses simple audio first; an AEC array can add roughly $60 plus accessories. |
| ESP32-S3 audiovisual board | Approximately $60–120 prototype allowance, vendor quote needed | Smaller/lower-power firmware route; more work on buffering, networking, drivers, and pin allocation. Do not run Rin's current Python AI stack on it. |

For the Pi version, a concrete starting bill of materials is:

| Part | Purpose | Price basis / compatibility |
| --- | --- | --- |
| [Raspberry Pi Zero 2 W](https://www.raspberrypi.com/products/raspberry-pi-zero-2-w/) | Wi-Fi client and media/display control | Manufacturer advertises $15; 65 × 30 mm, 512 MB RAM. Reseller availability/price may differ. |
| [Adafruit 1.69-inch ST7789 TFT](https://www.adafruit.com/product/5206) | 280 × 240 color expressions over SPI | Manufacturer $17.50; breakout is about 46 × 37 mm. Published Raspberry Pi library support. |
| [Raspberry Pi Camera Module 3](https://www.raspberrypi.com/products/camera-module-3/) | Autofocus snapshots for vision | From $25. The Zero requires its narrow camera ribbon cable; the standard supplied cable does not fit. |
| microSD, Zero camera cable, GPIO header/wires, USB OTG adapter, enclosure | Boot/storage and assembly | Allow $20–40 together; verify header and connector clearance before enclosure design. |
| Simple USB audio device + small active speaker, or integrated USB speakerphone | Initial mic/playback | Allow $15–30 for basic audio; begin with push-to-talk or muted capture during playback until AEC is proven. |
| Regulated USB supply | Bench power | Allow $10–15; provision enough current for Pi, display, camera and audio together. |

The Zero's 512 MB RAM is a reason to render simple eyes/mouth locally, or use
small prerendered face sprites from Rin's Blender model. It is not a target for
the full desktop GLB and its large textures. A 2D face can still share her actual
expression, gaze, blink, and mouth timing. Target 20–30 display updates per
second, then measure; these are design targets, not verified performance.

The [ESP32-S3-Korvo-2](https://www.espressif.com/en/dev-board/esp32-s3-korvo-2-en)
is a documented audiovisual reference with two microphones, camera/LCD support,
and JPEG handling. Verify the exact mainboard/LCD/camera bundle before purchase.
Espressif's [audio front end](https://docs.espressif.com/projects/esp-sr/en/latest/esp32s3/audio_front_end/README.html)
supports AEC and explicitly distinguishes mic channels from a playback-reference
channel. It is a better design reference for a small full-duplex device than
independently wiring arbitrary mic, amplifier, camera, and display modules.

### Integration milestones

1. **Face only:** send allowlisted `phase`, `expression`, `gaze`, `blink`, and
   `mouth_open` state to a desktop simulator, then the device. On connection loss,
   show disconnected/idle and close the mouth instead of replaying stale speech.
2. **Camera on request:** send a bounded JPEG when asked “what do you see?” and
   pass it through the existing image-analysis path. Start with 640 × 480;
   limit request rate and image size. Keep capture visible and use a shutter or
   indicator. Continuous video inference is unnecessary for the first build.
3. **Remote audio:** deliver microphone PCM to an input adapter and Rin's actual
   TTS output to the device. Drive mouth animation from device playback time so
   network delay does not visibly desynchronize speech. Keep only one active
   turn owner and one audible output surface during handoff.
4. **Reliable power and recovery:** test Wi-Fi loss/reconnect, sleep/resume,
   device unplug, mute, and host restart. Start tethered; add a suitable USB
   power bank after measuring actual load. Battery runtime should be calculated
   from measured watts and usable watt-hours, not cell mAh alone.
5. **Optional motion later:** one or two small expressive servos are a separate
   iteration. Use a suitable motor supply, physical limits, and a local watchdog
   that stops motion when communication fails. The drone-oriented mock methods
   are not a ready-made controller for a desk companion.

For your preference, the first hardware trial should be an AEC speakerphone
or array in the intended speaking area. Compare returnable hardware with the
existing headset using the same phrases and distances. Keep local STT primary;
only enable cloud fallback deliberately. The screen/camera companion can then
reuse the same session without depending on a premature full robot build.
