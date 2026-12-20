"""Rin's video studio.

She writes a short story, has a cloud video model film it, edits the clips with her
own narration and captions, posts the result once you approve it, reads the first
day's numbers and lets them decide what she makes next.

    store      what exists: stories, clips, posts, numbers, spending
    settings   your choices, the video models she can use, what is still missing
    learn      first-day score, and the choice between continuing, repeating and trying
    ideas      the story itself (Rin's local model)
    video      the cloud video service (fal.ai)
    assemble   ffmpeg: clips + narration + captions + end card -> one vertical video
    youtube    sign-in, upload, numbers and comments for Rin's channel
    pipeline   the order things happen in, and what is due
    launch     the single background worker
"""
