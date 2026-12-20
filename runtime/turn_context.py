"""Keep shared user state consistent across concurrent text and voice turns."""
from functools import wraps


def contextual_turn(fn):
    @wraps(fn)
    def wrapped(*, state, response_mode=None, reminder_surface=None, **kwargs):
        if response_mode is not None and response_mode not in {"voice", "text"}:
            raise ValueError("response_mode must be voice or text")
        if reminder_surface is not None and not reminder_surface.strip():
            raise ValueError("reminder_surface must not be empty")
        # Voice and Discord text can share the same RuntimeState. Only one
        # turn may consume a pending confirmation or change settings at a time.
        with state._turn_lock:
            previous_mode = state.response_mode
            previous_surface = state.reminder_surface
            previous_private = state.turn_private
            previous_tone = state.current_tone
            if response_mode is not None:
                state.response_mode = response_mode
            if reminder_surface is not None:
                state.reminder_surface = reminder_surface
            try:
                # A state can be shared by voice and text. A voice caller's
                # cached tone belongs to that utterance, not a later DM.
                if "text" in kwargs:
                    from runtime.conversation_manager import detect_emotional_tone
                    state.current_tone = detect_emotional_tone(kwargs["text"]).name
                return fn(state=state, **kwargs)
            finally:
                state.response_mode = previous_mode
                state.reminder_surface = previous_surface
                state.turn_private = previous_private
                state.current_tone = previous_tone
    return wrapped
