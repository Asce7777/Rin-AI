"""Timers use the same durable, user-scoped delivery as reminders."""
import math
import time


def set_timer(seconds: int, *, user_id: str = "", surface: str = "local") -> str:
    from config import DEFAULT_USER_ID
    from runtime.agenda import get_reminder_store

    if isinstance(seconds, bool):
        raise ValueError("Choose a timer between one second and 30 days.")
    try:
        duration = float(seconds)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Choose a timer between one second and 30 days.") from error
    if not math.isfinite(duration) or not duration.is_integer() or not 1 <= duration <= 30 * 86400:
        raise ValueError("Choose a timer between one second and 30 days.")
    seconds = int(duration)
    if seconds % 3600 == 0:
        amount, unit = seconds // 3600, "hour"
    elif seconds % 60 == 0:
        amount, unit = seconds // 60, "minute"
    else:
        amount, unit = seconds, "second"
    label = f"{amount} {unit}{'' if amount == 1 else 's'}"
    get_reminder_store().add_reminder(
        user_id=user_id or DEFAULT_USER_ID, text=f"Your {label} timer is done.",
        due_ts=time.time() + seconds, surface=surface,
    )
    delivery = " I'll send you a DM when it's done." if surface.startswith("discord:") else ""
    return f"Timer set for {label}.{delivery}"
