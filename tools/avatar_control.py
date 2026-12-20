"""Small validated presentation tool. It grants no computer automation access."""
from avatar.presentation import POSITIONS
from avatar.behavior import ANIMATIONS
from avatar.settings import Settings
from avatar.transport import AvatarClient
from tools.registry import ToolDefinition, ToolSchema


def control(args, ctx):
    if ctx.surface != "local":
        raise ValueError("The desktop avatar is controlled from Rin's local conversation")
    settings = Settings.from_env()
    if not settings.enabled:
        raise ValueError("The desktop avatar is disabled")
    client = AvatarClient(settings)
    try:
        action = args.get("action", "status")
        result = client.request(action, **{k: v for k, v in args.items() if k != "action"})
        return {"action": action, **result}
    finally:
        # A control client must not reset an active conversation's mouth/phase.
        client.disconnect()


def summarize(result):
    action = result.get("action")
    desktop = result.get("desktop", {})
    if action == "status":
        if not result.get("connected"):
            return "My avatar is waiting for VTube Studio to reconnect."
        if desktop.get("error"):
            return f"My model is connected, but the desktop display needs attention: {desktop['error']}."
        return f"My {result.get('model', '')} avatar is connected"+(" and resting on a surface." if desktop.get("attached") else ".")
    if action == "move":
        return f"Moving to the {desktop.get('position', 'bottom-right').replace('-', ' ')}."
    return {"show": "I'm visible again.", "hide": "Hiding my avatar.",
            "resize": f"Setting my avatar to {desktop.get('height', 440)} pixels tall.",
            "roam": "I'll move around gently." if desktop.get("roam") else "I'll stay here.",
            "expression": "Changed my expression.", "gesture": "Here you go.",
            "interaction": "You can click and drag me." if result.get("interactive") else "My body passes all clicks through.",
            "animate": f"Playing my {result.get('animation', 'requested')} animation.",
            "perch": "I'm climbing onto that window ledge.",
            "activity": {"explore": "Off to explore.", "wander": "Going for a walk.", "dash": "Running a lap.", "climb": "Climbing onto a window.",
                         "come": "Coming over.", "play": "Catch me if you can. Move your pointer.", "dance": "Dancing.", "nap": "Taking a nap.",
                         "wake": "I'm up.", "down": "Hopping down.", "sit": "Sitting down.", "lie": "Lying down."}.get(result.get("activity"), "On it."),
            "liveliness": f"I'll be {result.get('liveliness', 'lively')} on your desktop.",
            "surfaces": f"I found {len(result.get('surfaces', []))} exposed window ledges.",
            "hotkey": "Playing that model animation.", "model_expression": "Changed the model expression."}.get(action, "Avatar updated.")


def register_avatar_tools(registry):
    if not Settings.from_env().enabled:
        return
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="avatar_control",
            description=("Control your local desktop body: move, show/hide, resize, idle exploration, "
                         "temporary facial expression, or nod/shake/tilt. In native3d mode animate supports "+", ".join(sorted(ANIMATIONS))+". "
                         "For move, optional speed is pixels/second: 180 for walking, 450 for running. "
                         "wave/stretch/pet adapt to the current sitting or lying pose; sit_* and lie_* play specific resting gestures. "
                         "interaction with enabled true/false turns native3d mouse pickup and clicking on/off. "
                         "perch climbs to an exposed window ledge then sits/lies/sleeps/inspects; surfaces lists available ledges with window_id. "
                         "activity with name explore|wander|dash|climb|come|play|dance|nap|wake|down sends you off to do that yourself "
                         "(play chases the user's pointer; come walks over to it). liveliness with name calm|lively|playful sets how much you do unprompted. "
                         "Status reports renderer and available animations. In vts mode use only discovered exact hotkey/model_expression names. "
                         "Does not operate other applications. Use only when the user requests avatar changes."),
            args_schema={"type": "object", "properties": {
                "action": {"type": "string", "enum": ["status", "move", "show", "hide", "resize", "roam", "expression", "gesture", "hotkey", "model_expression", "animate", "perch", "surfaces", "interaction", "activity", "liveliness"]},
                "position": {"type": "string", "enum": sorted(POSITIONS)},
                "monitor": {"type": "integer", "minimum": 0, "maximum": 15},
                "height": {"type": "integer", "minimum": 180, "maximum": 1000},
                "speed": {"type": "number", "minimum": 40, "maximum": 700},
                "enabled": {"type": "boolean"}, "active": {"type": "boolean"},
                "duration": {"type": "number", "minimum": 0.1, "maximum": 30},
                "pose": {"type": "string", "enum": ["sit", "lie", "sleep", "inspect"]},
                "window_id": {"type": "string", "maxLength": 32},
                "name": {"type": "string", "maxLength": 200,
                         "description": "Expression: neutral, attentive, curious, amused, concerned, surprised, sleepy, proud, affectionate, excited. Gesture: nod, shake, tilt. Animate: an advertised native3d animation. Otherwise exact discovered model hotkey/expression."},
            }, "required": ["action"], "additionalProperties": False},
            side_effects=True,
        ), handler=control, summarize=summarize))
