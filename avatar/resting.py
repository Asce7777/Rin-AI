"""Shared pose/contact contracts; Python and WebGL use the same categories."""
SITTING={"sit","floor_sit","inspect","sit_wave","sit_kick","sit_stretch","sit_giggle"}
LYING={"lie","sleep","lie_wave","lie_kick","lie_stretch","lie_peek"}
EXTRA_ANIMATIONS={"held","pet","floor_sit","sit_wave","sit_kick","sit_stretch","sit_giggle","lie_wave","lie_kick","lie_stretch","lie_peek"}


def rest_pose(action):
    return "sit" if action in SITTING else "lie" if action in LYING else "idle"


def contact_anchor(action):
    if action=="floor_sit":return .96
    return .755 if action in SITTING else .955 if action in LYING else .971


def headroom_ratio(action):
    return .35 if action in LYING else .63 if action in SITTING else .89
