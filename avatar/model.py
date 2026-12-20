"""Public asset selection shared by the desktop host and diagnostics."""
import json
from avatar.settings import ROOT
ASSETS=ROOT/'assets/rin'
def current_model():
    manifest=ASSETS/'design/runtime-model.json'
    spec=json.loads(manifest.read_text(encoding='utf-8'))
    asset=(ASSETS/'web'/spec['url']).resolve()
    if not asset.is_relative_to(ASSETS.resolve()) or asset.suffix!='.glb' or not asset.is_file():
        raise ValueError('Invalid or missing Rin model asset')
    return spec,asset
