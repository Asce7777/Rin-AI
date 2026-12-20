"""One real configured local-brain -> Azure -> speaker -> current avatar smoke test.

No microphone or private conversation is read, and no memory is written. The
test asks only for a short greeting. API credentials stay inside the normal
application configuration. Run explicitly; this plays a brief spoken greeting.
"""
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import json,os,sys,threading,time,queue
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT/'.env')
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from avatar.settings import Settings
from avatar.native import NativeService
from avatar.presentation import Presentation
from avatar.transport import HostTransport,AvatarClient
from avatar.renderer3d import View
from avatar.model import current_model
from avatar import runtime
SPEC,MODEL=current_model()
OUT=ROOT/'.test_runs/rin-brain';OUT.mkdir(parents=True,exist_ok=True)
settings=replace(Settings.from_env(),enabled=True,renderer='native3d',port=0,directory=OUT/'auth')
app=QApplication([]);app.setQuitOnLastWindowClosed(False)
service=NativeService(settings);presentation=Presentation(440);stop=threading.Event()
transport=HostTransport(settings,service,presentation,stop);transport.start()
client=AvatarClient(replace(settings,port=transport.socket.getsockname()[1]));runtime._client=client
view=View(settings=settings,presentation=presentation,service=service,stop=stop,offscreen=True)
executor=ThreadPoolExecutor(max_workers=1);cancel=threading.Event()
report={'errors':[],'model':SPEC['id'],'asset_sha256':SPEC['sha256'],'maximum_visible_mouth':0,'render_samples':0,'phases':[]}
state={'done':False,'started':time.monotonic(),'future':None,'exit':1}

def run_turn():
    from brains.bootstrap import build_brain_knobs_from_config
    from brains.orchestrator import build_chat_callers
    from brains.prompts import rin_system_prompt_native
    from runtime.streaming_tts import StreamingSentenceCallback,StreamingTTSConfig
    from tts_backend import TTS
    from audio.playback import play_wav
    from audio import visemes
    knobs=build_brain_knobs_from_config();report['brain_model']=knobs.local_model_name
    callers=build_chat_callers(knobs=replace(knobs,fallback_to_cloud=False))
    tts=TTS();audio_queue=queue.Queue();audio_done=threading.Event()
    clip_count=[0];events=[0]
    def playback():
        while not audio_done.is_set() or not audio_queue.empty():
            try:path=audio_queue.get(timeout=.05)
            except queue.Empty:continue
            try:
                client.set_phase('speaking');events[0]+=len(visemes.get(path));play_wav(path,cancel);clip_count[0]+=1
            finally:
                visemes.forget(path)
                candidate=Path(path).resolve()
                if candidate.is_relative_to((ROOT/'cli_tts').resolve()):candidate.unlink(missing_ok=True)
        client.set_phase('idle')
    thread=threading.Thread(target=playback,daemon=True);thread.start()
    cb=StreamingSentenceCallback(synthesize_fn=tts.synthesize_to_file,audio_queue=audio_queue,config=StreamingTTSConfig(avatar_reactions=True,drain_timeout_s=35),cancel_flag=cancel.is_set)
    client.set_phase('processing');began=time.monotonic()
    try:
        result=callers.local([{'role':'system','content':rin_system_prompt_native()},{'role':'user','content':'Please say exactly one brief, friendly greeting of at most twelve words to test your desktop avatar. Do not call tools.'}],on_sentence=cb)
        cb.finish();audio_done.set();thread.join(timeout=30)
        if thread.is_alive():raise TimeoutError('Playback did not finish')
        report.update(brain_returned_text=bool(result.content.strip()),audio_clips=clip_count[0],azure_viseme_events=events[0],synthesis_failures=cb.synthesis_failures,turn_seconds=round(time.monotonic()-began,2),reply_words=len(result.content.split()))
    finally:audio_done.set();client.cancel_audio();client.set_phase('idle')

def finish(error=None):
    if state['done']:return
    state['done']=True
    if error:report['errors'].append(str(error))
    report['errors']+=getattr(view.page(),'js_errors',[])
    report['final_mouth']=service.motion.status()['mouth_open']
    report['ok']=not report['errors'] and report.get('brain_returned_text') and report.get('audio_clips',0)>0 and report.get('azure_viseme_events',0)>0 and report['maximum_visible_mouth']>.05 and report['final_mouth']==0
    state['exit']=0 if report['ok'] else 1
    (ROOT/'docs/rin-v4-brain-check.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report),flush=True)
    cancel.set();runtime._client=None;client.disconnect();transport.close();service.stop();executor.shutdown(wait=False,cancel_futures=True)
    view.tray.hide();view.touch.shutdown()
    if view.scene_events:view.scene_events.close()
    view.close();QTimer.singleShot(100,app.quit)

def sample():
    if state['done']:return
    phase=service.motion.status()['phase']
    if phase not in report['phases']:report['phases'].append(phase)
    def got(raw):
        try:
            info=json.loads(raw or '{}');report['render_samples']+=1
            report['maximum_visible_mouth']=max(report['maximum_visible_mouth'],info['face']['mouthOpen'])
            report['render_stats']=info['renderStats']
            if not info.get('finite'):finish('Invalid rendered skin')
        except Exception as error:finish(error)
    if view.ready:view.page().runJavaScript('JSON.stringify(window.rin.diagnostics())',got)
    future=state['future']
    if future and future.done():
        try:future.result();QTimer.singleShot(300,finish)
        except Exception as error:finish(error)
    else:QTimer.singleShot(50,sample)

def poll():
    if state['done']:return
    if view.ready:
        presentation.command('roam',{'enabled':False});state['future']=executor.submit(run_turn);sample()
    elif getattr(view.page(),'js_errors',[]):finish('Avatar failed to initialize')
    else:QTimer.singleShot(200,poll)
QTimer.singleShot(200,poll);QTimer.singleShot(180000,lambda:finish('Timed out'))
app.exec()
raise SystemExit(state['exit'])
