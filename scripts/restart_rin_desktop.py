"""Restart only Rin's authenticated local desktop host after an asset update."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    from avatar.settings import Settings
    from avatar.transport import AvatarClient
    from avatar.model import current_model
    import psutil
    settings=Settings.from_env();spec,_=current_model()
    if settings.renderer!='native3d':raise ValueError('Select native3d before restarting the desktop host')
    client=AvatarClient(settings);old=None
    try:
        try:status=client.request()
        except (OSError,ConnectionError):status=None
        if status:
            old=psutil.Process(status['host_pid'])
            if Path(old.cwd()).resolve()!=ROOT or 'avatar' not in old.cmdline():raise RuntimeError('Port belongs to an unexpected process')
            began=time.time();client.request('stop')
            paused=settings.directory/'paused'
            if paused.exists() and paused.stat().st_mtime>=began-1:paused.unlink()
            deadline=time.monotonic()+8
            while old.is_running() and time.monotonic()<deadline:time.sleep(.1)
            if old.is_running():raise TimeoutError('Old desktop did not close; no duplicate host launched')
        settings.directory.mkdir(parents=True,exist_ok=True)
        python=Path(sys.executable).with_name('pythonw.exe')
        with (settings.directory/'host.log').open('a',encoding='utf-8') as log:
            subprocess.Popen([str(python),'-m','avatar','run'],cwd=ROOT,stdout=log,stderr=log,env={**os.environ,'PYTHONIOENCODING':'utf-8'},creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        deadline=time.monotonic()+40;ready_since=None
        while time.monotonic()<deadline:
            client.refresh_key()
            try:
                status=client.request();desktop=status.get('desktop',{})
                if status.get('connected') and status.get('model_asset')==spec['url'] and desktop.get('hit_mask_ready') and desktop.get('render_fps',0):
                    # The first metric includes shader/8K upload time. Wait for
                    # a subsequent frame-rate window before reporting readiness.
                    if ready_since is None:ready_since=time.monotonic()
                    if time.monotonic()-ready_since<2.2:
                        time.sleep(.25);continue
                    report={k:status.get(k) for k in ['connected','renderer','model','model_asset','source_triangles','host_pid','error']}
                    report['desktop']={k:desktop.get(k) for k in ['receiving','render_fps','hit_mask_ready','visible','animation','error']}
                    report['asset_sha256']=spec['sha256'];report['ok']=not status.get('error') and desktop.get('receiving',False)
                    (ROOT/'docs/rin-v4-ready-check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
                    return 0 if report['ok'] else 1
            except (OSError,ConnectionError):pass
            time.sleep(.25)
        raise TimeoutError('Updated desktop did not become ready')
    finally:client.disconnect()
if __name__=='__main__':raise SystemExit(main())
