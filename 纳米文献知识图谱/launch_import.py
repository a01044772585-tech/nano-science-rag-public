import subprocess,sys,time,urllib.request,webbrowser
from pathlib import Path
root=Path(__file__).resolve().parent
def ready():
    try:
        with urllib.request.urlopen('http://127.0.0.1:8880/api/health',timeout=1) as response:
            return response.status==200
    except Exception:
        return False
if not ready():
    with (root/'launcher.log').open('ab') as log:
        subprocess.Popen([sys.executable,str(root/'server.py'),'--db',str(root/'data/current_candidate.sqlite'),'--port','8880','--no-browser'],cwd=root,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    for attempt in range(30):
        if ready(): break
        time.sleep(.3)
if ready(): webbrowser.open('http://127.0.0.1:8880/import.html')
else: raise SystemExit('Local service failed; inspect launcher.log')
