"""Open an existing local service or start it; offline snapshot is fallback."""
import json
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

root = Path(__file__).resolve().parent
db = root / 'data/current_candidate.sqlite'
url = 'http://127.0.0.1:8880/'

def healthy():
    try:
        with urllib.request.urlopen(url + 'api/health', timeout=1) as response:
            result = json.load(response)
        return result.get('ok') and Path(result.get('database', '')).resolve() == db.resolve()
    except Exception:
        return False

if not healthy():
    log = (root / 'viewer_launcher.log').open('ab')
    subprocess.Popen([sys.executable, str(root/'server.py'), '--db', str(db), '--port', '8880', '--no-browser'], cwd=root, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS)
    for _ in range(20):
        if healthy():
            break
        time.sleep(.25)
webbrowser.open(url if healthy() else (root/'static/entity_explorer.html').as_uri())
