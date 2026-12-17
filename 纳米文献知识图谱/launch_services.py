"""Start graph and RAG services without a model call; report failures explicitly."""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAG_ROOT = ROOT.parent / 'Scientific_PDF_Cleaner_v2.1.3_Source'
DB = ROOT / 'data/current_candidate.sqlite'
URL = 'http://127.0.0.1:8880/'


def healthy(kind):
    url = URL if kind == 'graph' else 'http://127.0.0.1:8765/'
    try:
        with urllib.request.urlopen(url + 'api/health', timeout=1) as response:
            result = json.load(response)
        if kind == 'graph':
            return result.get('ok') is True and Path(result.get('database', '')).resolve() == DB.resolve()
        return result.get('status') == 'ok' and result.get('app') == 'scientific-retrieval'
    except Exception:
        return False


def port_busy(port):
    with socket.socket() as probe:
        probe.settimeout(.3)
        return probe.connect_ex(('127.0.0.1', port)) == 0


def start_service(kind):
    port = 8880 if kind == 'graph' else 8765
    if port_busy(port):
        raise RuntimeError(f'{port} 端口已有非就绪服务；不会终止未知进程，请查看日志或稍后重试。')
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    if kind == 'graph':
        if not DB.exists():
            raise FileNotFoundError(f'图谱数据库不存在：{DB}')
        command = [sys.executable, str(ROOT / 'server.py'), '--db', str(DB), '--port', str(port), '--no-browser']
        cwd = ROOT
    else:
        if not (RAG_ROOT / 'src/chiral_rag/webapp.py').exists():
            raise FileNotFoundError(f'找不到原有科研 RAG：{RAG_ROOT}')
        rag_python = RAG_ROOT / '.retrieval-env/Scripts/python.exe'
        if not rag_python.exists():
            raise FileNotFoundError(f'科研 RAG 检索环境不存在：{rag_python}')
        env['PYTHONPATH'] = str(RAG_ROOT / 'src') + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        command = [str(rag_python), '-m', 'chiral_rag', 'serve', '--host', '127.0.0.1', '--port', str(port)]
        cwd = RAG_ROOT
    flags = 0
    if os.name == 'nt':
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    with (ROOT / f'{kind}_launcher.log').open('ab') as log:
        kwargs = dict(cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                      stderr=log, close_fds=True, creationflags=flags)
        if os.name == 'nt':
            try:
                return subprocess.Popen(command, **{**kwargs, 'creationflags': flags | subprocess.CREATE_BREAKAWAY_FROM_JOB})
            except OSError as exc:
                if exc.winerror != 5:
                    raise
        return subprocess.Popen(command, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--timeout', type=float, default=35)
    args = parser.parse_args()
    status = {kind: {'ready': healthy(kind), 'started': False} for kind in ('graph', 'rag')}
    children = {}
    for kind, state in status.items():
        if state['ready']:
            continue
        try:
            child = start_service(kind)
            children[kind] = child
            state.update(started=True, pid=child.pid)
        except Exception as exc:
            state['error'] = str(exc)
    deadline = time.monotonic() + max(1, min(45, args.timeout))
    while time.monotonic() < deadline:
        pending = False
        for kind, state in status.items():
            if state['ready'] or state.get('error'):
                continue
            state['ready'] = healthy(kind)
            if not state['ready'] and children[kind].poll() is not None:
                state['error'] = f'进程已退出，查看 {ROOT / (kind + "_launcher.log")}'
            elif not state['ready']:
                pending = True
        if not pending:
            break
        time.sleep(.3)
    for kind, state in status.items():
        if not state['ready'] and not state.get('error'):
            state['error'] = f'服务启动超时；查看 {ROOT / (kind + "_launcher.log")}'
    report = {'services': status, 'url': URL, 'ready': all(s['ready'] for s in status.values()), 'model_calls': 0}
    (ROOT / 'data/service_startup_status.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not args.no_browser and status['graph']['ready']:
        webbrowser.open(URL)
    if not report['ready']:
        print('未全部就绪。离线 HTML 只支持浏览，不代表协同问答服务已启动。')
    return 0 if report['ready'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
