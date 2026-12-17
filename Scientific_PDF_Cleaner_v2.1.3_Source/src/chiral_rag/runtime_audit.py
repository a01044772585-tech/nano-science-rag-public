"""Runtime provenance, not a certificate of scientific correctness."""
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
import urllib.request
import urllib.parse
import urllib.error

VERSION = "3.7.0"
ROOT = Path(__file__).resolve().parents[2]

def fingerprint():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src" / "chiral_rag").rglob("*")):
        if path.suffix in {".py", ".js"}:
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()

LOADED_HASH = fingerprint()
STARTED_AT = datetime.now(timezone.utc).isoformat()

def runtime_status():
    return {"version": VERSION, "pid": os.getpid(), "started_at": STARTED_AT,
            "source_root": str(ROOT), "loaded_source_sha256": LOADED_HASH,
            "disk_matches_loaded": fingerprint() == LOADED_HASH}

def network_route(url):
    mode = os.environ.get("DEEPSEEK_NETWORK_MODE", "auto")
    return "direct" if mode == "direct" else "system_proxy"

def _fresh_request(request):
    """Keep proxy routing/tunnel mutations out of subsequent attempts."""
    if not isinstance(request, urllib.request.Request):
        return request
    return urllib.request.Request(
        request.full_url, data=request.data, method=request.get_method(),
        headers={key: value for key, value in request.header_items()
                 if key.casefold() not in {"host", "proxy-authorization"}},
        origin_req_host=request.origin_req_host, unverifiable=request.unverifiable,
    )

def deepseek_open(request, *args, **kwargs):
    url = request.full_url if hasattr(request, "full_url") else str(request)
    if network_route(url) == "direct":
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(_fresh_request(request), *args, **kwargs)
    try:
        # urllib's ProxyHandler rewrites Request.host and _tunnel_host in place.
        # A direct retry must start from the original URL, body and credentials.
        return urllib.request.urlopen(_fresh_request(request), *args, **kwargs)
    except urllib.error.URLError as error:
        # Only a refused connection is known not to have submitted a generation.
        # Never replay an ambiguous POST timeout or an HTTP/model failure.
        reason = error.reason
        refused = isinstance(reason, ConnectionRefusedError) or getattr(reason, "winerror", None) == 10061
        if refused and os.environ.get("DEEPSEEK_NETWORK_MODE", "auto") == "auto" and urllib.parse.urlparse(url).hostname == "api.deepseek.com":
            return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(_fresh_request(request), *args, **kwargs)
        raise

def auto_verified(answer):
    return answer.get("output_status") == "verified" and bool((answer.get("release_gate") or {}).get("released"))
