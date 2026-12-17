"""Package the read-only explorer as a self-contained offline page."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / 'data/entity_explorer.json').read_text(encoding='utf-8'))
data['projection'] = json.loads((ROOT / 'data/entity_projection.json').read_text(encoding='utf-8'))
template = (ROOT / 'static/entity_explorer_template.html').read_text(encoding='utf-8')
page = template.replace('__DATA__', json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c'))
page = page.replace('</html>', '<script>' + (ROOT/'static/entity_projection.js').read_text(encoding='utf-8') + '</script></html>')
output = ROOT / 'static/entity_explorer.html'
temporary = output.with_suffix(output.suffix + '.tmp')
with temporary.open('w', encoding='utf-8') as stream:
    stream.write(page)
    stream.flush()
    os.fsync(stream.fileno())
os.replace(temporary, output)
print('Packaged', len(data['entities']), 'entities;', len(page.encode('utf-8')), 'bytes')
