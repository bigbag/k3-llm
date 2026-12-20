"""Check local Markdown targets without network access."""
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path.cwd()
for base in ('.', 'docs', 'benchmarks', 'vendor', '.github'):
    for page in Path(base).glob('*.md' if base == '.' else '**/*.md'):
        for link in re.findall(r'\]\(([^)\s]+)\)', page.read_text()):
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (page.parent / unquote(url.path)).resolve() if url.path else page.resolve()
            if not target.is_relative_to(root) or not target.exists():
                raise SystemExit(f'{page}: broken link: {link}')
            if url.fragment and target.suffix == '.md':
                headings = re.findall(r'^#+ (.+)$', target.read_text(), re.M)
                anchors = {re.sub(r'[^\w -]', '', h.lower()).replace(' ', '-') for h in headings}
                if unquote(url.fragment) not in anchors:
                    raise SystemExit(f'{page}: missing heading: {link}')
