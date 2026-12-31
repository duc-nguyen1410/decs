"""Makes the website (mkdocs.yml) from pages that are written for GitHub, without changing them:

- ReadMe.md becomes the home page;
- links to code files, which are not part of the site, go to GitHub;
- formulas in ```math blocks become $$ formulas;
- lists that follow a line of text directly get the empty line that MkDocs needs.
"""
import re
from pathlib import Path
from mkdocs.structure.files import File

CODE = 'https://github.com/duc-nguyen1410/decs/blob/main/'
LIST_ITEM = re.compile(r'\s*([-*]|\d+\.) ')


def on_files(files, config):
    """Add ReadMe.md as index.md."""
    text = (Path(config.config_file_path).parent/'ReadMe.md').read_text(encoding='utf-8')
    link = r'(\]\(|(?:src|href)=")'         # start of a link, in Markdown or HTML
    text = re.sub(link + r'docs/', r'\1', text)
    text = re.sub(link + r'(?=(?:examples|physics|ecs_core|tools|tests)/|LICENSE|CITATION|CONTRIBUTING)', rf'\1{CODE}', text)
    files.append(File.generated(config, 'index.md', content=text))
    return files


def on_page_markdown(markdown, page, config, files):
    markdown = markdown.replace('](../ReadMe.md', '](index.md').replace('](../', f']({CODE}')
    markdown = re.sub(r'```math\n(.*?)```', r'\n$$\n\1$$\n', markdown, flags=re.S)
    lines, code, before = [], False, ''
    for line in markdown.split('\n'):
        if line.lstrip().startswith('```'):
            code = not code
        elif not code and LIST_ITEM.match(line) and before.strip() and not LIST_ITEM.match(before) and before[0] not in ' |':
            lines.append('')
        lines.append(line)
        before = line
    return '\n'.join(lines)
