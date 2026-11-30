"""Convert saved National Institute on Aging HTML pages into the Markdown corpus.

Usage:
    python scripts/html_to_corpus.py <dir-with-saved-html> [--out corpus]

The input directory holds ``<name>.html`` files listed in ``corpus/sources.tsv``
(``name<TAB>url``). Pages are saved by hand or with any robots.txt-respecting
fetcher; this script performs no network access.
"""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup, Tag

STOP_HEADINGS = re.compile(
    r"^(for more information|you may also be interested|related|explore more|"
    r"sign up|read more|share this|references)",
    re.IGNORECASE,
)
BOILERPLATE = re.compile(
    r"(^This content is provided by|^NIH staff|^Content reviewed|^An official website|"
    r"Super Intelligence|^Read (and share|about) this|^Download|^Subscribe)",
    re.IGNORECASE,
)


def _clean(node: Tag) -> str:
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).replace(" .", ".").replace(" ,", ",")


def _own_text(node: Tag) -> str:
    """Text of a node without the text of any list nested inside it."""
    clone = BeautifulSoup(str(node), "html.parser")
    for nested in clone.select("li ul, li ol"):
        nested.decompose()
    return re.sub(r"\s+", " ", clone.get_text(" ", strip=True)).replace(" .", ".").replace(" ,", ",")


def _list_label(item: Tag) -> str:
    """Return the bold name that introduces a list, e.g. ``Potassium``.

    NIA writes ``<p><strong>Potassium.</strong> ...</p><ul><li>Women ...</li></ul>``. Without
    the name, a chunk holding only the list states a dose for an unnamed nutrient.
    """
    listing = item.find_parent(["ul", "ol"])
    intro = listing.find_previous_sibling() if listing else None
    if intro is None or intro.name != "p":
        return ""
    first = next((child for child in intro.contents if str(child).strip()), None)
    if not isinstance(first, Tag) or first.name != "strong":
        return ""
    label = _clean(first)
    return label.rstrip(" .") if label.endswith(".") and len(label.split()) <= 4 else ""


def _table_row(row: Tag) -> str:
    """Render a data row as ``Header: value; Header: value``. Header-only rows give ``""``."""
    table = row.find_parent("table")
    cells = row.find_all("td", recursive=False)
    if table is None or not cells:
        return ""
    headers = [_clean(th) for th in table.select("thead th")]
    row_header = row.find("th", recursive=False)
    offset = 1 if row_header else 0
    parts = [_clean(row_header)] if row_header else []
    for position, cell in enumerate(cells, start=offset):
        label = f"{headers[position]}: " if position < len(headers) and headers[position] else ""
        parts.append(label + _clean(cell))
    return "; ".join(parts)


def convert(html: str) -> tuple[str, str, str | None]:
    """Return ``(title, markdown_body, reviewed_date)``."""
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find_all("h1")[-1]
    title = _clean(h1)
    article = soup.find_all("article")[-1]
    reviewed = re.search(r"reviewed:?\s*([A-Z][a-z]+ \d{1,2}, \d{4})", soup.get_text(" "), re.I)
    # <aside> callouts are kept: NIA puts essential content (e.g. stroke warning signs) in them.
    for junk in article.select("nav, script, style, figure, form, .sidebar, .usa-sidenav"):
        junk.decompose()
    for aside in article.find_all("aside"):
        heading = aside.find(["h2", "h3", "h4"])
        if heading and STOP_HEADINGS.search(_clean(heading)):
            aside.decompose()

    lines: list[str] = []
    seen: set[str] = set()
    for node in article.find_all(["h2", "h3", "h4", "p", "li", "tr"]):
        if node.name != "tr" and node.find_parent("table"):
            continue
        if node.name == "p" and node.find_parent("li"):
            continue
        if node.name == "tr":
            if row := _table_row(node):
                lines.append(f"- {row}")
            continue
        if node.name.startswith("h") and node.find_parent("li"):
            continue
        text = _own_text(node) if node.name == "li" else _clean(node)
        if not text or BOILERPLATE.search(text):
            continue
        if node.name.startswith("h"):
            if STOP_HEADINGS.search(text):
                break
            lines.append(f"\n{'##' if node.name == 'h2' else '###'} {text}\n")
        else:
            if node.name == "li" and (label := _list_label(node)):
                text = f"{label}, {text}"
            if text not in seen:
                seen.add(text)
                lines.append(f"- {text}" if node.name == "li" else f"\n{text}\n")
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return title, body, reviewed.group(1) if reviewed else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("corpus"))
    args = parser.parse_args()
    sources = (args.out / "sources.tsv").read_text(encoding="utf-8").splitlines()
    for line in filter(None, sources):
        name, url = line.split("\t")
        path = args.html_dir / f"{name}.html"
        if not path.exists():
            print(f"skip {name}: no saved HTML")
            continue
        title, body, reviewed = convert(path.read_text(encoding="utf-8", errors="replace"))
        meta = [
            "---",
            f"title: {title}",
            f"source_url: {url}",
            "publisher: National Institute on Aging (NIH)",
            f"reviewed: {reviewed or 'unknown'}",
            f"retrieved: {date.today().isoformat()}",
            "---",
        ]
        (args.out / f"{name}.md").write_text("\n".join(meta) + "\n\n" + body + "\n", encoding="utf-8")
        print(f"{name}: {len(body.split())} words")


if __name__ == "__main__":
    main()
