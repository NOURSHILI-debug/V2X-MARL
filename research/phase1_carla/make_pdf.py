"""Render ``phase1_report.md`` to a single PDF via HTML + headless Chrome.

No external Python packages are required: the Markdown subset used by the
report (headings, paragraphs, lists, tables, fenced code, images, inline code,
bold/italic) is converted here, then Chrome prints the HTML to PDF.

    python research/phase1_carla/make_pdf.py
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKDOWN = HERE / "phase1_report.md"
HTML_OUT = HERE / "phase1_report.html"
PDF_OUT = HERE / "phase1_report.pdf"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 10.2pt; line-height: 1.45; color: #1b1b1b; margin: 0;
}
h1 { font-size: 19pt; color: #123a5c; margin: 0 0 6pt 0; line-height: 1.2; }
h2 { font-size: 13.5pt; color: #123a5c; margin: 18pt 0 6pt 0;
     border-bottom: 1.2pt solid #c9d6e2; padding-bottom: 2pt; page-break-after: avoid; }
h3 { font-size: 11.2pt; color: #1f4e79; margin: 12pt 0 4pt 0; page-break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: left; }
ul, ol { margin: 0 0 7pt 0; padding-left: 16pt; }
li { margin: 0 0 3pt 0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt;
       background: #f2f4f7; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f6f8fa; border: 0.6pt solid #d8dee6; border-radius: 3pt;
      padding: 6pt 8pt; margin: 6pt 0 8pt 0; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 8.6pt; line-height: 1.35; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt 0;
        font-size: 8.2pt; page-break-inside: avoid; }
th, td { border: 0.5pt solid #b8c4d0; padding: 3pt 4pt; vertical-align: top; }
th { background: #e8eef5; text-align: left; font-weight: 600; }
tbody tr:nth-child(even) td { background: #f7f9fb; }
figure { margin: 8pt 0 10pt 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 88mm; border: 0.5pt solid #d8dee6; }
figcaption { font-size: 8.4pt; color: #5a6672; margin-top: 3pt; }
hr { border: none; border-top: 0.6pt solid #c9d6e2; margin: 10pt 0; }
strong { color: #10243a; }
"""


def inline(text: str) -> str:
    """Escape and apply inline Markdown (code, bold, italic)."""
    codes: list[str] = []

    def stash(match: re.Match) -> str:
        codes.append(match.group(1))
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<em>\1</em>", text)
    for index, code in enumerate(codes):
        text = text.replace(f"\x00{index}\x00", f"<code>{html.escape(code, quote=False)}</code>")
    return text


def split_row(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    cells, current, escaped = [], [], False
    for char in body:
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "|":
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    cells.append("".join(current).strip())
    return cells


def convert(markdown: str) -> tuple[str, list[str]]:
    lines = markdown.splitlines()
    out: list[str] = []
    warnings: list[str] = []
    index = 0
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            out.append(f"<p>{inline(' '.join(paragraph))}</p>")
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            language = stripped[3:].strip()
            index += 1
            block: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(lines[index])
                index += 1
            index += 1
            body = html.escape("\n".join(block), quote=False)
            out.append(f'<pre><code class="language-{language}">{body}</code></pre>')
            continue

        if not stripped:
            flush_paragraph()
            index += 1
            continue

        match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if match:
            flush_paragraph()
            level = len(match.group(1))
            out.append(f"<h{level}>{inline(match.group(2))}</h{level}>")
            index += 1
            continue

        if stripped.startswith("|"):
            flush_paragraph()
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(lines[index])
                index += 1
            header = split_row(rows[0])
            body_rows = rows[2:] if len(rows) > 1 and re.match(r"^\|[\s:|-]+\|$", rows[1].strip()) else rows[1:]
            pieces = ["<table><thead><tr>"]
            pieces += [f"<th>{inline(cell)}</th>" for cell in header]
            pieces.append("</tr></thead><tbody>")
            for row in body_rows:
                cells = split_row(row)
                if len(cells) != len(header):
                    warnings.append(f"table row has {len(cells)} cells, header has {len(header)}: {row[:80]}")
                pieces.append("<tr>" + "".join(f"<td>{inline(cell)}</td>" for cell in cells) + "</tr>")
            pieces.append("</tbody></table>")
            out.append("".join(pieces))
            continue

        image = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if image:
            flush_paragraph()
            alt, src = image.group(1), image.group(2)
            out.append(f'<figure><img src="{html.escape(src)}" alt="{html.escape(alt)}">'
                       f"<figcaption>{inline(alt)}</figcaption></figure>")
            index += 1
            continue

        ordered = re.match(r"^\d+\.\s+(.*)$", stripped)
        bullet = re.match(r"^[-*]\s+(.*)$", stripped)
        if ordered or bullet:
            flush_paragraph()
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            while index < len(lines):
                candidate = lines[index]
                candidate_stripped = candidate.strip()
                if not candidate_stripped:
                    break
                m_ordered = re.match(r"^\d+\.\s+(.*)$", candidate_stripped)
                m_bullet = re.match(r"^[-*]\s+(.*)$", candidate_stripped)
                if (tag == "ol" and m_ordered) or (tag == "ul" and m_bullet):
                    items.append((m_ordered or m_bullet).group(1))
                elif candidate.startswith(("  ", "\t")) and items:
                    items[-1] = items[-1] + " " + candidate_stripped
                else:
                    break
                index += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(item)}</li>" for item in items) + f"</{tag}>")
            continue

        if stripped in {"---", "***", "___"}:
            flush_paragraph()
            out.append("<hr>")
            index += 1
            continue

        paragraph.append(stripped)
        index += 1

    flush_paragraph()
    return "\n".join(out), warnings


def find_browser() -> str | None:
    for candidate in CHROME_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    for name in ("chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    return None


def main() -> int:
    if not MARKDOWN.is_file():
        print(f"missing {MARKDOWN}")
        return 1
    body, warnings = convert(MARKDOWN.read_text(encoding="utf-8"))
    for warning in warnings:
        print(f"WARN {warning}")

    document = (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>Phase 1 report - CARLA runtime, background traffic and road awareness</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    HTML_OUT.write_text(document, encoding="utf-8")
    print(f"wrote {HTML_OUT}")

    browser = find_browser()
    if browser is None:
        print("no Chrome/Edge found; HTML written but PDF not produced")
        return 1

    if PDF_OUT.exists():
        PDF_OUT.unlink()
    profile = Path(tempfile.mkdtemp(prefix="chrome-pdf-"))
    command = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--user-data-dir={profile}",
        f"--print-to-pdf={PDF_OUT}",
        HTML_OUT.as_uri(),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    shutil.rmtree(profile, ignore_errors=True)
    if not PDF_OUT.exists():
        print("PDF not produced")
        print(result.stdout[-2000:])
        print(result.stderr[-2000:])
        return 1

    data = PDF_OUT.read_bytes()
    pages = data.count(b"/Type /Page") - data.count(b"/Type /Pages")
    print(f"wrote {PDF_OUT} ({len(data) / 1024:.0f} KB, ~{pages} pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
