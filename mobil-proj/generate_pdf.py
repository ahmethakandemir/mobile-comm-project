#!/usr/bin/env python3
"""
Convert DOCUMENTATION.md to DOCUMENTATION.pdf using markdown + weasyprint.

Usage:
    pip install markdown weasyprint
    python generate_pdf.py

Output:
    DOCUMENTATION.pdf  (in the same directory as this script)
"""

import os
import sys

try:
    import markdown
except ImportError:
    sys.exit("ERROR: 'markdown' package not found.  Install with:  pip install markdown")

try:
    from weasyprint import HTML
except ImportError:
    sys.exit("ERROR: 'weasyprint' package not found.  Install with:  pip install weasyprint")


HERE = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(HERE, "DOCUMENTATION.md")
PDF_PATH = os.path.join(HERE, "DOCUMENTATION.pdf")

# ── Read markdown source ────────────────────────────────────────────
with open(MD_PATH, "r", encoding="utf-8") as f:
    md_text = f.read()

# ── Convert Markdown → HTML ─────────────────────────────────────────
html_body = markdown.markdown(
    md_text,
    extensions=["tables", "fenced_code", "toc", "codehilite"],
)

# ── Wrap in a full HTML document with print-optimised CSS ───────────
html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AI Network Congestion Detection — Technical Documentation</title>
<style>
  @page {{
    size: A4;
    margin: 2cm 2.2cm;
    @bottom-center {{
      content: "Page " counter(page) " of " counter(pages);
      font-size: 9px;
      color: #666;
    }}
  }}
  body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 11pt;
    line-height: 1.55;
    color: #1a1a1a;
    max-width: 100%;
  }}
  h1 {{
    font-size: 22pt;
    color: #1a4480;
    border-bottom: 3px solid #1a4480;
    padding-bottom: 8px;
    margin-top: 0;
  }}
  h2 {{
    font-size: 16pt;
    color: #1a4480;
    border-bottom: 1px solid #ccc;
    padding-bottom: 4px;
    margin-top: 30px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 13pt;
    color: #2c5f8a;
    margin-top: 22px;
    page-break-after: avoid;
  }}
  h4 {{
    font-size: 11.5pt;
    color: #3a7abd;
    margin-top: 16px;
    page-break-after: avoid;
  }}
  table {{
    border-collapse: collapse;
    width: 100%;
    margin: 12px 0 18px 0;
    font-size: 10pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #ccc;
    padding: 6px 10px;
    text-align: left;
  }}
  th {{
    background-color: #e8f0fe;
    font-weight: bold;
    color: #1a4480;
  }}
  tr:nth-child(even) {{
    background-color: #f8f9fa;
  }}
  code {{
    font-family: "Cascadia Code", "Fira Code", "Consolas", monospace;
    font-size: 9.5pt;
    background-color: #f0f2f5;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  pre {{
    background-color: #f0f2f5;
    border: 1px solid #ddd;
    border-radius: 5px;
    padding: 12px 14px;
    font-size: 9pt;
    line-height: 1.45;
    overflow-x: auto;
    page-break-inside: avoid;
    white-space: pre-wrap;
    word-wrap: break-word;
  }}
  pre code {{
    background: none;
    padding: 0;
    font-size: 9pt;
  }}
  hr {{
    border: none;
    border-top: 2px solid #e0e0e0;
    margin: 28px 0;
  }}
  strong {{
    color: #1a1a1a;
  }}
  blockquote {{
    border-left: 4px solid #1a4480;
    margin: 14px 0;
    padding: 8px 16px;
    background-color: #f0f4fa;
    color: #333;
  }}
  p {{
    margin: 8px 0;
  }}
  ul, ol {{
    margin: 8px 0 8px 20px;
  }}
  li {{
    margin: 3px 0;
  }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""

# ── Render to PDF ────────────────────────────────────────────────────
print(f"Converting {MD_PATH}")
print(f"       to  {PDF_PATH} ...")
HTML(string=html_doc).write_pdf(PDF_PATH)
print(f"Done!  PDF saved to: {PDF_PATH}")
