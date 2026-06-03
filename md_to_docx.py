#!/usr/bin/env python3
"""Convert Markdown to DOCX using python-docx."""
import re
import sys
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH


def parse_inline_formatting(run, text):
    """Parse **bold**, *italic*, and `code` within a text string."""
    # Pattern for bold, italic, code
    parts = re.split(r'(\*\*.*?\*\*|\*.*?\*|`.*?`)', text)
    for part in parts:
        if part.startswith('**') and part.endswith('**'):
            r = run.add_run(part[2:-2])
            r.bold = True
        elif part.startswith('*') and part.endswith('*') and not part.startswith('**'):
            r = run.add_run(part[1:-1])
            r.italic = True
        elif part.startswith('`') and part.endswith('`'):
            r = run.add_run(part[1:-1])
            r.font.name = 'Courier New'
            r.font.size = Pt(9)
        else:
            run.add_run(part)


def add_formatted_paragraph(doc, text, style='Normal', alignment=None):
    """Add a paragraph with inline formatting."""
    p = doc.add_paragraph(style=style)
    if alignment:
        p.alignment = alignment
    parse_inline_formatting(p, text)
    return p


def convert_md_to_docx(md_path, docx_path):
    doc = Document()
    
    # Set default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(11)
    
    with open(md_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    i = 0
    in_table = False
    table_lines = []
    in_code_block = False
    code_lines = []
    
    while i < len(lines):
        line = lines[i].rstrip('\n')
        
        # Code blocks
        if line.startswith('```'):
            if in_code_block:
                # End code block
                p = doc.add_paragraph(style='Normal')
                run = p.add_run('\n'.join(code_lines))
                run.font.name = 'Courier New'
                run.font.size = Pt(9)
                in_code_block = False
                code_lines = []
            else:
                in_code_block = True
            i += 1
            continue
        
        if in_code_block:
            code_lines.append(line)
            i += 1
            continue
        
        # Tables
        if line.startswith('|') and not in_table:
            in_table = True
            table_lines = [line]
            i += 1
            continue
        elif in_table:
            if line.startswith('|'):
                table_lines.append(line)
                i += 1
                continue
            else:
                # End table, process it
                process_table(doc, table_lines)
                in_table = False
                table_lines = []
                continue
        
        # Empty lines
        if not line.strip():
            i += 1
            continue
        
        # Headings
        if line.startswith('# ') and not line.startswith('## '):
            doc.add_heading(line[2:], level=0)
        elif line.startswith('## ') and not line.startswith('### '):
            doc.add_heading(line[3:], level=1)
        elif line.startswith('### ') and not line.startswith('#### '):
            doc.add_heading(line[4:], level=2)
        elif line.startswith('#### '):
            doc.add_heading(line[5:], level=3)
        # Images
        elif line.startswith('!['):
            match = re.match(r'!\[(.*?)\]\((.*?)\)', line)
            if match:
                alt, src = match.groups()
                p = doc.add_paragraph(style='Normal')
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run(f'[Figure: {alt}]')
                run.italic = True
                run.font.size = Pt(10)
        # Horizontal rule
        elif line.strip() == '---':
            doc.add_paragraph('─' * 50, style='Normal')
        # Blockquotes
        elif line.startswith('> '):
            p = doc.add_paragraph(style='Quote')
            parse_inline_formatting(p, line[2:])
        # Regular paragraph
        else:
            add_formatted_paragraph(doc, line)
        
        i += 1
    
    # Handle table at end of file
    if in_table and table_lines:
        process_table(doc, table_lines)
    
    doc.save(docx_path)
    print(f"Converted {md_path} -> {docx_path}")


def process_table(doc, table_lines):
    """Process markdown table lines into a docx table."""
    rows = []
    for line in table_lines:
        cells = [c.strip() for c in line.split('|')[1:-1]]
        if cells and not all(c.replace('-', '').replace(':', '') == '' for c in cells):
            rows.append(cells)
    
    if not rows:
        return
    
    num_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=num_cols)
    table.style = 'Table Grid'
    
    for i, row_cells in enumerate(rows):
        for j, cell_text in enumerate(row_cells):
            if j < num_cols:
                cell = table.rows[i].cells[j]
                cell.text = ''
                p = cell.paragraphs[0]
                parse_inline_formatting(p, cell_text)
                if i == 0:
                    for run in p.runs:
                        run.bold = True
    
    doc.add_paragraph()  # spacing after table


if __name__ == '__main__':
    if len(sys.argv) >= 3:
        convert_md_to_docx(sys.argv[1], sys.argv[2])
    else:
        # Convert v11 files
        base = Path('/srv/jdcodemimo/workspace/jd13141158809')
        files = [
            (base / 'Manuscript_SCIENCE_EN_v11.md', base / 'Manuscript_SCIENCE_EN_v11.docx'),
            (base / 'Supplementary_Materials_v11.md', base / 'Supplementary_Materials_v11.docx'),
            (base / 'Cover_Letter_SCIENCE_v11.md', base / 'Cover_Letter_SCIENCE_v11.docx'),
        ]
        for md, docx in files:
            if md.exists():
                convert_md_to_docx(str(md), str(docx))
            else:
                print(f"Not found: {md}")
