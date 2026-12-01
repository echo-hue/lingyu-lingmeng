# -*- coding: utf-8 -*-
"""从 OpenStax 官方 PDF 提取 Psychology 2e 各章，生成带许可与页码的 RAG Markdown。"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pypdf import PdfReader

from .prepare_data import PROJECT_ROOT, SOURCE_FILE, download_file, normalize_text, sha256_file

CHAPTERS = [
    (1, "Introduction to Psychology"),
    (2, "Psychological Research"),
    (3, "Biopsychology"),
    (4, "States of Consciousness"),
    (5, "Sensation and Perception"),
    (6, "Learning"),
    (7, "Thinking and Intelligence"),
    (8, "Memory"),
    (9, "Lifespan Development"),
    (10, "Emotion and Motivation"),
    (11, "Personality"),
    (12, "Social Psychology"),
    (13, "Industrial-Organizational Psychology"),
    (14, "Stress, Lifestyle, and Health"),
    (15, "Psychological Disorders"),
    (16, "Therapy and Treatment"),
]


def normalized_heading(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("–", "-").replace("—", "-")).strip().lower()


def outline_pages(reader: PdfReader) -> dict[int, int]:
    result = {}

    def visit(items):
        for item in items:
            if isinstance(item, list):
                visit(item)
                continue
            title = normalized_heading(getattr(item, "title", ""))
            for number, chapter_title in CHAPTERS:
                if number in result:
                    continue
                expected = normalized_heading(chapter_title)
                if title == expected or title == f"{number} {expected}" or title.endswith(" " + expected):
                    try:
                        result[number] = reader.get_destination_page_number(item)
                    except Exception:
                        pass
    try:
        visit(reader.outline)
    except Exception:
        pass
    return result


def locate_chapters(reader: PdfReader, pages: list[str]) -> dict[int, int]:
    starts = outline_pages(reader)
    if len(starts) == len(CHAPTERS):
        return starts
    previous = 15
    for number, title in CHAPTERS:
        if number in starts:
            previous = starts[number]
            continue
        expected = normalized_heading(f"{number} {title}")
        expected_title = normalized_heading(title)
        for index in range(max(previous + 2, 15), len(pages)):
            beginning = normalized_heading(pages[index][:1600])
            if expected in beginning or (f"chapter {number}" in beginning and expected_title in beginning):
                starts[number] = index
                previous = index
                break
    return starts


def clean_page(text: str) -> str:
    text = text.replace("\u00ad", "").replace("-\n", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.replace("\r", "\n").split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, help="已下载的官方 PDF；省略时自动下载")
    args = parser.parse_args()
    config = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))["knowledge"]["openstax_psychology_2e"]
    pdf_path = args.pdf or PROJECT_ROOT / "data" / "raw" / "openstax" / "Psychology2e_WEB.pdf"
    file_info = download_file(config["download_url"], pdf_path)
    reader = PdfReader(str(pdf_path))
    pages = [clean_page(page.extract_text() or "") for page in reader.pages]
    starts = locate_chapters(reader, pages)
    missing = [number for number, _ in CHAPTERS if number not in starts]
    if missing:
        raise RuntimeError(f"无法可靠定位章节 {missing}；不生成不完整或错章资料")

    output_dir = PROJECT_ROOT / "data" / "knowledge"
    output_dir.mkdir(parents=True, exist_ok=True)
    chapter_records = []
    for position, (number, title) in enumerate(CHAPTERS):
        start = starts[number]
        end = starts[CHAPTERS[position + 1][0]] if position + 1 < len(CHAPTERS) else len(pages)
        body = []
        for page_index in range(start, end):
            if not pages[page_index]:
                continue
            body.append(f"<!-- OpenStax source PDF page: {page_index + 1} -->\n\n{pages[page_index]}")
        content = (
            f"# Psychology 2e — Chapter {number}: {title}\n\n"
            f"Source: {config['official_url']}\n\n"
            f"PDF: {config['download_url']}\n\n"
            f"Authors and attribution: {config['attribution']}\n\n"
            f"License: {config['license']} — {config['license_url']}\n\n"
            "Adaptation: extracted from the official PDF into Markdown; original wording retained, "
            "with source PDF page markers added. For non-commercial attributed share-alike retrieval use only. "
            "This chapter is knowledge material, not a supervised counselling answer.\n\n"
            f"PDF page range: {start + 1}-{end}\n\n---\n\n" + "\n\n".join(body) + "\n"
        )
        path = output_dir / f"openstax_psychology_2e_ch{number:02d}.md"
        path.write_text(content, encoding="utf-8", newline="\n")
        chapter_records.append({
            "chapter": number, "title": title, "pdf_pages": [start + 1, end],
            "characters": len(content), "file": path.name, "sha256": sha256_file(path),
        })
        print(f"Chapter {number:02d}: PDF {start + 1}-{end}, {len(content)} chars -> {path.name}")

    manifest = {
        "source": config,
        "pdf": file_info,
        "pdf_pages": len(pages),
        "chapters": chapter_records,
        "usage": "RAG only; no supervised counselling training",
    }
    manifest_path = output_dir / "openstax_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已提取 {len(chapter_records)} 章；manifest: {manifest_path}")


if __name__ == "__main__":
    main()
