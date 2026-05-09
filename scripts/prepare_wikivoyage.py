#!/usr/bin/env python3
"""
Prepare Wikivoyage passages JSON file from XML.

This creates the passages JSON that maps to your FAISS index.

Usage:
    python scripts/prepare_wikivoyage.py \
        --xml_path ./rag_data/wikivoyage.xml \
        --output_path ./rag_data/wikivoyage_passages.json
"""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from tqdm import tqdm


def split_into_passages(text: str, chunk_size: int = 1000, step_size: int = 500):
    """Split text into overlapping chunks (matches notebook exactly)."""
    text = text.strip()
    if not text:
        return []

    passages = []
    start = 0
    length = len(text)

    while start < length:
        end = start + chunk_size
        passages.append(text[start:end].strip())
        start += step_size  # slide forward

    return passages


def parse_wikivoyage_xml(xml_path: str, chunk_size: int = 1000, step_size: int = 500):
    """Parse Wikivoyage XML and create passages list."""
    
    ns = {"mw": "http://www.mediawiki.org/xml/export-0.11/"}
    
    passages = []
    passage_id = 0
    
    print(f"Parsing {xml_path}...")
    
    context = ET.iterparse(xml_path, events=("start", "end"))
    _, root = next(context)
    
    for event, elem in tqdm(context, desc="Processing pages"):
        if event == "end" and elem.tag.endswith("page"):
            
            title = elem.find("mw:title", ns)
            revision = elem.find("mw:revision", ns)
            text = revision.find("mw:text", ns) if revision is not None else None
            
            title = title.text if title is not None else None
            text = text.text if text is not None else ""
            
            # Skip empty pages and redirects
            if not text or text.strip().upper().startswith("#REDIRECT"):
                elem.clear()
                root.clear()
                continue
            
            # Clean Wiki markup (matches notebook exactly)
            text_clean = re.sub(r"\{\{.*?\}\}", "", text, flags=re.DOTALL)  # Remove templates
            text_clean = re.sub(r"\[\[[A-Za-z]+:[^\]]+\]\]", "", text_clean)  # Remove categories
            text_clean = re.sub(r"\[\[[^\|\]]*\|([^\]]+)\]\]", r"\1", text_clean)  # Wiki links
            text_clean = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text_clean)  # Wiki links
            text_clean = re.sub(r"'{2,}", "", text_clean)  # Bold/italic markup
            
            # Split into passages
            page_passages = split_into_passages(text_clean, chunk_size, step_size)
            
            for p in page_passages:
                passages.append({
                    "id": passage_id,
                    "title": title,
                    "passage": p.strip(),
                })
                passage_id += 1
            
            elem.clear()
            root.clear()
    
    return passages


def main():
    parser = argparse.ArgumentParser(description="Prepare Wikivoyage passages JSON")
    parser.add_argument("--xml_path", type=str, required=True, help="Path to wikivoyage.xml")
    parser.add_argument("--output_path", type=str, required=True, help="Output JSON path")
    parser.add_argument("--chunk_size", type=int, default=1000, help="Chunk size in chars")
    parser.add_argument("--step_size", type=int, default=500, help="Step size (overlap)")
    
    args = parser.parse_args()
    
    # Parse XML
    passages = parse_wikivoyage_xml(
        args.xml_path,
        chunk_size=args.chunk_size,
        step_size=args.step_size,
    )
    
    print(f"Created {len(passages)} passages")
    
    # Save JSON
    print(f"Saving to {args.output_path}...")
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(passages, f, ensure_ascii=False, indent=2)
    
    print("Done!")
    
    # Print sample
    print("\nSample passage:")
    print(f"  ID: {passages[0]['id']}")
    print(f"  Title: {passages[0]['title']}")
    print(f"  Text: {passages[0]['passage'][:200]}...")


if __name__ == "__main__":
    main()