#!/usr/bin/env python3
"""Overlay static/newVersion on a generated site root, preserving unrelated files."""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


TEXT_EXTENSIONS = {
    ".css", ".html", ".js", ".json", ".mjs", ".svg", ".txt", ".vcf",
    ".webmanifest", ".xml",
}
# Match the site's own absolute URLs or a root-relative URL at the start of a
# string/attribute. Leave paths on other hosts and localStorage keys untouched.
PREVIEW_MOUNT = re.compile(
    rb"""(?P<origin>(?:https?:)?//(?:www\.)?haoranzhao\.com|(?<![^\s"'(=]))"""
    rb"""/newversion(?:/|(?=[?#\s"'<)]|$))""",
    re.IGNORECASE,
)
# The legacy download directories also exist on local and deploy-preview hosts.
# Restrict this rewrite to anchor links, leaving SEO metadata absolute.
DOWNLOAD_LINK = re.compile(
    rb"""(?P<href><a\s+(?:[^>"']|"[^"]*"|'[^']*')*?(?<!\S)href\s*=\s*["'])"""
    rb"""(?:https?:)?//(?:www\.)?haoranzhao\.com"""
    rb"""(?P<path>/(?:publication|uploads)/[^"'?#\s]+\.(?:pdf|bib))(?=[?#"'])""",
    re.IGNORECASE,
)


def promote(source: Path, destination: Path) -> list[Path]:
    """Return the relative paths written, including private opaque assets."""
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if not (source / "index.html").is_file():
        raise ValueError(f"Missing source homepage in {source}")
    if source == destination or source in destination.parents:
        raise ValueError("The output directory must be outside the source tree")

    files = sorted(
        item.relative_to(source) for item in source.rglob("*")
        if item.is_file() and item.name != ".DS_Store" and not item.name.startswith("._")
    )
    if any(source in (destination / rel).resolve().parents for rel in files):
        raise ValueError("An output path would overwrite the source tree")

    for rel in files:
        original = source / rel
        output = destination / rel
        output.parent.mkdir(parents=True, exist_ok=True)
        if rel.suffix.lower() in TEXT_EXTENSIONS:
            content = PREVIEW_MOUNT.sub(rb"\g<origin>/", original.read_bytes())
            if rel.suffix.lower() == ".html":
                content = DOWNLOAD_LINK.sub(rb"\g<href>\g<path>", content)
            output.write_bytes(content)
        else:
            shutil.copyfile(original, output)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the preview site, usually static/newVersion")
    parser.add_argument("destination", type=Path, help="the generated site root")
    args = parser.parse_args()
    try:
        paths = promote(args.source, args.destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Promotion failed: {error}\n")
    print(f"Promoted {len(paths)} files into {args.destination}")


if __name__ == "__main__":
    main()
