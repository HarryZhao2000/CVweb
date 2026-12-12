"""Build the academic homepage at / and preserve the previous site at /oldversion/."""
from html.parser import HTMLParser
from pathlib import Path
import shutil
import tempfile
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

from contact_routes import LEGACY_CONTACT_ROUTES
from promote_new import promote

ROOT = Path(__file__).resolve().parents[1]
DOMAIN = "haoranzhao.com"


class PageLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.canonical = None
        self.downloads = set()
        self.noindex = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and attrs.get("name", "").lower() == "robots":
            self.noindex |= "noindex" in attrs.get("content", "").lower()
        href = attrs.get("href")
        if not href:
            return
        url = urlsplit(href)
        if tag == "link" and "canonical" in attrs.get("rel", "").split():
            self.canonical = href
        if tag == "a" and url.hostname in (None, DOMAIN) and url.path.startswith(("/uploads/", "/publication/")):
            if url.path.lower().endswith((".pdf", ".bib")):
                self.downloads.add(unquote(url.path).lstrip("/"))


def build(output):
    archive = ROOT / "oldversion"
    source = ROOT / "static" / "newVersion"
    for page in (archive / "index.html", archive / "404.html", source / "404.html"):
        if not page.is_file():
            raise FileNotFoundError(f"Missing required site page: {page.relative_to(ROOT)}")
    promoted = promote(source, output)
    shutil.copytree(archive, output / "oldversion")
    sitemap = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    downloads = set()
    for path in promoted:
        if path.name != "index.html":
            continue
        links = PageLinks()
        links.feed((output / path).read_text(encoding="utf-8"))
        if links.canonical and not links.noindex:
            route = "/" + path.as_posix().removesuffix("index.html")
            if links.canonical != "https://" + DOMAIN + route:
                raise ValueError("Canonical URL does not match published route: " + route)
            ET.SubElement(ET.SubElement(sitemap, "url"), "loc").text = links.canonical
        downloads.update(links.downloads)
    ET.indent(sitemap)
    ET.ElementTree(sitemap).write(output / "sitemap.xml", encoding="utf-8", xml_declaration=True)
    (output / "robots.txt").write_text(
        "User-agent: *\nAllow: /\n\nSitemap: https://" + DOMAIN + "/sitemap.xml\n", encoding="utf-8"
    )

    # Netlify's snapshot uses lowercase filenames. Preserve the public spelling of cited downloads.
    for rel in sorted(downloads):
        target = output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive / rel.lower(), target)

    headers = (archive / "_headers").read_text(encoding="utf-8").strip()
    archive_headers = (
        "/oldversion/manifest.webmanifest\n  Content-Type: application/manifest+json\n"
        "/oldversion/index.xml\n  Content-Type: application/rss+xml\n"
        "/card/*\n  X-Robots-Tag: noindex, nofollow, noarchive\n  Referrer-Policy: no-referrer\n"
    )
    (output / "_headers").write_text(headers + "\n" + archive_headers, encoding="utf-8")

    # Exact files (notably the PDF/BibTeX aliases) take precedence over unforced legacy redirects.
    redirects = [
        "/newVersion / 301!", "/newVersion/* /:splat 301!",
        "/newversion / 301!", "/newversion/* /:splat 301!",
    ]
    for source_path, target in LEGACY_CONTACT_ROUTES.items():
        target_file = output / target.lstrip("/")
        if target.endswith("/"):
            target_file = target_file / "index.html"
        if not target_file.is_file():
            raise FileNotFoundError(f"Missing contact-card redirect target: {target}")
        redirects.append(f"{source_path} {target} 302!")
    for item in sorted(archive.iterdir()):
        name = item.name
        if (output / name / "index.html").is_file() or (output / name).is_file():
            continue
        if item.is_dir():
            redirects.extend((f"/{name} /oldversion/{name}/ 301", f"/{name}/* /oldversion/{name}/:splat 301"))
        elif name not in {"_headers", "_redirects", "netlify.toml"}:
            redirects.append(f"/{name} /oldversion/{name} 301")
    (output / "_redirects").write_text("\n".join(redirects) + "\n", encoding="utf-8")
    print(f"Built {len(sitemap)} public pages, {len(downloads)} download aliases and the legacy archive.")


if __name__ == "__main__":
    # Only replace the ignored build directory after the complete site has been assembled.
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        staging = Path(scratch) / "site"
        build(staging)
        public = ROOT / "public"
        previous = Path(scratch) / "previous"
        if public.exists():
            public.rename(previous)
        try:
            staging.rename(public)
        except OSError:
            if previous.exists():
                previous.rename(public)
            raise
