"""Find/download the latest official MedlinePlus health-topic XML (not the group XML)."""
from __future__ import annotations

import os
import re
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

INDEX_URL = "https://medlineplus.gov/xml.html"
FEED_RE = re.compile(r"^/xml/mplus_topics_(\d{4}-\d{2}-\d{2})\.xml$")
USER_AGENT = "Custom-Medical-Chatbot-Research/1.0"
MAX_XML_BYTES = 65 * 1024 * 1024
MAX_INDEX_BYTES = 2 * 1024 * 1024


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            for key, val in attrs:
                if key.lower() == "href" and val:
                    self.hrefs.append(val)


def find_latest_xml(index_html: str, base_url: str = INDEX_URL) -> str:
    """Only accept official uncompressed dated health-topic XML URLs."""
    parser = _Links()
    parser.feed(index_html)
    candidates: list[tuple[str, str]] = []
    for href in parser.hrefs:
        url = urljoin(base_url, href)
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname != "medlineplus.gov" or parts.query or parts.fragment:
            continue
        match = FEED_RE.fullmatch(parts.path)
        if match:
            candidates.append((match.group(1), url))
    if not candidates:
        raise ValueError("No dated MedlinePlus health-topic XML link found on official XML index")
    return max(candidates)[1]


def latest_feed_url(index_url: str = INDEX_URL) -> str:
    req = urllib.request.Request(index_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=35) as response:
        final_url = response.geturl()
        if urlsplit(final_url).hostname != "medlineplus.gov" or urlsplit(final_url).scheme != "https":
            raise ValueError("XML index redirected outside official MedlinePlus HTTPS domain")
        html = response.read(MAX_INDEX_BYTES + 1)
        if len(html) > MAX_INDEX_BYTES:
            raise ValueError("MedlinePlus XML index exceeded size limit")
    return find_latest_xml(html.decode("utf-8", errors="replace"), final_url)


def _check_xml(path: Path) -> None:
    # Fully parse the stream before promoting the download: a truncated feed
    # may have a valid opening tag but end halfway through the topic records.
    root_seen = False
    topic_count = 0
    try:
        for event, element in ET.iterparse(path, events=("start", "end")):
            if not root_seen and event == "start":
                root_seen = True
                if element.tag != "health-topics":
                    raise ValueError("XML is not a MedlinePlus health-topics document")
            elif event == "end" and element.tag == "health-topic":
                topic_count += 1
                element.clear()
    except ET.ParseError as exc:
        raise ValueError("MedlinePlus XML is truncated or malformed") from exc
    if not root_seen or not topic_count:
        raise ValueError("MedlinePlus XML is empty or contains no health topics")


def download_feed(url: str, destination: Path, *, force: bool = False) -> Path:
    url_parts = urlsplit(url)
    if url_parts.scheme != "https" or url_parts.hostname != "medlineplus.gov" or not FEED_RE.fullmatch(url_parts.path) or url_parts.query or url_parts.fragment:
        raise ValueError("Only official dated MedlinePlus XML feed URLs are allowed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size and not force:
        _check_xml(destination)
        return destination

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/xml,text/xml,*/*;q=0.1"})
    temp: Path | None = None
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            final = urlsplit(response.geturl())
            if final.scheme != "https" or final.hostname != "medlineplus.gov" or not FEED_RE.fullmatch(final.path):
                raise ValueError("Feed redirected outside official MedlinePlus XML URLs")
            with tempfile.NamedTemporaryFile(mode="wb", dir=destination.parent, prefix=".mplus_", suffix=".part", delete=False) as output:
                temp = Path(output.name)
                total = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_XML_BYTES:
                        raise ValueError("MedlinePlus XML exceeded 65 MiB safety limit")
                    output.write(chunk)
        if temp is None:
            raise RuntimeError("No XML download was created")
        _check_xml(temp)
        os.replace(temp, destination)
        return destination
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def resolve_xml(*, xml_url: str | None, xml_path: Path | None, raw_dir: Path, refresh: bool) -> tuple[Path, str]:
    """Use a user-provided local XML without network, or discover the newest official feed."""
    if xml_path is not None and xml_path.exists() and not refresh:
        _check_xml(xml_path)
        return xml_path, "local_existing_xml"
    url = xml_url or latest_feed_url()
    target = xml_path or raw_dir / Path(urlsplit(url).path).name
    return download_feed(url, target, force=refresh), url
