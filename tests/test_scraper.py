"""Playwright scraper test against a local fixture mimicking Commons markup."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytest

from coco_utils import load_json
from collect_and_annotate import CommonsScraper, ScrapeConfig


def _jpeg(seed, width=1400, height=1000):
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    img = cv2.resize(blocks, (width, height), interpolation=cv2.INTER_NEAREST)
    return cv2.imencode(".jpg", img)[1].tobytes()


# name -> (jpeg bytes, advertised "WxH")
IMAGES = {
    "Robot_1.jpg": (_jpeg(1), "1400 × 1000"),
    "Robot_2.jpg": (_jpeg(2), "1400 × 1000"),
    "Robot_dup.jpg": (_jpeg(1), "1400 × 1000"),  # near-duplicate of #1
    "Robot_small.jpg": (_jpeg(3, 300, 200), "300 × 200"),  # too small
    "Robot_3.png": (_jpeg(4), "1,400 × 1,000"),
    "Robot_nofo.jpg": (_jpeg(5), None),  # real-Commons markup, no dimensions
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def _send(self, body, ctype="text/html; charset=utf-8"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/w/index.php":
            offset = int(parse_qs(url.query).get("offset", ["0"])[0])
            links = ""
            if offset == 0:
                links = "".join(f'<a href="/wiki/File:{n}">x</a>' for n in IMAGES)
                links += '<a href="/wiki/File:Diagram.svg">svg</a>'
            html = f'<html><body><div id="mw-content-text">{links}</div></body></html>'
            self._send(html.encode())
        elif url.path.startswith("/wiki/File:"):
            name = url.path.split("File:")[1]
            dims = IMAGES[name][1]
            if dims is None:
                html = (
                    f'<html><body><div class="fullMedia"><p><a class="internal" '
                    f'href="/upload/{name}">Original file</a></p></div></body></html>'
                )
                self._send(html.encode())
                return
            html = (
                f'<html><body><div class="fullImageLink"><a href="/upload/{name}">'
                f'full</a></div><div class="fileInfo">({dims} pixels, '
                f"file size: 1 MB)</div></body></html>"
            )
            self._send(html.encode())
        elif url.path.startswith("/upload/"):
            self._send(IMAGES[url.path.split("/")[-1]][0], "image/jpeg")
        else:
            self.send_error(404)


@pytest.fixture()
def server():
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_scraper_filters_dedupes_and_writes_manifest(server, tmp_path):
    cfg = ScrapeConfig(
        out_dir=tmp_path,
        queries=("robot",),
        target=10,
        base_url=server,
        delay_s=0.0,
        max_pages_per_query=2,
        min_long_side=1000,
        min_short_side=600,
    )
    try:
        results = CommonsScraper(cfg).run()
    except Exception as exc:  # browser not launchable in this environment
        if "Executable doesn't exist" in str(exc) or "playwright" in str(exc).lower():
            pytest.skip(f"Playwright browser unavailable: {exc}")
        raise
    names = sorted(r.file_name for r in results)
    # 6 candidates: 1 too small, 1 near-duplicate, svg ignored -> 4 kept
    # (one of them has no advertised size and is checked after download)
    assert len(results) == 4, names
    stored = sorted(p.name for p in (tmp_path / "images").iterdir())
    assert stored == names
    manifest = load_json(tmp_path / "scrape_manifest.json")
    assert len(manifest) == 4 and all(
        m["source_page"].startswith(server) for m in manifest
    )
    img = cv2.imread(str(tmp_path / "images" / names[0]))
    assert max(img.shape[:2]) <= cfg.max_save_side
