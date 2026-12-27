"""Local HTTP-served p5.brush headless Chromium renderer (GPU with SwiftShader fallback)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import logging
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from PIL import Image, ImageStat

from .config import ensure_upstream_on_path

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE = re.compile(r"```(?:javascript|js)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BRUSH_CALL = re.compile(r"\bbrush\.([A-Za-z_]\w*)\s*\(")
_NON_DRAWING_CALLS = frozenset(
    {"load", "seed", "instance", "preload", "colorCache", "scaleBrushes", "noLoop"}
)

_HARNESS_JS = """
(function () {
  var userSetup = window.setup;
  var userDraw = window.draw;
  if (typeof userSetup !== 'function') {
    window.__error = window.__error || 'no setup() function defined';
    window.__done = true;
    return;
  }
  window.draw = undefined;
  window.setup = function () {
    try {
      if (typeof pixelDensity === 'function') { pixelDensity(1); }
      userSetup();
      if (typeof userDraw === 'function') { userDraw(); }
      if (typeof noLoop === 'function') { noLoop(); }
    } catch (e) {
      window.__error = String((e && e.stack) || e);
    }
    window.__done = true;
  };
})();
"""

_PAGE_TEMPLATE_HTTP = """<!doctype html>
<html><head><meta charset="utf-8"><style>html,body{{margin:0;background:#fff;overflow:hidden}}</style>
<script src="/assets/p5.min.js"></script>
<script src="/assets/p5.brush.js"></script>
</head>
<body>
<script>
window.__done = false; window.__error = null;
if (window.brush && typeof window.brush.noLoop !== 'function') {{
  try {{ window.brush.noLoop = function () {{}}; }} catch (e) {{}}
}}
window.addEventListener('error', function (e) {{
  if (!window.__error) {{ window.__error = String((e && (e.message || e.error)) || 'script error'); }}
}});
</script>
<script>
{code}
</script>
<script>{harness}</script>
</body></html>
"""


def _sandbox_prefix() -> list[str]:
    if sys.platform.startswith("linux"):
        return ["--no-sandbox", "--disable-setuid-sandbox"]
    return []


def _gpu_chromium_args() -> list[str]:
    base = [
        *_sandbox_prefix(),
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--disable-dev-shm-usage",
    ]
    if sys.platform == "win32":
        return ["--use-gl=angle", "--use-angle=d3d11", *base]
    return ["--enable-gpu-rasterization", *base]


def _swiftshader_chromium_args() -> list[str]:
    return [
        *_sandbox_prefix(),
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        "--ignore-gpu-blocklist",
        "--disable-dev-shm-usage",
    ]


def strip_thinking(text: str) -> str:
    if not text:
        return ""
    cleaned = _THINK_BLOCK.sub("", text)
    if "</think>" not in text and "<think>" in text and "```" not in text:
        return ""
    return cleaned.strip()


def extract_code(response_text: str) -> str | None:
    cleaned = strip_thinking(response_text)
    if not cleaned:
        return None
    blocks = [m.group(1).strip() for m in _CODE_FENCE.finditer(cleaned)]
    blocks = [b for b in blocks if b]
    if blocks:
        return max(blocks, key=len)
    if "function setup" in cleaned or "setup =" in cleaned:
        return cleaned.strip()
    return None


def quick_js_check(code: str) -> str | None:
    """Fast pre-check for obviously broken JS (empty, missing setup, unbalanced brackets)."""
    if not code or not code.strip():
        return "empty code"
    if "setup" not in code:
        return "no setup() found"
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    i, n = 0, len(code)
    in_str: str | None = None
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch == "/" and nxt == "/":
                end = code.find("\n", i + 2)
                i = n if end == -1 else end + 1
                continue
            if ch == "/" and nxt == "*":
                end = code.find("*/", i + 2)
                i = n if end == -1 else end + 2
                continue
            if ch in ('"', "'", "`"):
                in_str = ch
            elif ch in "([{":
                stack.append(ch)
            elif ch in ")]}":
                if not stack or stack[-1] != pairs[ch]:
                    return f"unbalanced bracket '{ch}'"
                stack.pop()
        i += 1
    if in_str:
        return f"unclosed string literal ({in_str})"
    if stack:
        return f"unclosed bracket(s): {''.join(stack[-3:])}"
    return None


def count_brush_calls(code: str) -> int:
    names = {m.group(1) for m in _BRUSH_CALL.finditer(code)}
    return len(names - _NON_DRAWING_CALLS)


def is_blank(image: Image.Image, threshold: float = 6.0) -> bool:
    stat = ImageStat.Stat(image.convert("L"))
    return stat.stddev[0] < threshold


@dataclass(frozen=True)
class RenderResult:
    ok: bool
    png: bytes | None
    error: str | None
    n_brush_calls: int
    blank: bool
    duration_s: float

    def image(self) -> Image.Image | None:
        if self.png is None:
            return None
        return Image.open(io.BytesIO(self.png)).convert("RGB")


def failed_render(reason: str) -> RenderResult:
    return RenderResult(
        ok=False, png=None, error=reason, n_brush_calls=0, blank=True, duration_s=0.0
    )


class LocalSketchServer:
    """Thread-safe 127.0.0.1 HTTP server serving cached p5.js/p5.brush.js and temp HTML pages."""

    def __init__(self, p5_bytes: bytes | None = None, brush_bytes: bytes | None = None):
        if p5_bytes is None or brush_bytes is None:
            ensure_upstream_on_path()
            import assets as paint_assets

            p5_src, brush_src = paint_assets.get_library_sources()
            p5_bytes = p5_src.encode("utf-8")
            brush_bytes = brush_src.encode("utf-8")
        self._p5_bytes = p5_bytes
        self._brush_bytes = brush_bytes
        self._pages: dict[str, bytes] = {}
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def start(self) -> str:
        if self._server is not None:
            return self.base_url
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/assets/p5.min.js":
                    body = outer._p5_bytes
                    ctype = "application/javascript; charset=utf-8"
                    cache = "public, max-age=86400, immutable"
                elif self.path == "/assets/p5.brush.js":
                    body = outer._brush_bytes
                    ctype = "application/javascript; charset=utf-8"
                    cache = "public, max-age=86400, immutable"
                elif self.path.startswith("/render/"):
                    token = self.path.split("/render/", 1)[1].split(".", 1)[0]
                    with outer._lock:
                        body = outer._pages.get(token)
                    if body is None:
                        self.send_response(404)
                        self.end_headers()
                        return
                    ctype = "text/html; charset=utf-8"
                    cache = "no-store"
                else:
                    self.send_response(404)
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", cache)
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def register_page(self, html_text: str) -> tuple[str, str]:
        token = uuid.uuid4().hex
        with self._lock:
            self._pages[token] = html_text.encode("utf-8")
        return token, f"{self.base_url}/render/{token}.html"

    def unregister_page(self, token: str) -> None:
        with self._lock:
            self._pages.pop(token, None)

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class SketchRenderer:
    """Headless Chromium pool with cached local assets, external request blocking, and GPU->SwiftShader fallback."""

    def __init__(
        self,
        server: LocalSketchServer,
        canvas_size: int = 512,
        max_concurrency: int = 8,
        timeout_s: float = 120.0,
        min_brush_calls: int = 3,
        prefer_gpu: bool = True,
        n_browsers: int | None = None,
    ):
        self.server = server
        self.canvas_size = canvas_size
        self.timeout_s = timeout_s
        self.min_brush_calls = min_brush_calls
        self.max_concurrency = max_concurrency
        self.prefer_gpu = prefer_gpu
        self._launch_args = _gpu_chromium_args() if prefer_gpu else _swiftshader_chromium_args()
        if n_browsers is None:
            n_browsers = max(1, -(-max_concurrency // 4))
        self.n_browsers = max(1, min(n_browsers, max_concurrency))
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._lock = asyncio.Lock()
        self._playwright = None
        self._browsers: list[Any] = []
        self._next_browser = 0
        self.active_mode: str = "unstarted"

    async def start(self) -> None:
        async with self._lock:
            if self._browsers:
                return
            self.server.start()
            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
            for _ in range(self.n_browsers):
                try:
                    b = await self._playwright.chromium.launch(args=self._launch_args)
                except Exception as e:
                    if self.prefer_gpu:
                        logger.warning("GPU Chromium launch failed (%s); falling back to SwiftShader", e)
                        self._launch_args = _swiftshader_chromium_args()
                        self.prefer_gpu = False
                        b = await self._playwright.chromium.launch(args=self._launch_args)
                    else:
                        raise
                self._browsers.append(b)
            self.active_mode = "GPU (D3D11 ANGLE)" if (self.prefer_gpu and sys.platform == "win32") else (
                "GPU" if self.prefer_gpu else "SwiftShader"
            )
            logger.info("Started %d headless Chromium browser(s) [%s]", self.n_browsers, self.active_mode)

    async def close(self) -> None:
        async with self._lock:
            for browser in self._browsers:
                with contextlib.suppress(Exception):
                    await browser.close()
            self._browsers = []
            if self._playwright is not None:
                await self._playwright.stop()
                self._playwright = None
            self.active_mode = "closed"

    def _page_html(self, code: str) -> str:
        safe_code = code.replace("</script", "<\\/script")
        return _PAGE_TEMPLATE_HTTP.format(code=safe_code, harness=_HARNESS_JS)

    async def render(self, code: str) -> RenderResult:
        t0 = time.monotonic()
        syntax_err = quick_js_check(code)
        if syntax_err is not None:
            return RenderResult(
                ok=False,
                png=None,
                error=f"syntax precheck: {syntax_err}",
                n_brush_calls=count_brush_calls(code),
                blank=True,
                duration_s=time.monotonic() - t0,
            )
        n_brush = count_brush_calls(code)
        if n_brush < self.min_brush_calls:
            return RenderResult(
                ok=False,
                png=None,
                error=f"only {n_brush} distinct brush.* drawing calls (need {self.min_brush_calls})",
                n_brush_calls=n_brush,
                blank=True,
                duration_s=time.monotonic() - t0,
            )

        self.server.start()
        token, url = self.server.register_page(self._page_html(code))
        try:
            async with self._semaphore:
                data_url, error = await self._render_local(url)
        finally:
            self.server.unregister_page(token)

        png: bytes | None = None
        blank = True
        if data_url and "," in data_url:
            png = base64.b64decode(data_url.split(",", 1)[1])
            try:
                blank = is_blank(Image.open(io.BytesIO(png)))
            except Exception as e:
                error = error or f"bad png: {e}"
                png = None
        if error is None and png is None:
            error = "no canvas was created"
        if error is None and blank:
            error = "canvas is blank"
        return RenderResult(
            ok=error is None,
            png=png,
            error=error,
            n_brush_calls=n_brush,
            blank=blank,
            duration_s=time.monotonic() - t0,
        )

    async def _live_browser(self, index: int) -> Any:
        browser = self._browsers[index]
        if browser.is_connected():
            return browser
        async with self._lock:
            browser = self._browsers[index]
            if not browser.is_connected():
                logger.warning("Browser %d died; relaunching", index)
                browser = await self._playwright.chromium.launch(args=self._launch_args)
                self._browsers[index] = browser
        return browser

    async def _render_local(self, page_url: str) -> tuple[str | None, str | None]:
        if not self._browsers:
            await self.start()
        index = self._next_browser % len(self._browsers)
        self._next_browser += 1
        allowed_prefix = self.server.base_url
        for attempt in range(2):
            browser = await self._live_browser(index)
            context = None
            error = None
            data_url = None
            try:
                context = await browser.new_context(
                    viewport={"width": self.canvas_size, "height": self.canvas_size},
                )

                async def _route_guard(route: Any) -> None:
                    req_url = route.request.url
                    if (
                        req_url.startswith(allowed_prefix)
                        or req_url.startswith("data:")
                        or req_url.startswith("blob:")
                    ):
                        await route.continue_()
                    else:
                        await route.abort()

                await context.route("**/*", _route_guard)
                page = await context.new_page()
                await page.goto(page_url, wait_until="load", timeout=self.timeout_s * 1000)
                await page.wait_for_function("window.__done === true", timeout=self.timeout_s * 1000)
                error = await page.evaluate("window.__error")
                data_url = await page.evaluate(
                    "(() => { const c = document.querySelector('canvas'); "
                    "return c ? c.toDataURL('image/png') : null; })()"
                )
            except Exception as e:
                error = f"render failed: {type(e).__name__}: {str(e).splitlines()[0][:300]}"
                if attempt == 0 and not browser.is_connected():
                    continue
            finally:
                if context is not None:
                    with contextlib.suppress(Exception):
                        await context.close()
            return data_url, error
        raise AssertionError("unreachable")
