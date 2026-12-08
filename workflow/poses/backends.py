"""Image backends. The agent never talks to them directly, only the tool `generate_figure` does.

- ReplayBackend: returns the images the image model really produced for the book (no cost, repeatable).
- FlakyBackend: wraps a backend and fails on purpose, for the failure tests.
- WrongWayBackend: wraps a backend and delivers every image mirrored, a constructed direction fault.
- ComfyBackend: the real thing, a local ComfyUI with the node "GPT img OAuth Generate".
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from harness import ToolError

from .data import PoseData

SYSTEM_PROMPT = (
    "You are an image generation assistant. Use the image_generation tool to create the requested image. "
    "Preserve the user's prompt, requested style, language, subject, and composition as closely as possible. "
    "Return image output, not explanatory text."
)


class ImageBackend(Protocol):
    name: str

    def generate(self, *, page: int, figure: str, attempt: int, prompt: str, reference: Path, target: Path) -> str:
        """Write the image to `target` and return a short note about where it came from."""


class ReplayBackend:
    name = "replay"

    def __init__(self, data: PoseData):
        self.data = data

    def generate(self, *, page: int, figure: str, attempt: int, prompt: str, reference: Path, target: Path) -> str:
        source = self.data.recording(page, figure, attempt)
        if source is None:
            raise ToolError(f"no recorded image for page {page}, figure {figure}")
        _save_atomic(Image.open(source).convert("RGB"), target)
        return f"recording:{source.name}"

    def source_note(self, page: int, figure: str, attempt: int) -> str:
        source = self.data.recording(page, figure, attempt)
        return f"recording:{source.name}" if source else "unknown"


class WrongWayBackend:
    """Delivers every image of the inner backend mirrored: a constructed fault, the figure faces the wrong way.

    The recordings hold no direction fault of the image model, so the repair by mirroring is practised on this one.
    The note ends in ":flipped", so a trace always shows that the fault was put in on purpose."""

    def __init__(self, inner: ImageBackend):
        self.inner = inner
        self.name = f"wrong_way({inner.name})"

    def generate(self, *, target: Path, **kwargs: Any) -> str:
        note = self.inner.generate(target=target, **kwargs)
        _save_atomic(Image.open(target).convert("RGB").transpose(Image.FLIP_LEFT_RIGHT), target)
        return f"{note}:flipped"

    def source_note(self, page: int, figure: str, attempt: int) -> str:
        return f"{self.inner.source_note(page, figure, attempt)}:flipped"


class FlakyBackend:
    """Fails the first `fail_first` calls (or all of them) before handing over to the real backend."""

    def __init__(self, inner: ImageBackend, *, fail_first: int = 0, always: bool = False, transient: bool = True):
        self.inner, self.fail_first, self.always, self.transient = inner, fail_first, always, transient
        self.name = f"flaky({inner.name})"
        self.calls = 0

    def generate(self, **kwargs: Any) -> str:
        self.calls += 1
        if self.always or self.calls <= self.fail_first:
            raise ToolError("image service not reachable", transient=self.transient)
        return self.inner.generate(**kwargs)


class ComfyBackend:
    name = "comfy"

    def __init__(self, data: PoseData, url: str = "http://127.0.0.1:8188", timeout_s: int = 300):
        self.data, self.url, self.timeout_s = data, url.rstrip("/"), timeout_s
        self._uploaded: dict[str, str] = {}

    def generate(self, *, page: int, figure: str, attempt: int, prompt: str, reference: Path, target: Path) -> str:
        settings = self.data.settings
        graph = {
            "4": {"class_type": "LoadImage", "inputs": {"image": self._upload(reference)}},
            "1": {"class_type": "GPTImgOAuthGenerate", "inputs": {
                "prompt": prompt, "model": settings["model"], "quality": settings["quality"], "size": settings["size"],
                "moderation": settings["moderation"], "n": 1, "oauth_port": 10531, "auto_start_oauth": True,
                "timeout_sec": self.timeout_s, "system_prompt": SYSTEM_PROMPT, "reference_image": ["4", 0],
            }},
            "8": {"class_type": "SaveImage", "inputs": {"filename_prefix": f"capstone/{target.stem}", "images": ["1", 0]}},
        }
        queued = self._json("/prompt", {"prompt": graph})
        prompt_id = queued.get("prompt_id")
        if not prompt_id:
            raise ToolError(f"image service refused the job: {json.dumps(queued)[:300]}")
        deadline = time.monotonic() + self.timeout_s + 30
        while time.monotonic() < deadline:
            time.sleep(4)
            entry = self._json(f"/history/{prompt_id}").get(prompt_id)
            if not entry:
                continue
            if entry.get("status", {}).get("status_str") == "error":
                raise ToolError(f"image generation failed: {json.dumps(entry['status'].get('messages'))[-300:]}")
            images = entry.get("outputs", {}).get("8", {}).get("images") or []
            if images:
                query = urllib.parse.urlencode({"filename": images[0]["filename"], "subfolder": images[0]["subfolder"], "type": images[0]["type"]})
                target.with_suffix(".part").write_bytes(self._raw(f"/view?{query}"))
                target.with_suffix(".part").replace(target)
                return f"comfy:{prompt_id}"
        raise ToolError("image generation timed out", transient=True)

    def _upload(self, file: Path) -> str:
        if str(file) not in self._uploaded:
            boundary = uuid.uuid4().hex
            fields = [("subfolder", "capstone"), ("overwrite", "true")]
            body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields)
            body += f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{file.name}"\r\nContent-Type: image/png\r\n\r\n'.encode()
            body += file.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
            answer = json.loads(self._raw("/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}))
            self._uploaded[str(file)] = f"{answer['subfolder']}/{answer['name']}" if answer.get("subfolder") else answer["name"]
        return self._uploaded[str(file)]

    def _json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(payload).encode() if payload is not None else None
        return json.loads(self._raw(path, data, {"Content-Type": "application/json"} if data else {}))

    def _raw(self, path: str, data: bytes | None = None, headers: dict[str, str] | None = None) -> bytes:
        request = urllib.request.Request(self.url + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            raise ToolError(f"image service answered HTTP {exc.code}", transient=exc.code >= 500) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise ToolError("image service not reachable", transient=True) from exc


def _save_atomic(image: Image.Image, target: Path) -> None:
    part = target.with_suffix(".part")
    image.save(part, format="PNG")
    part.replace(target)
