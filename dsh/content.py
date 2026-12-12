"""Content-block construction: text, images (3 ways), files.

Docs (guides/vision, guides/files_api):
  * inline base64 data URL        -> counts against the 48 MiB body limit
  * external http(s) URL          -> <= 8192 chars, <= 32 MiB, 60 s download
  * Files API file_id (file-api-) -> up to 64 MiB, reusable
  * {"type":"file","file_data":..,"filename":..}  (file_data XOR file_id)
  * images only allowed in user / tool messages -> 400 otherwise
  Formats: JPEG / PNG / GIF / WebP, detected from real bytes.
"""
from __future__ import annotations

import base64
import mimetypes
import os
import re

ALLOWED_MIME = {"image/jpeg", "image/png", "image/gif", "image/webp"}
INLINE_MAX = 32 * 1024 * 1024
FILEID_MAX = 64 * 1024 * 1024
BODY_MAX = 48 * 1024 * 1024
MAX_IMAGES = 600

_MAGIC = [
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
]


def sniff_mime(blob: bytes) -> str:
    for magic, mime in _MAGIC:
        if blob.startswith(magic):
            return mime
    if blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
        return "image/webp"
    return ""


def is_url(s: str) -> bool:
    return bool(re.match(r"^(https?)://", s or ""))


def is_file_id(s: str) -> bool:
    return bool(re.match(r"^file-api-[\w-]+$", s or ""))


def inline_image_block(path, detail=None):
    """Read a local image -> {"type":"file","file_data":data-url,"filename":...}

    Using the `file` block keeps a filename and matches the docs' file_data form;
    `image_url` with a data URL is equally valid.  We use image_url for maximum
    client compatibility with older gateways, file block when a name matters."""
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) > INLINE_MAX:
        raise ValueError(f"{path} 超过 32 MiB 内联上限，请先用 `dsh files upload` 上传并改用 file_id")
    mime = sniff_mime(blob)
    if not mime:
        raise ValueError(f"{path} 不是受支持的图片格式（JPEG/PNG/GIF/WebP），"
                         "格式按文件实际内容判断")
    url = f"data:{mime};base64," + base64.b64encode(blob).decode()
    block = {"type": "image_url", "image_url": {"url": url}}
    if detail:
        block["image_url"]["detail"] = detail
    return block


def url_image_block(url, detail=None):
    if len(url) > 8192:
        raise ValueError("图片 URL 不能超过 8192 个字符，请改用 base64 或 Files API")
    block = {"type": "image_url", "image_url": {"url": url}}
    if detail:
        block["image_url"]["detail"] = detail
    return block


def file_id_block(fid):
    if not is_file_id(fid):
        raise ValueError(f"file_id 需形如 file-api-...，收到 {fid!r}")
    return {"type": "file", "file_id": fid}


def file_data_block(path, filename=None):
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) > INLINE_MAX:
        raise ValueError(f"{path} 超过 32 MiB 内联上限，请改用 file_id")
    mime = sniff_mime(blob) or (mimetypes.guess_type(path)[0] or "application/octet-stream")
    return {"type": "file",
            "file_data": f"data:{mime};base64," + base64.b64encode(blob).decode(),
            "filename": filename or os.path.basename(path)}


def image_block(spec, detail=None):
    """spec = local path | http(s) URL | file-api-..."""
    if is_file_id(spec):
        return file_id_block(spec)
    if is_url(spec):
        return url_image_block(spec, detail)
    if not os.path.exists(spec):
        raise FileNotFoundError(f"找不到图片: {spec}")
    return inline_image_block(spec, detail)


def validate_detail(detail):
    if detail and detail not in ("low", "high", "original", "auto"):
        raise ValueError("detail 取值需为 low / high / original / auto")
    return detail


def build_user_content(text=None, images=(), files=(), detail=None):
    """Chat Completions / Anthropic-less content array."""
    blocks = []
    if text:
        blocks.append({"type": "text", "text": text})
    for spec in images:
        blocks.append(image_block(spec, validate_detail(detail)))
    for spec in files:
        blocks.append(file_id_block(spec) if is_file_id(spec) else file_data_block(spec))
    return blocks if blocks else (text or "")


def to_anthropic_content(text=None, images=(), files=(), detail=None):
    """Anthropic: {"type":"image","source":{type: base64|url|file}}"""
    blocks = []
    if text:
        blocks.append({"type": "text", "text": text})
    for spec in images:
        if is_file_id(spec):
            blocks.append({"type": "image",
                           "source": {"type": "file", "file_id": spec}})
        elif is_url(spec):
            if len(spec) > 8192:
                raise ValueError("图片 URL 不能超过 8192 个字符")
            blocks.append({"type": "image", "source": {"type": "url", "url": spec}})
        else:
            with open(spec, "rb") as f:
                blob = f.read()
            mime = sniff_mime(blob)
            if not mime:
                raise ValueError(f"{spec} 不是受支持的图片格式")
            blocks.append({"type": "image",
                           "source": {"type": "base64", "media_type": mime,
                                      "data": base64.b64encode(blob).decode()}})
    for spec in files:
        blocks.append({"type": "image", "source": {"type": "file", "file_id": spec}})
    return blocks


def to_responses_input(text=None, images=(), files=(), detail=None):
    blocks = []
    if text:
        blocks.append({"type": "input_text", "text": text})
    for spec in images:
        if is_file_id(spec):
            blocks.append({"type": "input_image", "file_id": spec})
        elif is_url(spec):
            b = {"type": "input_image", "image_url": spec}
            if detail:
                b["detail"] = detail
            blocks.append(b)
        else:
            with open(spec, "rb") as f:
                blob = f.read()
            mime = sniff_mime(blob)
            if not mime:
                raise ValueError(f"{spec} 不是受支持的图片格式")
            b = {"type": "input_image",
                 "image_url": f"data:{mime};base64," + base64.b64encode(blob).decode()}
            if detail:
                b["detail"] = detail
            blocks.append(b)
    return blocks


def estimate_body_size(blocks) -> int:
    total = 0
    for b in blocks:
        if isinstance(b, dict):
            if b.get("type") == "image_url":
                total += len(b["image_url"]["url"])
            elif b.get("type") == "file":
                total += len(b.get("file_data") or "")
        else:
            total += len(str(b))
    return total


def check_request_limits(blocks):
    imgs = [b for b in blocks if isinstance(b, dict) and b.get("type") in ("image_url", "file")]
    if len(imgs) > MAX_IMAGES:
        raise ValueError(f"单个请求最多 {MAX_IMAGES} 张图片")
    size = estimate_body_size(blocks)
    if size > BODY_MAX:
        raise ValueError("请求体超过 48 MiB 上限，请改用 Files API（file_id）引用图片")
    return size
