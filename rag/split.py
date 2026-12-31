"""Work out what a file is and cut it into pieces."""
import io
import struct
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image
from pypdf import PdfReader, PdfWriter

TEXT_TYPES = {".txt", ".md", ".csv", ".docx"}
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
CONVERTED_TYPES = {".bmp", ".webp"}  # Gemini only takes PNG and JPEG
VIDEO_TYPES = {".mp4": "video/mp4", ".mov": "video/mov"}
SUPPORTED = sorted(TEXT_TYPES | set(IMAGE_TYPES) | CONVERTED_TYPES | {".pdf"} | set(VIDEO_TYPES))

# Gemini Embedding 2 takes up to 120 seconds of video and looks at no more than 32 frames of it.
MAX_VIDEO_SECONDS = 120
# Gemini accepts about 100 MB in one request, and sending a file inflates it by a third.
MAX_VIDEO_BYTES = 70_000_000
WORD_NAMESPACE = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def kind_of(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in TEXT_TYPES:
        return "text"
    if suffix in IMAGE_TYPES or suffix in CONVERTED_TYPES:
        return "image"
    if suffix == ".pdf":
        return "pdf"
    if suffix in VIDEO_TYPES:
        return "video"
    return None


def image_for_gemini(path: Path, data: bytes) -> tuple[bytes, str]:
    """The picture as PNG or JPEG bytes. Converted in memory, so the file is left alone."""
    mime_type = IMAGE_TYPES.get(path.suffix.lower())
    if mime_type:
        return data, mime_type
    buffer = io.BytesIO()
    with Image.open(io.BytesIO(data)) as image:
        image.convert("RGBA").save(buffer, "PNG")
    return buffer.getvalue(), "image/png"


def pdf_pages(data: bytes) -> list[tuple[bytes, str]]:
    """Each page as a one-page PDF, with the words found on it."""
    pages = []
    for page in PdfReader(io.BytesIO(data)).pages:
        writer = PdfWriter()
        writer.add_page(page)
        buffer = io.BytesIO()
        writer.write(buffer)
        pages.append((buffer.getvalue(), (page.extract_text() or "").strip()[:8000]))
    return pages


def video_seconds(data: bytes) -> float | None:
    """Length of an MP4 or MOV, read from its movie header."""
    at = data.find(b"mvhd")
    if at < 0:
        return None
    if data[at + 4] == 1:
        scale, length = struct.unpack(">IQ", data[at + 24:at + 36])
    else:
        scale, length = struct.unpack(">II", data[at + 16:at + 24])
    return length / scale if scale else None


def read_text(path: Path, data: bytes) -> str:
    """The words in a text or Word file."""
    if path.suffix.lower() != ".docx":
        return data.decode("utf-8-sig", errors="replace")
    with zipfile.ZipFile(io.BytesIO(data)) as document:
        body = ElementTree.fromstring(document.read("word/document.xml"))
    paragraphs = ("".join(t.text or "" for t in p.iter(f"{WORD_NAMESPACE}t"))
                  for p in body.iter(f"{WORD_NAMESPACE}p"))
    return "\n".join(p for p in paragraphs if p)


def pieces_of(path: Path, data: bytes) -> list[tuple]:
    """(what to send to Gemini, words to keep alongside it) for each piece of a file."""
    kind = kind_of(path)
    if kind == "text":
        return [(piece, piece) for piece in split_text(read_text(path, data))]
    if kind == "image":
        return [(image_for_gemini(path, data), "")]
    if kind == "pdf":
        return [((page, "application/pdf"), words) for page, words in pdf_pages(data)]
    seconds = video_seconds(data)
    if seconds is None or seconds > MAX_VIDEO_SECONDS or len(data) > MAX_VIDEO_BYTES:
        raise ValueError(f"{path.name}: only videos up to {MAX_VIDEO_SECONDS} seconds and "
                         f"{MAX_VIDEO_BYTES // 1_000_000} MB can be searched.")
    return [((data, VIDEO_TYPES[path.suffix.lower()]), "")]


def split_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Pieces of about `size` words, each repeating the last `overlap` words of the one before."""
    words = text.split()
    pieces = []
    for start in range(0, len(words), size - overlap):
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return pieces
