"""Past jobs: a before photo, an after photo, a price and the details of the work."""
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageOps

from rag.config import MEDIA_DIR
from rag.split import SUPPORTED, kind_of, pieces_of

JOBS_DIR = MEDIA_DIR / "jobs"

# Separate areas of the Pinecone index, so a new photo is only compared with "before" photos.
BEFORE = "jobs-before"
AFTER = "jobs-after"
DETAILS = "jobs-details"
FILES = "jobs-files"
FILE_FIELDS = ["job_id", "file", "kind", "piece", "text"]
ATTACHMENT_TYPES = [suffix.lstrip(".") for suffix in SUPPORTED]

PHOTO_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
WORK_TYPES = [
    "Patio or paving", "Driveway", "Steps or paths", "Walls or brickwork", "Decking", "Fencing",
    "Pergola or garden structure", "Gravel or slate", "Drainage", "Water feature or pond",
    "Outdoor lighting", "Lawn or turfing", "Artificial grass", "Planting", "Raised beds",
    "Hedge cutting", "Pruning", "Tree felling", "Crown reduction", "Crown thinning or lifting",
    "Stump removal", "Garden design", "Garden clearance", "Garden maintenance", "Other",
]
# Field name, and the label shown to people and to Gemini.
LABELS = {
    "title": "Job", "work_types": "Type of work", "description": "Work carried out",
    "species": "Plants or materials", "size": "Size", "access": "Access", "crew": "People on site",
    "days": "Days taken", "price": "Price in pounds", "price_type": "Price type", "vat": "VAT",
    "completed": "Completed", "area": "Area", "notes": "Notes",
}
FIELDS = ["job_id", *LABELS]


def prepare_photo(data: bytes) -> bytes:
    """An upright JPEG of sensible size. Saving it afresh also drops the phone's location data."""
    with Image.open(io.BytesIO(data)) as image:
        upright = ImageOps.exif_transpose(image).convert("RGB")
    upright.thumbnail((2048, 2048))
    buffer = io.BytesIO()
    upright.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def missing_fields(job: dict, before, after) -> list[str]:
    missing = []
    if not before:
        missing.append("a before photo")
    if not after:
        missing.append("an after photo")
    if not job.get("title", "").strip():
        missing.append("a job name")
    if not job.get("work_types"):
        missing.append("the type of work")
    if not job.get("description", "").strip():
        missing.append("what was done")
    if not job.get("price"):
        missing.append("the price")
    return missing


def describe(job: dict) -> str:
    """The job as readable lines, leaving out anything not filled in."""
    lines = []
    for field, name in LABELS.items():
        value = job.get(field)
        if value in (None, "", []):
            continue
        if isinstance(value, list):
            value = ", ".join(value)
        elif field == "price":
            value = f"{value:,.2f}"
        elif field == "crew":
            value = int(value)
        lines.append(f"{name}: {value}")
    return "\n".join(lines)


def expected_cost(matches: list[dict]) -> str:
    """The price, or price range, of the similar jobs given. Worked out here, not by Gemini."""
    if not matches:
        return ""
    prices = [match["price"] for match in matches]
    low, high = min(prices), max(prices)
    amount = f"£{low:,.0f}" if low == high else f"£{low:,.0f} to £{high:,.0f}"
    basis = "1 similar job" if len(prices) == 1 else f"{len(prices)} similar jobs"
    mixed = " These jobs treat VAT differently." if len({m.get("vat", "") for m in matches}) > 1 else ""
    return f"Expected cost: {amount}, based on {basis}.{mixed}"


def job_files(job_id: str, folder: Path = JOBS_DIR) -> list[Path]:
    return sorted(p for p in (folder / job_id / "files").glob("*") if p.is_file())


def add_job_file(job: dict, name: str, data: bytes, embedder, store, folder: Path = JOBS_DIR) -> None:
    """Keep one extra file with a job and make it searchable. The file is kept even if that fails."""
    path = folder / job["job_id"] / "files" / Path(name).name  # .name keeps it inside the folder
    if path.is_file() and path.read_bytes() != data:  # two different files with one name
        path = path.with_stem(f"{path.stem}-{hashlib.sha256(data).hexdigest()[:6]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if kind_of(path) is None:
        raise ValueError(f"{path.name}: kept with the job, but this type cannot be searched.")

    prefix = f"{job['job_id']}-{hashlib.sha256(data).hexdigest()[:16]}-"
    documents = []
    for number, (content, words) in enumerate(pieces_of(path, data), start=1):
        if isinstance(content, str):
            vector = embedder.document(f"{job.get('title', 'Job')}, {path.stem}", content)
        else:
            vector = embedder.media(*content)
        document = {"_id": f"{prefix}{number}", "embedding": vector, "job_id": job["job_id"],
                    "file": path.name, "kind": kind_of(path), "piece": number}
        if words:
            document["text"] = words
        documents.append(document)
    store.in_namespace(FILES).save(documents)


def save_job(job: dict, before: bytes, after: bytes, embedder, store, folder: Path = JOBS_DIR,
             files: list[tuple[str, bytes]] = ()) -> tuple[str, list[str]]:
    """Store one job. Saving the same two photos again updates that job instead of copying it.

    Returns the job's ID and a note for each extra file that could not be made searchable.
    """
    before, after = prepare_photo(before), prepare_photo(after)
    job_id = hashlib.sha256(before + after).hexdigest()[:16]
    record = {k: v for k, v in job.items() if k in LABELS and v not in (None, "", [])}
    record["job_id"] = job_id

    # All three vectors are made first, so a Gemini failure leaves nothing half saved.
    vectors = {
        BEFORE: embedder.media(before, "image/jpeg"),
        AFTER: embedder.media(after, "image/jpeg"),
        DETAILS: embedder.document(record.get("title", "Job"), describe(record)),
    }

    job_folder = folder / job_id
    job_folder.mkdir(parents=True, exist_ok=True)
    (job_folder / "before.jpg").write_bytes(before)
    (job_folder / "after.jpg").write_bytes(after)
    (job_folder / "job.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    for namespace, vector in vectors.items():
        store.in_namespace(namespace).save([{"_id": job_id, "embedding": vector, **record}])

    problems = []
    for name, data in files:
        try:
            add_job_file(record, name, data, embedder, store, folder)
        except Exception as error:  # the job and the other files are still saved
            problems.append(str(error) if name in str(error) else f"{name}: {error}")
    return job_id, problems


def find_jobs(question: str, photo: bytes | list[bytes] | None, embedder, store, top_k: int = 3,
              folder: Path = JOBS_DIR) -> list[dict]:
    """Past jobs closest to the new photos or, without any, to the words of the question.

    Each job comes with the pieces of its extra files that matched. A photo is only compared
    with "before" photos, so files never change its score. Words also search inside the files.
    """
    photos = [photo] if isinstance(photo, bytes) else list(photo or [])
    if photos:
        closest = {}  # each job keeps its best score across the photos
        for picture in photos:
            vector = embedder.media(prepare_photo(picture), "image/jpeg")
            for job in store.in_namespace(BEFORE).search(vector, top_k=top_k, fields=FIELDS):
                if job["job_id"] not in closest or job["score"] > closest[job["job_id"]]["score"]:
                    closest[job["job_id"]] = job
        jobs = sorted(closest.values(), key=lambda job: job["score"], reverse=True)[:top_k]
        if question:
            vector = embedder.query(question)
    else:
        vector = embedder.query(question)
        jobs = store.in_namespace(DETAILS).search(vector, top_k=top_k, fields=FIELDS)

    hits = store.in_namespace(FILES).search(vector, top_k=10, fields=FILE_FIELDS)
    by_id = {job["job_id"]: {**job, "files": []} for job in jobs}
    for hit in hits:
        job = by_id.get(hit["job_id"])
        if job is None:
            record_file = folder / hit["job_id"] / "job.json"
            if photos or not record_file.is_file():
                continue
            record = json.loads(record_file.read_text(encoding="utf-8"))
            job = by_id[hit["job_id"]] = {**{f: record.get(f, "") for f in FIELDS},
                                          "score": hit["score"], "files": []}
        if not photos:
            job["score"] = max(job["score"], hit["score"])
        job["files"].append(hit)
    return sorted(by_id.values(), key=lambda job: job["score"], reverse=True)[:top_k]
