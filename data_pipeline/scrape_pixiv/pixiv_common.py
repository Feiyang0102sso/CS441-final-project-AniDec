"""Shared helpers for the Pixiv scrapers (scrape_pixiv_real.py, scrape_pixiv_ai.py).

Covers login, API error checks, the SFW / AI filters and saving a work plus its metadata.
"""
import json
from pathlib import Path

from pixivpy3 import AppPixivAPI

from pixiv_lists import (
    AI_TAG_KEYWORDS,
    AI_TAGS_EXACT,
    NSFW_TAG_KEYWORDS,
    NSFW_TAGS_EXACT,
)

# ================== Constants ==================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
TOKEN_FILE = SCRIPT_DIR / "refresh_token.txt"
PIXIV_DATA_DIR = PROJECT_ROOT / "data" / "pixiv"

MIN_CREATE_DATE = "2024-11-01"  # YYYY-MM-DD; danbooru2024 uploads end 2024-10-29
ALLOWED_WORK_TYPE = "illust"  # skip manga and ugoira
MAX_SANITY_LEVEL = 2  # Pixiv sanity level: 2 = all ages; higher = more sensitive
AI_TYPE_GENERATED = 2  # illust_ai_type for AI works (1 = human confirmed on real data; 0 = unset)

REQUEST_INTERVAL = 1.5  # seconds to sleep between API calls / downloads


# ================== API helpers ==================
def check_api_error(result):
    """Raise with Pixiv's own message if a call failed (e.g. rate limit or bad token)."""
    if result.error:
        raise RuntimeError(f"Pixiv API error: {result.error}")


def get_next_offset(api, result):
    """Return the offset of the next result page, or None on the last page."""
    next_query = api.parse_qs(result.next_url)
    if next_query is None:
        return None
    return next_query["offset"]


def login():
    """Authenticate with the refresh token stored in TOKEN_FILE and return the API client."""
    if not TOKEN_FILE.exists():
        raise SystemExit(f"Refresh token not found. Put it in: {TOKEN_FILE}")

    refresh_token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    if refresh_token == "":
        raise SystemExit(f"Refresh token file is empty. Paste the token into: {TOKEN_FILE}")

    api = AppPixivAPI()
    api.auth(refresh_token=refresh_token)
    print(f"Logged in as user {api.user_id}")
    return api


# ================== Filtering ==================
def get_tag_texts(illust):
    """Return all tag names and English translations of a work, lower-cased."""
    tag_texts = []
    for tag in illust.tags:
        tag_texts.append(tag.name.lower())
        if tag.translated_name:
            tag_texts.append(tag.translated_name.lower())
    return tag_texts


def find_blocked_tag(tag_texts, keywords, exact_tags):
    """Return the first tag that contains a keyword or equals an exact tag, else None."""
    for text in tag_texts:
        for exact_tag in exact_tags:
            if text == exact_tag.lower():
                return text
        for keyword in keywords:
            if keyword.lower() in text:
                return text
    return None


def has_ai_tag(illust):
    """True if any tag of the work looks AI-related."""
    tag_texts = get_tag_texts(illust)
    blocked_tag = find_blocked_tag(tag_texts, AI_TAG_KEYWORDS, AI_TAGS_EXACT)
    return blocked_tag is not None


def get_sfw_skip_reason(illust):
    """Return why a work fails the type / SFW checks, or None if it passes."""
    if illust.type != ALLOWED_WORK_TYPE:
        return f"type={illust.type}"
    if illust.x_restrict != 0:
        return "r18"
    if illust.sanity_level > MAX_SANITY_LEVEL:
        return "sanity_level"

    tag_texts = get_tag_texts(illust)
    if find_blocked_tag(tag_texts, NSFW_TAG_KEYWORDS, NSFW_TAGS_EXACT) is not None:
        return "nsfw_tag"
    return None


# ================== Download ==================
def get_original_url(illust):
    """Return the original-resolution URL of the first page."""
    if illust.page_count == 1:
        return illust.meta_single_page.original_image_url
    return illust.meta_pages[0].image_urls.original


def load_records(metadata_file):
    """Return all records already written to a metadata .jsonl file."""
    records = []
    if not metadata_file.exists():
        return records
    with metadata_file.open("r", encoding="utf-8") as opened_file:
        for line in opened_file:
            records.append(json.loads(line))
    return records


def save_work(api, illust, output_dir, metadata_file, extra_fields=None):
    """Download the first page of a work into output_dir and append its record to metadata_file.

    Args:
        extra_fields (dict | None): additional key/values stored in the record.
    """
    original_url = get_original_url(illust)
    suffix = Path(original_url).suffix
    file_name = f"{illust.id}_p0{suffix}"

    # Download to a .part file first, so an interrupted run never leaves a truncated
    # image that a later run would mistake for a finished one
    part_name = file_name + ".part"
    api.download(original_url, path=str(output_dir), name=part_name, replace=True)
    (output_dir / part_name).replace(output_dir / file_name)

    tag_names = []
    for tag in illust.tags:
        tag_names.append(tag.name)

    record = {
        "illust_id": illust.id,
        "file": file_name,
        "title": illust.title,
        "user_id": illust.user.id,
        "user_name": illust.user.name,
        "create_date": illust.create_date,
        "page_count": illust.page_count,
        "sanity_level": illust.sanity_level,
        "illust_ai_type": illust.illust_ai_type,
        "total_bookmarks": illust.total_bookmarks,
        "tags": tag_names,
        "page_url": f"https://www.pixiv.net/artworks/{illust.id}",
        "original_url": original_url,
    }
    if extra_fields is not None:
        record.update(extra_fields)

    with metadata_file.open("a", encoding="utf-8") as opened_file:
        opened_file.write(json.dumps(record, ensure_ascii=False) + "\n")
