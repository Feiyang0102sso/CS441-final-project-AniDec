"""Download human-drawn anime illustrations from trusted Pixiv artists (real-image test set).

Why it is safe to use as test data:
    - Artists come from a hand-picked list (artists.txt), so works are human-drawn.
    - Only works published on/after MIN_CREATE_DATE are kept. The training source
      danbooru2024 ends at 2024-10-29, so these works cannot be in the training set.
    - SFW only: Pixiv's R-18 flag, sanity level and a tag blocklist are all checked.
    - Works flagged or tagged as AI-generated are skipped.

Usage (run from the project root):
    python data_pipeline/scrape_pixiv/scrape_pixiv_real.py following   # print the artists you follow
    python data_pipeline/scrape_pixiv/scrape_pixiv_real.py download    # download works of artists.txt
    (or double-click pixiv_following.bat / pixiv_download_real.bat)

Artists:
    artists.txt in this folder, one Pixiv user id per line ("#" starts a comment).
    It is gitignored; copy artists.example.txt to artists.txt to start your own list.
    `following` prints lines in that format.

Auth:
    Put your Pixiv refresh token (one line) in refresh_token.txt in this folder.
    The file is gitignored and shared with the future AI scraper in the same folder.
    Get the token with pixiv_auth.py or gppt (see README of pixivpy).
"""
import argparse
import json
import time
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
ARTIST_FILE = SCRIPT_DIR / "artists.txt"  # one Pixiv user id per line (gitignored)
ARTIST_TEMPLATE_FILE = SCRIPT_DIR / "artists.example.txt"  # committed empty template

OUTPUT_DIR = PROJECT_ROOT / "data" / "pixiv" / "real"
METADATA_FILE = PROJECT_ROOT / "data" / "pixiv" / "real_metadata.jsonl"

MIN_CREATE_DATE = "2024-11-01"  # YYYY-MM-DD; danbooru2024 uploads end 2024-10-29
MAX_WORKS_PER_ARTIST = 10  # keep the test set from being dominated by a few artists
ALLOWED_WORK_TYPE = "illust"  # skip manga and ugoira
MAX_SANITY_LEVEL = 2  # Pixiv sanity level: 2 = all ages; higher = more sensitive
AI_TYPE_GENERATED = 2  # illust_ai_type for AI works (1 = human confirmed on real data; 0 = unset)

REQUEST_INTERVAL = 1.5  # seconds to sleep between API calls / downloads
FOLLOW_RESTRICTS = ["public", "private"]  # public and private follows are listed separately


# ================== API helpers ==================
def check_api_error(result):
    """Raise with Pixiv's own message if a call failed (e.g. rate limit or bad token)."""
    if result.error:
        raise RuntimeError(f"Pixiv API error: {result.error}")


# ================== Auth ==================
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


# ================== Following list ==================
def print_following(api):
    """Print every artist the logged-in user follows, as lines ready to paste into artists.txt."""
    total = 0
    for restrict in FOLLOW_RESTRICTS:
        print(f"\n# --- {restrict} follows ---")
        query = {"user_id": api.user_id, "restrict": restrict}
        while query:
            result = api.user_following(**query)
            check_api_error(result)
            for preview in result.user_previews:
                user = preview.user
                print(f"{user.id}  # {user.name}")
                total = total + 1
            query = api.parse_qs(result.next_url)
            time.sleep(REQUEST_INTERVAL)

    print(f"\nTotal followed artists: {total}")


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


def get_skip_reason(illust):
    """Return why a work should be skipped, or None if it passes every filter."""
    if illust.type != ALLOWED_WORK_TYPE:
        return f"type={illust.type}"
    if illust.x_restrict != 0:
        return "r18"
    if illust.sanity_level > MAX_SANITY_LEVEL:
        return "sanity_level"
    if illust.illust_ai_type == AI_TYPE_GENERATED:
        return "ai_flag"

    tag_texts = get_tag_texts(illust)
    if find_blocked_tag(tag_texts, NSFW_TAG_KEYWORDS, NSFW_TAGS_EXACT) is not None:
        return "nsfw_tag"
    if find_blocked_tag(tag_texts, AI_TAG_KEYWORDS, AI_TAGS_EXACT) is not None:
        return "ai_tag"
    return None


def is_too_old(illust):
    """True if the work was published before MIN_CREATE_DATE (create_date starts with YYYY-MM-DD)."""
    publish_date = illust.create_date[:10]
    return publish_date < MIN_CREATE_DATE


# ================== Download ==================
def get_original_url(illust):
    """Return the original-resolution URL of the first page."""
    if illust.page_count == 1:
        return illust.meta_single_page.original_image_url
    return illust.meta_pages[0].image_urls.original


def load_done_ids():
    """Return the ids of works already recorded in METADATA_FILE."""
    done_ids = set()
    if not METADATA_FILE.exists():
        return done_ids
    with METADATA_FILE.open("r", encoding="utf-8") as metadata_file:
        for line in metadata_file:
            record = json.loads(line)
            done_ids.add(record["illust_id"])
    return done_ids


def save_work(api, illust):
    """Download the first page of a work and append its record to METADATA_FILE."""
    original_url = get_original_url(illust)
    suffix = Path(original_url).suffix
    file_name = f"{illust.id}_p0{suffix}"

    # Download to a .part file first, so an interrupted run never leaves a truncated
    # image that a later run would mistake for a finished one
    part_name = file_name + ".part"
    api.download(original_url, path=str(OUTPUT_DIR), name=part_name, replace=True)
    (OUTPUT_DIR / part_name).replace(OUTPUT_DIR / file_name)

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
    with METADATA_FILE.open("a", encoding="utf-8") as metadata_file:
        metadata_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def download_artist(api, artist_id, done_ids):
    """Walk an artist's works newest-first and save up to MAX_WORKS_PER_ARTIST that pass the filters."""
    kept_count = 0
    skip_counts = {}
    query = {"user_id": artist_id, "type": ALLOWED_WORK_TYPE}
    reached_old_works = False

    while query and not reached_old_works and kept_count < MAX_WORKS_PER_ARTIST:
        result = api.user_illusts(**query)
        check_api_error(result)
        time.sleep(REQUEST_INTERVAL)

        for illust in result.illusts:
            # Works are newest-first, so everything after this one is older too
            if is_too_old(illust):
                reached_old_works = True
                break

            if illust.id in done_ids:
                kept_count = kept_count + 1
            else:
                skip_reason = get_skip_reason(illust)
                if skip_reason is not None:
                    skip_counts[skip_reason] = skip_counts.get(skip_reason, 0) + 1
                    continue
                save_work(api, illust)
                done_ids.add(illust.id)
                kept_count = kept_count + 1
                time.sleep(REQUEST_INTERVAL)

            if kept_count >= MAX_WORKS_PER_ARTIST:
                break

        query = api.parse_qs(result.next_url)

    print(f"Artist {artist_id}: kept {kept_count}, skipped {skip_counts}")


def load_artist_ids():
    """Read Pixiv user ids from ARTIST_FILE: one id per line, "#" starts a comment."""
    if not ARTIST_FILE.exists():
        raise SystemExit(f"Artist list not found: {ARTIST_FILE}\n"
                         f"Copy {ARTIST_TEMPLATE_FILE.name} to {ARTIST_FILE.name} and add your artists.")

    artist_ids = []
    lines = ARTIST_FILE.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, start=1):
        content = line.split("#", 1)[0].strip()
        if content == "":
            continue
        if not content.isdigit():
            raise SystemExit(f"{ARTIST_FILE.name} line {line_number} is not a Pixiv user id: {line!r}")
        artist_id = int(content)
        if artist_id not in artist_ids:
            artist_ids.append(artist_id)

    if len(artist_ids) == 0:
        raise SystemExit(f"No artist ids in {ARTIST_FILE}. Add one id per line first.")
    return artist_ids


def download_all(api, artist_ids):
    """Download works for every artist in artist_ids."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    done_ids = load_done_ids()
    print(f"{len(artist_ids)} artists, {len(done_ids)} works already downloaded")
    print(f"Keeping works published on/after {MIN_CREATE_DATE}, max {MAX_WORKS_PER_ARTIST} per artist")

    for artist_id in artist_ids:
        download_artist(api, artist_id, done_ids)

    print(f"Done. Images in {OUTPUT_DIR}, metadata in {METADATA_FILE}")


def main():
    """Parse the sub-command and run it."""
    parser = argparse.ArgumentParser(description="Scrape human-drawn illustrations from Pixiv.")
    parser.add_argument("command", choices=["following", "download"],
                        help="following: print followed artists; download: fetch works of artists.txt")
    args = parser.parse_args()

    if args.command == "following":
        api = login()
        print_following(api)
    else:
        # Read the artist list first, so a typo there fails before any network call
        artist_ids = load_artist_ids()
        api = login()
        download_all(api, artist_ids)


if __name__ == "__main__":
    main()
