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
    The file is gitignored and shared with scrape_pixiv_ai.py.
    Get the token with pixiv_login.bat (pixiv_auth.py).
"""
import argparse
import time

from pixiv_common import (
    AI_TYPE_GENERATED,
    ALLOWED_WORK_TYPE,
    MIN_CREATE_DATE,
    PIXIV_DATA_DIR,
    REQUEST_INTERVAL,
    SCRIPT_DIR,
    check_api_error,
    get_next_offset,
    get_sfw_skip_reason,
    has_ai_tag,
    load_records,
    login,
    save_work,
)

# ================== Constants ==================
ARTIST_FILE = SCRIPT_DIR / "artists.txt"  # one Pixiv user id per line (gitignored)
ARTIST_TEMPLATE_FILE = SCRIPT_DIR / "artists.example.txt"  # committed empty template

OUTPUT_DIR = PIXIV_DATA_DIR / "real"
METADATA_FILE = PIXIV_DATA_DIR / "real_metadata.jsonl"

MAX_WORKS_PER_ARTIST = 15  # keep the test set from being dominated by a few artists
FOLLOW_RESTRICTS = ["public", "private"]  # public and private follows are listed separately


# ================== Following list ==================
def print_following(api):
    """Print every artist the logged-in user follows, as lines ready to paste into artists.txt."""
    total = 0
    for restrict in FOLLOW_RESTRICTS:
        print(f"\n# --- {restrict} follows ---")
        offset = 0
        while offset is not None:
            result = api.user_following(api.user_id, restrict=restrict, offset=offset)
            check_api_error(result)
            for preview in result.user_previews:
                user = preview.user
                print(f"{user.id}  # {user.name}")
                total = total + 1
            offset = get_next_offset(api, result)
            time.sleep(REQUEST_INTERVAL)

    print(f"\nTotal followed artists: {total}")


# ================== Filtering ==================
def get_skip_reason(illust):
    """Return why a work should be skipped, or None if it passes every filter."""
    sfw_reason = get_sfw_skip_reason(illust)
    if sfw_reason is not None:
        return sfw_reason
    if illust.illust_ai_type == AI_TYPE_GENERATED:
        return "ai_flag"
    if has_ai_tag(illust):
        return "ai_tag"
    return None


def is_too_old(illust):
    """True if the work was published before MIN_CREATE_DATE (create_date starts with YYYY-MM-DD)."""
    publish_date = illust.create_date[:10]
    return publish_date < MIN_CREATE_DATE


# ================== Download ==================
def download_artist(api, artist_id, done_ids):
    """Walk an artist's works newest-first and save up to MAX_WORKS_PER_ARTIST that pass the filters."""
    kept_count = 0
    skip_counts = {}
    offset = 0
    reached_old_works = False

    while offset is not None and not reached_old_works and kept_count < MAX_WORKS_PER_ARTIST:
        result = api.user_illusts(artist_id, type=ALLOWED_WORK_TYPE, offset=offset)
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
                save_work(api, illust, OUTPUT_DIR, METADATA_FILE)
                done_ids.add(illust.id)
                kept_count = kept_count + 1
                time.sleep(REQUEST_INTERVAL)

            if kept_count >= MAX_WORKS_PER_ARTIST:
                break

        offset = get_next_offset(api, result)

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
    done_ids = set()
    for record in load_records(METADATA_FILE):
        done_ids.add(record["illust_id"])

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
