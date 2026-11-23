"""Find established human artists for artists.txt from Pixiv's pre-AI monthly rankings.

Why these artists can be trusted as human:
    - They reached the all-ages monthly illust ranking between RANK_FIRST_YEAR and
      RANK_LAST_YEAR, i.e. before image generators went public (NovelAI / SD: late 2022).
    - None of their latest works carries Pixiv's AI flag or an AI tag.

An artist is kept only if their latest works also contain at least MIN_USABLE_WORKS
works that scrape_pixiv_real.py would download (published on/after MIN_CREATE_DATE,
all-ages, no NSFW tag), so every kept artist actually adds test images.

Output: artists_candidates.txt in this folder, in artists.txt format, most-charted first.
Review it, then copy the lines you want into artists.txt and run pixiv_download_real.bat.

Usage (run from the project root):
    python data_pipeline/scrape_pixiv/find_artists.py
    (or double-click pixiv_find_artists.bat)

Auth: same refresh_token.txt as the other scrapers.
"""
import time
from datetime import date, timedelta

from pixiv_common import (
    AI_TYPE_GENERATED,
    ALLOWED_WORK_TYPE,
    MIN_CREATE_DATE,
    REQUEST_INTERVAL,
    SCRIPT_DIR,
    check_api_error,
    get_next_offset,
    get_sfw_skip_reason,
    has_ai_tag,
    login,
)
from scrape_pixiv_real import ARTIST_FILE, load_artist_ids

# ================== Constants ==================
OUTPUT_FILE = SCRIPT_DIR / "artists_candidates.txt"

RANK_FIRST_YEAR = 2019  # rankings from these years only: before public image generators
RANK_LAST_YEAR = 2021
RANKING_MODE = "month"  # all-ages monthly illust ranking (R-18 rankings are separate modes)
RANKING_PAGES = 3  # 30 works per page -> top 90 of each month

WANTED_ARTISTS = 150  # stop once this many artists are kept
MIN_USABLE_WORKS = 3  # usable recent works an artist must have among their latest ones
LATEST_WORKS_PAGES = 1  # 30 illusts per page; how far back to look per artist


# ================== Ranking ==================
def get_month_end_dates():
    """Return the last day of every month from RANK_FIRST_YEAR to RANK_LAST_YEAR (ISO strings)."""
    month_ends = []
    for year in range(RANK_FIRST_YEAR, RANK_LAST_YEAR + 1):
        for month in range(1, 13):
            if month == 12:
                next_month_start = date(year + 1, 1, 1)
            else:
                next_month_start = date(year, month + 1, 1)
            month_end = next_month_start - timedelta(days=1)
            month_ends.append(month_end.isoformat())
    return month_ends


def collect_ranked_artists(api):
    """Return {user_id: {"name": str, "months": int}} for every artist in the monthly rankings.

    "months" counts in how many months the artist charted (at most once per month).
    """
    ranked_artists = {}
    for month_end in get_month_end_dates():
        users_this_month = set()
        offset = 0
        page_count = 0
        while offset is not None and page_count < RANKING_PAGES:
            result = api.illust_ranking(mode=RANKING_MODE, date=month_end, offset=offset)
            check_api_error(result)
            time.sleep(REQUEST_INTERVAL)
            page_count = page_count + 1

            for illust in result.illusts:
                user_id = illust.user.id
                if user_id in users_this_month:
                    continue
                users_this_month.add(user_id)
                if user_id not in ranked_artists:
                    ranked_artists[user_id] = {"name": illust.user.name, "months": 0}
                ranked_artists[user_id]["months"] = ranked_artists[user_id]["months"] + 1

            offset = get_next_offset(api, result)

        print(f"Ranking {month_end}: {len(ranked_artists)} artists so far")
    return ranked_artists


def get_months_charted(artist_item):
    """Sort key: number of months an artist charted."""
    return artist_item[1]["months"]


# ================== Artist check ==================
def check_artist(api, user_id):
    """Look at an artist's latest illusts and count usable and AI works.

    Returns:
        tuple[int, int]: (usable recent works, AI-flagged or AI-tagged works).
    """
    usable_count = 0
    ai_count = 0
    offset = 0
    page_count = 0
    while offset is not None and page_count < LATEST_WORKS_PAGES:
        result = api.user_illusts(user_id, type=ALLOWED_WORK_TYPE, offset=offset)
        check_api_error(result)
        time.sleep(REQUEST_INTERVAL)
        page_count = page_count + 1

        for illust in result.illusts:
            if illust.illust_ai_type == AI_TYPE_GENERATED or has_ai_tag(illust):
                ai_count = ai_count + 1
                continue
            if illust.create_date[:10] < MIN_CREATE_DATE:
                continue
            if get_sfw_skip_reason(illust) is not None:
                continue
            usable_count = usable_count + 1

        offset = get_next_offset(api, result)
    return usable_count, ai_count


def main():
    """Collect ranked artists, check each one, write the kept ones to OUTPUT_FILE."""
    # Artists already in artists.txt are skipped
    existing_ids = set()
    if ARTIST_FILE.exists():
        for artist_id in load_artist_ids():
            existing_ids.add(artist_id)
    print(f"{len(existing_ids)} artists already in {ARTIST_FILE.name}")

    api = login()
    ranked_artists = collect_ranked_artists(api)

    # Most-charted artists first: the most established ones
    ranked_items = list(ranked_artists.items())
    ranked_items.sort(key=get_months_charted, reverse=True)
    print(f"{len(ranked_items)} ranked artists, checking them until {WANTED_ARTISTS} are kept")

    kept_lines = []
    checked_count = 0
    for user_id, info in ranked_items:
        if len(kept_lines) >= WANTED_ARTISTS:
            break
        if user_id in existing_ids:
            continue

        usable_count, ai_count = check_artist(api, user_id)
        checked_count = checked_count + 1
        is_kept = usable_count >= MIN_USABLE_WORKS and ai_count == 0
        if is_kept:
            kept_lines.append(f"{user_id}  # {info['name']} (charted {info['months']} months "
                              f"{RANK_FIRST_YEAR}-{RANK_LAST_YEAR}, {usable_count} usable recent works)")
        print(f"[{len(kept_lines)}/{WANTED_ARTISTS}] {user_id} {info['name']}: months={info['months']}, "
              f"usable={usable_count}, ai={ai_count}, kept={is_kept}")

    header = [
        f"# Candidates from find_artists.py ({date.today().isoformat()}): artists in Pixiv's all-ages",
        f"# monthly ranking {RANK_FIRST_YEAR}-{RANK_LAST_YEAR}, no AI work among their latest illusts,",
        f"# at least {MIN_USABLE_WORKS} usable works since {MIN_CREATE_DATE}. Copy the lines you want into artists.txt.",
        "",
    ]
    OUTPUT_FILE.write_text("\n".join(header + kept_lines) + "\n", encoding="utf-8")
    print(f"Done. Checked {checked_count}, kept {len(kept_lines)} artists -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
