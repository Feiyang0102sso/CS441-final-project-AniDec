"""Tag blocklists shared by the Pixiv scrapers.

Edit freely; scrape_pixiv_real.py imports this file at start-up.
The artist list lives in artists.txt, so other users can swap in their own.
Tag matching is case-insensitive and checks both the original tag and its English
translation. A work is skipped if ANY of its tags hits a list below.
"""

# ================== NSFW tags ==================
# Substring match: any tag CONTAINING one of these is blocked.
NSFW_TAG_KEYWORDS = [
    # explicit rating tags
    "r-18", "r18", "r-15", "r15", "nsfw", "18禁", "成人向け",
    # lewd in general
    "エロ", "えろ", "えっち", "sexy", "セクシー", "hentai", "ecchi", "fetish", "フェチ",
    # nudity
    "裸", "ヌード", "nude", "naked", "乳首", "nipple",
    # breasts
    "おっぱい", "巨乳", "爆乳", "貧乳", "下乳", "横乳", "谷間", "パイズリ",
    # underwear / revealing outfits
    "パンツ", "パンチラ", "胸チラ", "下着", "ランジェリー", "lingerie", "underwear", "panties",
    "水着", "ビキニ", "bikini", "swimsuit", "透け", "濡れ",
    # body-focused
    "お尻", "おしり", "太もも", "ふともも", "絶対領域", "腋", "足裏",
    # bondage / tentacles
    "緊縛", "bondage", "触手",
    # gore (R-18G)
    "グロ", "gore", "guro",
]

# Exact match: tags too short to match as substrings
# (e.g. "尻" would also hit "尻尾" = tail, which is common and harmless).
NSFW_TAGS_EXACT = [
    "尻", "胸", "えち",
]

# ================== AI tags ==================
# Works tagged like this are treated as AI-generated and skipped.
AI_TAG_KEYWORDS = [
    "aiイラスト", "aiアート", "ai生成", "ai作品", "ai绘画",
    "aiart", "ai art", "ai-generated", "ai generated", "aigenerated",
    "novelai", "stablediffusion", "stable diffusion", "nijijourney", "midjourney", "dall-e",
]

# Exact match: a bare "AI" tag (substring "ai" would hit far too many tags).
AI_TAGS_EXACT = [
    "ai",
]
