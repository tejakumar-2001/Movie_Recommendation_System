from concurrent.futures import ThreadPoolExecutor
import os
import re
from urllib.parse import quote_plus

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TMDB_BASE_URL = "https://api.tmdb.org/3"

MOODS = [
    ("happy", "Happy & Feel-Good"),
    ("excited", "Excited & Thrilling"),
    ("relaxed", "Relaxed & Cozy"),
    ("thoughtful", "Thoughtful & Mind-Bending"),
    ("romantic", "Romantic & Heartwarming"),
    ("dark", "Dark & Intense"),
]

MOOD_TO_GENRE_ID = {
    "happy": "35",       # Comedy
    "excited": "28",     # Action
    "relaxed": "16",     # Animation
    "thoughtful": "878", # Science Fiction
    "romantic": "10749", # Romance
    "dark": "53",        # Thriller
}

# TMDB genre IDs and display names.
GENRE_ID_TO_NAME = {
    28: "Action",
    12: "Adventure",
    16: "Animation",
    35: "Comedy",
    80: "Crime",
    99: "Documentary",
    18: "Drama",
    10751: "Family",
    14: "Fantasy",
    36: "History",
    27: "Horror",
    10402: "Music",
    9648: "Mystery",
    10749: "Romance",
    878: "Science Fiction",
    53: "Thriller",
    10752: "War",
    37: "Western",
}

GENRE_ALIASES = (
    ("science fiction", 878),
    ("sci-fi", 878),
    ("scifi", 878),
    ("sci fi", 878),
    ("space", 878),
    ("alien", 878),
    ("time travel", 878),
    ("rom-com", 10749),
    ("romcom", 10749),
    ("action", 28),
    ("fight", 28),
    ("superhero", 28),
    ("adventure", 12),
    ("animated", 16),
    ("animation", 16),
    ("cartoon", 16),
    ("comedy", 35),
    ("comedies", 35),
    ("funny", 35),
    ("hilarious", 35),
    ("laugh", 35),
    ("crime", 80),
    ("heist", 80),
    ("mafia", 80),
    ("detective", 80),
    ("documentary", 99),
    ("documentaries", 99),
    ("drama", 18),
    ("emotional", 18),
    ("family", 10751),
    ("kids", 10751),
    ("fantasy", 14),
    ("magic", 14),
    ("history", 36),
    ("historical", 36),
    ("biopic", 36),
    ("horror", 27),
    ("scary", 27),
    ("spooky", 27),
    ("ghost", 27),
    ("musical", 10402),
    ("music", 10402),
    ("mystery", 9648),
    ("whodunit", 9648),
    ("twist", 9648),
    ("romantic", 10749),
    ("romance", 10749),
    ("love", 10749),
    ("thriller", 53),
    ("suspense", 53),
    ("mind-bending", 53),
    ("mind bending", 53),
    ("war", 10752),
    ("western", 37),
)

LANGUAGE_ALIASES = (
    ("telugu", "te", "Telugu"),
    ("hindi", "hi", "Hindi"),
    ("bollywood", "hi", "Hindi"),
    ("tamil", "ta", "Tamil"),
    ("malayalam", "ml", "Malayalam"),
    ("kannada", "kn", "Kannada"),
    ("korean", "ko", "Korean"),
    ("k-drama", "ko", "Korean"),
    ("japanese", "ja", "Japanese"),
    ("anime", "ja", "Japanese"),
    ("spanish", "es", "Spanish"),
    ("french", "fr", "French"),
    ("english", "en", "English"),
    ("hollywood", "en", "English"),
)

NL_INTENT_WORDS = {
    "suggest",
    "recommend",
    "recommendation",
    "recommendations",
    "find",
    "show",
    "give",
    "list",
    "best",
    "top",
    "good",
    "great",
    "popular",
    "latest",
    "recent",
    "new",
    "movie",
    "movies",
    "film",
    "films",
    "watch",
    "like",
    "similar",
    "rated",
    "rating",
    "above",
    "under",
    "over",
    "short",
    "long",
    "after",
    "before",
    "since",
    "with",
    "from",
}

# Built-in fallback catalog if TMDB is temporarily unreachable.
CATALOG = [
    {
        "id": 24428,
        "title": "The Avengers",
        "vote_average": 7.7,
        "release_date": "2012-04-25",
        "runtime": 143,
        "poster_path": "",
        "genres": [{"id": 878, "name": "Science Fiction"}, {"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}],
        "overview": "When an unexpected enemy emerges that threatens global safety, Nick Fury brings together a team of superheroes to pull the world back from the brink.",
        "moods": ["excited", "happy"],
    },
    {
        "id": 299534,
        "title": "Avengers: Endgame",
        "vote_average": 8.3,
        "release_date": "2019-04-24",
        "runtime": 181,
        "poster_path": "",
        "genres": [{"id": 12, "name": "Adventure"}, {"id": 878, "name": "Science Fiction"}, {"id": 28, "name": "Action"}],
        "overview": "After the devastating events of Infinity War, the remaining Avengers assemble once more to reverse Thanos' actions and restore balance.",
        "moods": ["excited", "thoughtful"],
    },
    {
        "id": 157336,
        "title": "Interstellar",
        "vote_average": 8.4,
        "release_date": "2014-11-05",
        "runtime": 169,
        "poster_path": "",
        "genres": [{"id": 12, "name": "Adventure"}, {"id": 18, "name": "Drama"}, {"id": 878, "name": "Science Fiction"}],
        "overview": "A team of explorers travels through a wormhole in space in an attempt to ensure humanity's survival.",
        "moods": ["thoughtful", "excited"],
    },
    {
        "id": 27205,
        "title": "Inception",
        "vote_average": 8.4,
        "release_date": "2010-07-15",
        "runtime": 148,
        "poster_path": "",
        "genres": [{"id": 28, "name": "Action"}, {"id": 878, "name": "Science Fiction"}, {"id": 53, "name": "Thriller"}],
        "overview": "A thief who steals corporate secrets through dream-sharing technology is tasked with planting an idea into a CEO's mind.",
        "moods": ["thoughtful", "excited", "dark"],
    },
    {
        "id": 155,
        "title": "The Dark Knight",
        "vote_average": 8.5,
        "release_date": "2008-07-16",
        "runtime": 152,
        "poster_path": "",
        "genres": [{"id": 28, "name": "Action"}, {"id": 80, "name": "Crime"}, {"id": 18, "name": "Drama"}, {"id": 53, "name": "Thriller"}],
        "overview": "Batman faces the Joker, a criminal mastermind who plunges Gotham City into anarchy.",
        "moods": ["excited", "dark"],
    },
    {
        "id": 496243,
        "title": "Parasite",
        "vote_average": 8.5,
        "release_date": "2019-05-30",
        "runtime": 132,
        "poster_path": "",
        "genres": [{"id": 35, "name": "Comedy"}, {"id": 53, "name": "Thriller"}, {"id": 18, "name": "Drama"}],
        "overview": "Greed and class discrimination threaten the newly formed symbiotic relationship between a wealthy family and a destitute clan.",
        "moods": ["thoughtful", "dark"],
    },
    {
        "id": 129,
        "title": "Spirited Away",
        "vote_average": 8.5,
        "release_date": "2001-07-20",
        "runtime": 125,
        "poster_path": "",
        "genres": [{"id": 16, "name": "Animation"}, {"id": 10751, "name": "Family"}, {"id": 14, "name": "Fantasy"}],
        "overview": "A young girl wanders into a world ruled by gods, witches, and spirits where humans are changed into beasts.",
        "moods": ["relaxed", "happy", "thoughtful"],
    },
    {
        "id": 278,
        "title": "The Shawshank Redemption",
        "vote_average": 8.7,
        "release_date": "1994-09-23",
        "runtime": 142,
        "poster_path": "",
        "genres": [{"id": 18, "name": "Drama"}, {"id": 80, "name": "Crime"}],
        "overview": "Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency.",
        "moods": ["thoughtful", "happy"],
    },
    {
        "id": 120467,
        "title": "The Grand Budapest Hotel",
        "vote_average": 8.1,
        "release_date": "2014-02-26",
        "runtime": 99,
        "poster_path": "",
        "genres": [{"id": 35, "name": "Comedy"}, {"id": 18, "name": "Drama"}],
        "overview": "A renowned concierge at a famous European hotel and his lobby boy become entangled in the theft of a priceless painting.",
        "moods": ["happy", "relaxed"],
    },
    {
        "id": 313369,
        "title": "La La Land",
        "vote_average": 7.9,
        "release_date": "2016-11-29",
        "runtime": 128,
        "poster_path": "",
        "genres": [{"id": 35, "name": "Comedy"}, {"id": 18, "name": "Drama"}, {"id": 10749, "name": "Romance"}],
        "overview": "While navigating their careers in Los Angeles, a pianist and an actress fall in love while chasing their dreams.",
        "moods": ["romantic", "happy", "relaxed"],
    },
    {
        "id": 76341,
        "title": "Mad Max: Fury Road",
        "vote_average": 7.6,
        "release_date": "2015-05-13",
        "runtime": 120,
        "poster_path": "",
        "genres": [{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 878, "name": "Science Fiction"}],
        "overview": "In a post-apocalyptic wasteland, a woman rebels against a tyrannical ruler in search of her homeland with the aid of a drifter.",
        "moods": ["excited"],
    },
    {
        "id": 329865,
        "title": "Arrival",
        "vote_average": 7.6,
        "release_date": "2016-11-10",
        "runtime": 116,
        "poster_path": "",
        "genres": [{"id": 18, "name": "Drama"}, {"id": 878, "name": "Science Fiction"}, {"id": 9648, "name": "Mystery"}],
        "overview": "A linguist works with the military to communicate with alien lifeforms after twelve mysterious spacecraft appear around the world.",
        "moods": ["thoughtful", "relaxed"],
    },
    {
        "id": 546554,
        "title": "Knives Out",
        "vote_average": 7.8,
        "release_date": "2019-11-27",
        "runtime": 130,
        "poster_path": "",
        "genres": [{"id": 35, "name": "Comedy"}, {"id": 80, "name": "Crime"}, {"id": 9648, "name": "Mystery"}, {"id": 53, "name": "Thriller"}],
        "overview": "A sharp detective investigates the death of the patriarch of an eccentric, combative family.",
        "moods": ["happy", "thoughtful", "excited"],
    },
    {
        "id": 152601,
        "title": "Her",
        "vote_average": 7.9,
        "release_date": "2013-12-18",
        "runtime": 126,
        "poster_path": "",
        "genres": [{"id": 18, "name": "Drama"}, {"id": 10749, "name": "Romance"}, {"id": 878, "name": "Science Fiction"}],
        "overview": "In a near future, a lonely writer develops an unlikely relationship with an intelligent operating system.",
        "moods": ["romantic", "thoughtful", "relaxed"],
    },
    {
        "id": 438631,
        "title": "Dune",
        "vote_average": 7.8,
        "release_date": "2021-09-15",
        "runtime": 155,
        "poster_path": "",
        "genres": [{"id": 878, "name": "Science Fiction"}, {"id": 12, "name": "Adventure"}],
        "overview": "A gifted young man must travel to the most dangerous planet in the universe to ensure the future of his family and people.",
        "moods": ["excited", "thoughtful"],
    },
    {
        "id": 324857,
        "title": "Spider-Man: Into the Spider-Verse",
        "vote_average": 8.4,
        "release_date": "2018-12-06",
        "runtime": 117,
        "poster_path": "",
        "genres": [{"id": 16, "name": "Animation"}, {"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 878, "name": "Science Fiction"}],
        "overview": "Teen Miles Morales becomes the Spider-Man of his universe and must join others from alternate dimensions to stop a threat.",
        "moods": ["happy", "excited"],
    },
]

# Official search URL builders used ONLY when TMDB confirms a movie is available on that provider.
PROVIDER_URL_TEMPLATES = (
    ("hotstar", "https://www.hotstar.com/in/explore?search_query={q}"),
    ("amazon prime", "https://www.primevideo.com/search/ref=atv_nb_sr?phrase={q}"),
    ("amazon video", "https://www.primevideo.com/search/ref=atv_nb_sr?phrase={q}"),
    ("netflix", "https://www.netflix.com/search?q={q}"),
    ("apple tv", "https://tv.apple.com/search?term={q}"),
    ("youtube", "https://www.youtube.com/results?search_query={q}+movie"),
    ("zee5", "https://www.zee5.com/search?q={q}"),
    ("sonyliv", "https://www.sonyliv.com/search/{q}"),
    ("sony liv", "https://www.sonyliv.com/search/{q}"),
    ("jiocinema", "https://www.jiocinema.com/search/{q}"),
    ("jio cinema", "https://www.jiocinema.com/search/{q}"),
    ("mubi", "https://mubi.com/en/search/films?query={q}"),
    ("google play", "https://play.google.com/store/search?q={q}&c=movies"),
    ("mx player", "https://www.mxplayer.in/movie?search={q}"),
    ("lionsgate", "https://lionsgateplay.com/search?q={q}"),
)


def _get_tmdb_auth():
    """Return (api_key, bearer_token) from environment variables."""
    raw_token = os.getenv("TMDB_READ_ACCESS_TOKEN", "").strip()
    raw_key = os.getenv("TMDB_API_KEY", "").strip()
    if not raw_token and raw_key.startswith("eyJ") and raw_key.count(".") == 2:
        return "", raw_key
    return raw_key, raw_token


def is_tmdb_configured():
    api_key, bearer_token = _get_tmdb_auth()
    return bool(api_key or bearer_token)


def get_tmdb_region():
    return (os.getenv("TMDB_REGION", "IN") or "IN").strip().upper()


def _tmdb_get(endpoint, params=None):
    api_key, bearer_token = _get_tmdb_auth()
    if not api_key and not bearer_token:
        return None
    query = {"language": "en-US"}
    headers = {"accept": "application/json"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    else:
        query["api_key"] = api_key
    if params:
        query.update(params)
    try:
        response = requests.get(
            f"{TMDB_BASE_URL}/{endpoint.lstrip('/')}",
            params=query,
            headers=headers,
            timeout=8,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def _movie_text(movie):
    genre_names = " ".join(g["name"] for g in movie.get("genres", []))
    moods = " ".join(movie.get("moods", []))
    return f"{movie.get('title', '')} {genre_names} {moods} {movie.get('overview', '')}"


def _build_provider_url(provider_name, title, fallback_link=""):
    encoded = quote_plus((title or "").strip())
    low_name = (provider_name or "").lower()
    if encoded:
        for keyword, template in PROVIDER_URL_TEMPLATES:
            if keyword in low_name:
                return template.format(q=encoded)
    return fallback_link


def _attach_provider_urls(items, title, fallback_link=""):
    enriched = []
    for item in items:
        entry = dict(item)
        entry["url"] = _build_provider_url(item.get("provider_name", ""), title, fallback_link)
        enriched.append(entry)
    return enriched


def _extract_watch_providers(raw_watch_providers, title=""):
    """Return ONLY available regional Stream/Free/Rent/Buy providers, or None if unavailable."""
    if not raw_watch_providers:
        return None
    results = raw_watch_providers.get("results") or {}
    region_code = get_tmdb_region()
    region_data = results.get(region_code)
    if not region_data:
        return None

    fallback_link = region_data.get("link", "")
    stream = _attach_provider_urls(region_data.get("flatrate", []), title, fallback_link)
    free = _attach_provider_urls(
        list(region_data.get("free", [])) + list(region_data.get("ads", [])),
        title,
        fallback_link,
    )
    rent = _attach_provider_urls(region_data.get("rent", []), title, fallback_link)
    buy = _attach_provider_urls(region_data.get("buy", []), title, fallback_link)

    if not (stream or free or rent or buy):
        return None

    # Deduplicated flat list across categories for compact display on search cards.
    unique_providers = []
    seen = set()
    for p in stream + free + rent + buy:
        pid = p.get("provider_id") or p.get("provider_name")
        if pid and pid not in seen:
            seen.add(pid)
            unique_providers.append(p)

    return {
        "region": region_code,
        "link": fallback_link,
        "stream": stream,
        "free": free,
        "rent": rent,
        "buy": buy,
        "all_available": unique_providers,
    }


def get_movie_watch_providers(movie_id, title=""):
    """Fetch available watch providers for a single movie in TMDB_REGION."""
    data = _tmdb_get(f"movie/{movie_id}/watch/providers")
    return _extract_watch_providers(data, title=title)


def get_trending_movies():
    data = _tmdb_get("trending/movie/week")
    if data and data.get("results"):
        return data["results"][:8]
    return CATALOG[:8]


def get_popular_movies():
    data = _tmdb_get("movie/popular")
    if data and data.get("results"):
        return data["results"][:8]
    return CATALOG[8:16]


def _attach_watch_providers(results):
    if not results or not is_tmdb_configured():
        return results
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [
            executor.submit(get_movie_watch_providers, m["id"], m.get("title", ""))
            for m in results
        ]
        for movie, future in zip(results, futures):
            try:
                movie["watch_providers"] = future.result(timeout=8)
            except Exception:
                movie["watch_providers"] = None
    return results


def parse_natural_language_query(query):
    """Parse sentences like 'Suggest action movies with comedy' into TMDB discover filters."""
    raw = (query or "").strip()
    low = raw.lower()
    tokens = set(re.findall(r"[a-z]+", low))

    result = {
        "is_natural_language": False,
        "similar_title": None,
        "genre_ids": [],
        "language": None,
        "language_name": None,
        "year": None,
        "date_gte": None,
        "date_lte": None,
        "min_rating": None,
        "runtime_lte": None,
        "runtime_gte": None,
        "sort_by": "popularity.desc",
        "vote_count_gte": None,
        "chips": [],
    }
    if not raw:
        return result

    # 1. "movies like X" / "similar to X"
    like_match = re.search(
        r"(?:movies?|films?)?\s*(?:like|similar to)\s+[\"']?(.+?)[\"']?$",
        low,
    )
    if like_match and (
        "like " in low or "similar to " in low
    ) and not any(w in tokens for w in ("feel", "feeling")):
        candidate = like_match.group(1).strip(" .?!\"'")
        if candidate and candidate not in {"this", "that", "these", "those", "it"}:
            result["is_natural_language"] = True
            result["similar_title"] = candidate
            result["chips"].append(f"Similar to: {candidate.title()}")
            return result

    # 2. Genres
    genre_ids = []
    for phrase, gid in GENRE_ALIASES:
        if re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", low):
            if gid not in genre_ids:
                genre_ids.append(gid)
            if phrase in ("rom-com", "romcom") and 35 not in genre_ids:
                genre_ids.append(35)
    result["genre_ids"] = genre_ids

    # 3. Language
    for phrase, code, label in LANGUAGE_ALIASES:
        if re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", low):
            result["language"] = code
            result["language_name"] = label
            if phrase == "anime" and 16 not in result["genre_ids"]:
                result["genre_ids"].append(16)
            break

    # 4. Year / range / decade
    after_match = re.search(r"\b(?:after|past|newer than)\s+(19\d\d|20\d\d)\b", low)
    since_match = re.search(r"\bsince\s+(19\d\d|20\d\d)\b", low)
    before_match = re.search(r"\b(?:before|older than)\s+(19\d\d|20\d\d)\b", low)
    decade_match = re.search(r"\b(19\d0|20\d0|80|90)s\b", low)
    year_match = re.search(r"\b(?:from|in|of|year)?\s*(19\d\d|20\d\d)\b", low)

    if after_match:
        yr = int(after_match.group(1))
        result["date_gte"] = f"{yr + 1}-01-01"
        result["chips"].append(f"After {yr}")
    elif since_match:
        yr = int(since_match.group(1))
        result["date_gte"] = f"{yr}-01-01"
        result["chips"].append(f"From {yr}")
    elif before_match:
        yr = int(before_match.group(1))
        result["date_lte"] = f"{yr - 1}-12-31"
        result["chips"].append(f"Before {yr}")
    elif decade_match:
        dec = decade_match.group(1)
        start_year = int(f"19{dec}") if len(dec) == 2 else int(dec)
        result["date_gte"] = f"{start_year}-01-01"
        result["date_lte"] = f"{start_year + 9}-12-31"
        result["chips"].append(f"{start_year}s")
    elif year_match:
        yr = int(year_match.group(1))
        # Only treat bare 4-digit year as NL filter if accompanied by other NL clues.
        if year_match.group(0).strip() != str(yr) or genre_ids or result["language"] or (tokens & NL_INTENT_WORDS):
            result["year"] = yr
            result["chips"].append(f"Year: {yr}")

    # 5. Rating
    rating_match = re.search(
        r"(?:rated\s+(?:above|over)|rating\s*(?:>|>=|above|over)|above|over)\s*(\d(?:\.\d)?)\b",
        low,
    )
    if not rating_match:
        rating_match = re.search(r"\b(\d(?:\.\d)?)\s*\+", low)
    if rating_match:
        val = float(rating_match.group(1))
        if 1.0 <= val <= 10.0:
            result["min_rating"] = val
            result["vote_count_gte"] = 100
            result["chips"].append(f"Rating: ≥ {val:g}")

    # 6. Runtime
    under_match = re.search(r"\bunder\s+(\d{2,3})\s*(?:min|mins|minutes)?\b", low)
    over_runtime_match = re.search(r"\bover\s+(\d{2,3})\s*(?:min|mins|minutes)\b", low)
    if under_match:
        mins = int(under_match.group(1))
        result["runtime_lte"] = mins
        result["chips"].append(f"Runtime: ≤ {mins} min")
    elif "short" in tokens:
        result["runtime_lte"] = 100
        result["chips"].append("Short (≤ 100 min)")
    if over_runtime_match:
        mins = int(over_runtime_match.group(1))
        result["runtime_gte"] = mins
        result["chips"].append(f"Runtime: ≥ {mins} min")
    elif "long" in tokens:
        result["runtime_gte"] = 140
        result["chips"].append("Long (≥ 140 min)")

    # 7. Sort order
    if any(w in tokens for w in ("best", "top", "highest", "acclaimed", "greatest")):
        result["sort_by"] = "vote_average.desc"
        result["vote_count_gte"] = max(result["vote_count_gte"] or 0, 200)
        result["chips"].append("Sort: Top Rated")
    elif any(w in tokens for w in ("latest", "recent", "newest", "new")):
        result["sort_by"] = "primary_release_date.desc"
        result["vote_count_gte"] = max(result["vote_count_gte"] or 0, 20)
        result["chips"].append("Sort: Latest")

    # Decide if query is a natural-language discovery sentence vs. a movie title.
    has_filters = bool(
        result["genre_ids"]
        or result["language"]
        or result["year"]
        or result["date_gte"]
        or result["date_lte"]
        or result["min_rating"] is not None
        or result["runtime_lte"] is not None
        or result["runtime_gte"] is not None
    )
    has_intent = bool(tokens & NL_INTENT_WORDS)
    word_count = len(raw.split())

    # Trigger NL search when filters exist alongside intent words, multiple filters, or language/genre phrases.
    if has_filters and (
        has_intent
        or len(result["genre_ids"]) >= 2
        or bool(result["language"])
        or bool(result["min_rating"])
        or bool(result["date_gte"])
        or bool(result["date_lte"])
        or (word_count == 1 and bool(result["genre_ids"]))
    ):
        result["is_natural_language"] = True

    if result["is_natural_language"]:
        chips = []
        if result["genre_ids"]:
            names = [GENRE_ID_TO_NAME[g] for g in result["genre_ids"] if g in GENRE_ID_TO_NAME]
            chips.append("Genres: " + " + ".join(names))
        if result["language_name"]:
            chips.append(f"Language: {result['language_name']}")
        result["chips"] = chips + result["chips"]

    return result


def _fallback_filter_catalog(parsed):
    matches = []
    target_genres = {GENRE_ID_TO_NAME[g].lower() for g in parsed["genre_ids"] if g in GENRE_ID_TO_NAME}
    for movie in CATALOG:
        movie_genres = {g["name"].lower() for g in movie.get("genres", [])}
        if target_genres and not target_genres.issubset(movie_genres):
            continue
        year_str = (movie.get("release_date") or "")[:4]
        year_num = int(year_str) if year_str.isdigit() else 0
        if parsed["year"] and year_num != parsed["year"]:
            continue
        if parsed["date_gte"] and (movie.get("release_date") or "") < parsed["date_gte"]:
            continue
        if parsed["date_lte"] and (movie.get("release_date") or "") > parsed["date_lte"]:
            continue
        if parsed["min_rating"] is not None and (movie.get("vote_average") or 0) < parsed["min_rating"]:
            continue
        if parsed["runtime_lte"] is not None and (movie.get("runtime") or 999) > parsed["runtime_lte"]:
            continue
        if parsed["runtime_gte"] is not None and (movie.get("runtime") or 0) < parsed["runtime_gte"]:
            continue
        matches.append(dict(movie))

    if not matches and target_genres:
        matches = [
            dict(m)
            for m in CATALOG
            if target_genres & {g["name"].lower() for g in m.get("genres", [])}
        ]
    if parsed["sort_by"] == "vote_average.desc":
        matches.sort(key=lambda m: m.get("vote_average") or 0, reverse=True)
    elif parsed["sort_by"] == "primary_release_date.desc":
        matches.sort(key=lambda m: m.get("release_date") or "", reverse=True)
    return matches


def search_movies(query, include_providers=False):
    q = (query or "").strip()
    if not q:
        return []
    data = _tmdb_get("search/movie", {"query": q, "include_adult": "false"})
    if data and data.get("results"):
        results = [dict(m) for m in data["results"][:12]]
        if include_providers:
            _attach_watch_providers(results)
        return results
    q_low = q.lower()
    return [dict(movie) for movie in CATALOG if q_low in _movie_text(movie).lower()]


def smart_search_movies(query, include_providers=False):
    """Run natural-language discovery search when intent/filters are detected, else title search."""
    q = (query or "").strip()
    parsed = parse_natural_language_query(q)
    if not q:
        return [], parsed

    if not parsed["is_natural_language"]:
        return search_movies(q, include_providers=include_providers), parsed

    # "movies like X" / "similar to X"
    if parsed["similar_title"]:
        seed_matches = search_movies(parsed["similar_title"], include_providers=False)
        if seed_matches:
            seed = seed_matches[0]
            parsed["chips"] = [f"Similar to: {seed.get('title', parsed['similar_title'])}"]
            if is_tmdb_configured():
                rec_data = _tmdb_get(f"movie/{seed['id']}/recommendations")
                results = [dict(m) for m in (rec_data or {}).get("results", [])[:12]]
                if results:
                    if include_providers:
                        _attach_watch_providers(results)
                    return results, parsed
            return get_ai_recommendations(favourite_ids=[seed["id"]], limit=8), parsed
        return [], parsed

    # Structured TMDB discover query
    if is_tmdb_configured():
        params = {
            "include_adult": "false",
            "sort_by": parsed["sort_by"],
        }
        if parsed["genre_ids"]:
            params["with_genres"] = ",".join(str(g) for g in parsed["genre_ids"])
        if parsed["language"]:
            params["with_original_language"] = parsed["language"]
        if parsed["year"]:
            params["primary_release_year"] = parsed["year"]
        if parsed["date_gte"]:
            params["primary_release_date.gte"] = parsed["date_gte"]
        if parsed["date_lte"]:
            params["primary_release_date.lte"] = parsed["date_lte"]
        if parsed["min_rating"] is not None:
            params["vote_average.gte"] = parsed["min_rating"]
        if parsed["vote_count_gte"]:
            params["vote_count.gte"] = parsed["vote_count_gte"]
        if parsed["runtime_lte"] is not None:
            params["with_runtime.lte"] = parsed["runtime_lte"]
        if parsed["runtime_gte"] is not None:
            params["with_runtime.gte"] = parsed["runtime_gte"]

        data = _tmdb_get("discover/movie", params)
        results = [dict(m) for m in (data or {}).get("results", [])[:12]]

        # If an AND genre combo returns nothing, fall back to OR so the user still gets suggestions.
        if not results and len(parsed["genre_ids"]) > 1:
            params["with_genres"] = "|".join(str(g) for g in parsed["genre_ids"])
            data = _tmdb_get("discover/movie", params)
            results = [dict(m) for m in (data or {}).get("results", [])[:12]]

        if results:
            if include_providers:
                _attach_watch_providers(results)
            return results, parsed

    return _fallback_filter_catalog(parsed), parsed


def get_movie_details(movie_id):
    data = _tmdb_get(f"movie/{movie_id}", {"append_to_response": "watch/providers"})
    if data and data.get("id"):
        data["watch_providers"] = _extract_watch_providers(
            data.get("watch/providers"),
            title=data.get("title", ""),
        )
        return data
    for movie in CATALOG:
        if movie["id"] == movie_id:
            result = dict(movie)
            result["watch_providers"] = None
            return result
    return None


def get_ai_recommendations(favourite_ids=None, limit=8):
    favourite_ids = list(favourite_ids or [])
    fav_set = set(favourite_ids)

    if favourite_ids and is_tmdb_configured():
        collected = []
        seen_ids = set(fav_set)
        for fav_id in favourite_ids[:3]:
            data = _tmdb_get(f"movie/{fav_id}/recommendations")
            for movie in (data or {}).get("results", []):
                mid = movie.get("id")
                if mid and mid not in seen_ids:
                    seen_ids.add(mid)
                    rec = dict(movie)
                    rec["reason"] = "Recommended by TMDB based on your favourites."
                    collected.append(rec)
                    if len(collected) >= limit:
                        return collected
        if collected:
            return collected

    fav_indices = [i for i, m in enumerate(CATALOG) if m["id"] in fav_set]
    if fav_indices:
        corpus = [_movie_text(m) for m in CATALOG]
        matrix = TfidfVectorizer(stop_words="english").fit_transform(corpus)
        fav_vector = matrix[fav_indices].mean(axis=0)
        scores = cosine_similarity(fav_vector.A, matrix).flatten()
        ranked = sorted(
            ((idx, float(score)) for idx, score in enumerate(scores) if CATALOG[idx]["id"] not in fav_set),
            key=lambda item: item[1],
            reverse=True,
        )
        fav_titles = [CATALOG[i]["title"] for i in fav_indices[:2]]
        base_reason = f"Similar to {', '.join(fav_titles)}"
        results = []
        for idx, score in ranked[:limit]:
            movie = dict(CATALOG[idx])
            genres = ", ".join(g["name"] for g in movie.get("genres", [])[:2])
            movie["reason"] = f"{base_reason} · {genres}" if score > 0.01 else f"Top-rated {genres} pick for you."
            results.append(movie)
        return results

    if not favourite_ids and is_tmdb_configured():
        data = _tmdb_get("movie/top_rated")
        if data and data.get("results"):
            results = []
            for m in data["results"][:limit]:
                movie = dict(m)
                rating = movie.get("vote_average")
                rating_text = f"{rating:.1f}/10" if isinstance(rating, (int, float)) else "top-rated"
                movie["reason"] = f"Acclaimed TMDB pick ({rating_text})."
                results.append(movie)
            return results

    ranked = sorted(CATALOG, key=lambda m: m["vote_average"], reverse=True)[:limit]
    results = []
    for m in ranked:
        movie = dict(m)
        genres = ", ".join(g["name"] for g in movie.get("genres", [])[:2])
        movie["reason"] = f"Highly rated {genres} film ({movie['vote_average']}/10)."
        results.append(movie)
    return results


def get_mood_recommendations(mood):
    mood_key = (mood or "").strip().lower()
    if not mood_key:
        return []
    genre_id = MOOD_TO_GENRE_ID.get(mood_key)
    if genre_id:
        data = _tmdb_get("discover/movie", {"with_genres": genre_id, "sort_by": "popularity.desc"})
        if data and data.get("results"):
            return data["results"][:8]
    return [m for m in CATALOG if mood_key in m.get("moods", [])]


def get_chatbot_reply(message):
    text = (message or "").strip()
    if not text:
        return "Ask me for a genre, mood, or movie title — e.g. 'Suggest action movies with comedy'!"

    results, parsed = smart_search_movies(text, include_providers=False)
    if results:
        top = results[:3]
        summary = "; ".join(
            f"{m['title']} (⭐ {(m.get('vote_average') or 0):.1f})"
            + (f" — {m['overview'][:110]}..." if m.get("overview") else "")
            for m in top
        )
        prefix = (
            f"Matches for {', '.join(parsed['chips'])}: "
            if parsed["is_natural_language"] and parsed["chips"]
            else "Based on what you asked for, try: "
        )
        return prefix + summary

    top = sorted(CATALOG, key=lambda m: m["vote_average"], reverse=True)[:3]
    titles = ", ".join(f"{m['title']} (⭐ {m['vote_average']})" for m in top)
    return f"Here are three acclaimed picks you might enjoy: {titles}."
