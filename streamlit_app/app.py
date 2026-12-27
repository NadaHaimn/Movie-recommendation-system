"""Streamlit app for the Movie Recommendation System.

Builds the TF-IDF & cosine similarity model directly from `data/tmdb_5000_movies.csv`
and `data/tmdb_5000_credits.csv` inside `@st.cache_resource` so it runs reliably on
Streamlit Cloud without Git LFS or pickle version errors.
"""

import ast
import os
import re
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PLACEHOLDER_POSTER = "https://placehold.co/500x750/111827/22d3ee?text=No+Poster"

load_dotenv()


def get_tmdb_api_key() -> str:
    """Read TMDb API key from Streamlit Secrets or environment variables."""
    for key_name in ("TMBD_API_Key", "TMDB_API_KEY", "TMDB_API_Key"):
        try:
            if key_name in st.secrets:
                val = str(st.secrets[key_name]).strip()
                if val:
                    return val
        except Exception:
            pass
        env_val = os.getenv(key_name, "").strip()
        if env_val:
            return env_val
    return ""


API_KEY = get_tmdb_api_key()


def _extract_names(obj: str) -> list[str]:
    try:
        return [item["name"].replace(" ", "") for item in ast.literal_eval(obj)]
    except (ValueError, SyntaxError, TypeError):
        return []


def _extract_top_cast(obj: str) -> list[str]:
    try:
        return [item["name"].replace(" ", "") for item in ast.literal_eval(obj)[:3]]
    except (ValueError, SyntaxError, TypeError):
        return []


def _get_director(obj: str) -> str:
    try:
        for item in ast.literal_eval(obj):
            if item.get("job") == "Director":
                return item["name"].replace(" ", "")
    except (ValueError, SyntaxError, TypeError):
        pass
    return ""


@st.cache_resource(show_spinner="Building movie recommendation engine...")
def load_model_data():
    """Load CSVs from data/ and compute TF-IDF cosine similarity & weighted ratings."""
    movies_csv = DATA_DIR / "tmdb_5000_movies.csv"
    credits_csv = DATA_DIR / "tmdb_5000_credits.csv"

    if not movies_csv.exists() or not credits_csv.exists():
        raise FileNotFoundError(
            f"Expected `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in `{DATA_DIR}`."
        )

    movies_raw = pd.read_csv(movies_csv)
    credits_raw = pd.read_csv(credits_csv)

    if "title" in credits_raw.columns:
        credits_raw = credits_raw.drop(columns=["title"])
    credits_raw = credits_raw.rename(columns={"movie_id": "id"})

    merged = movies_raw.merge(credits_raw, on="id")
    df = merged[
        ["id", "title", "overview", "genres", "keywords", "cast", "crew", "vote_average", "vote_count"]
    ].copy()

    df["overview"] = df["overview"].fillna("")
    df["genres"] = df["genres"].apply(_extract_names)
    df["keywords"] = df["keywords"].apply(_extract_names)
    df["cast"] = df["cast"].apply(_extract_top_cast)
    df["crew"] = df["crew"].apply(_get_director)

    raw_tags = (
        df["overview"]
        + " "
        + df["genres"].apply(" ".join)
        + " "
        + df["keywords"].apply(" ".join)
        + " "
        + df["cast"].apply(" ".join)
        + " "
        + df["crew"]
    )
    df["tags"] = raw_tags.str.lower().apply(lambda t: re.sub(r"[^a-z0-9\s]", " ", t))

    # IMDB weighted rating formula for Trending Movies
    v = df["vote_count"]
    r = df["vote_average"]
    c = df["vote_average"].mean()
    m = df["vote_count"].quantile(0.7)
    df["weighted_average"] = (r * v + c * m) / (v + m)

    final_df = df[["id", "title", "genres", "vote_average", "vote_count", "weighted_average"]].reset_index(drop=True)

    tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
    matrix = tfidf.fit_transform(df["tags"])
    similarity = cosine_similarity(matrix)

    return final_df, similarity


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_poster(movie_id: int, fallback_rating: float | str = "N/A") -> tuple[str, str | float]:
    if not API_KEY:
        return PLACEHOLDER_POSTER, round(float(fallback_rating), 1) if fallback_rating != "N/A" else "N/A"
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&language=en-US"
        resp = requests.get(url, timeout=6)
        resp.raise_for_status()
        data = resp.json()
        poster_path = data.get("poster_path")
        rating = data.get("vote_average", fallback_rating)
        poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else PLACEHOLDER_POSTER
        return poster_url, round(float(rating), 1) if isinstance(rating, (int, float)) else rating
    except Exception:
        return PLACEHOLDER_POSTER, round(float(fallback_rating), 1) if fallback_rating != "N/A" else "N/A"


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_trailer_url(movie_id: int) -> str | None:
    if not API_KEY:
        return None
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}/videos?api_key={API_KEY}&language=en-US"
        resp = requests.get(url, timeout=6)
        resp.raise_for_status()
        for video in resp.json().get("results", []):
            if video.get("type") == "Trailer" and video.get("site") == "YouTube":
                return f"https://www.youtube.com/watch?v={video['key']}"
    except Exception:
        pass
    return None


def recommend(movies_df: pd.DataFrame, similarity_mat, movie_title: str, selected_genre: str):
    matches = movies_df[movies_df["title"].str.lower() == movie_title.lower()]
    if matches.empty:
        return []

    index = matches.index[0]
    distances = similarity_mat[index]
    ranked = sorted(enumerate(distances), reverse=True, key=lambda x: x[1])[1:]

    results = []
    for idx, _score in ranked:
        row = movies_df.iloc[idx]
        if selected_genre != "All" and selected_genre not in row["genres"]:
            continue
        results.append(row)
        if len(results) == 5:
            break
    return results


def render_movie_card(movie_row):
    movie_id = int(movie_row["id"])
    title = movie_row["title"]
    fallback_rating = movie_row.get("vote_average", "N/A")
    poster, rating = fetch_poster(movie_id, fallback_rating)
    trailer_url = fetch_trailer_url(movie_id)

    st.markdown(f"<h5 style='text-align: center; min-height: 48px;'>{title}</h5>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div style='text-align: center; margin-top: 8px;'>
            <img src='{poster}' style='width: 100%; border-radius: 10px; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.6);' />
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f"<p style='text-align: center; margin-top: 8px;'>⭐ Rating: {rating}</p>", unsafe_allow_html=True)

    if trailer_url:
        st.markdown(
            f"""
            <div style='text-align: center; margin-top: 2px; margin-bottom: 24px;'>
                <a href='{trailer_url}' target='_blank' style='
                    background-color: #e50914;
                    color: white;
                    padding: 6px 14px;
                    text-decoration: none;
                    border-radius: 6px;
                    font-size: 13px;
                    display: inline-block;
                '>🎞 Watch Trailer</a>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
        .block-container {
            width: 100%;
            max-width: 1150px;
            padding-top: 4rem;
            padding-bottom: 2rem;
            background-color: rgba(11, 17, 32, 0.78);
            border-radius: 16px;
        }
        .stApp {
            background-image: url("https://images.unsplash.com/photo-1524985069026-dd778a71c7b4?auto=format&fit=crop&w=1740&q=80");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            background-repeat: no-repeat;
        }
        @media (prefers-color-scheme: light) {
            .block-container {
                background-color: rgba(255, 255, 255, 0.82);
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Load Data & Similarity ───────────────────────────────────────────────────
movies, similarity = load_model_data()

st.markdown("<h1 style='text-align: center;'>Movie Recommendation System 🎬</h1>", unsafe_allow_html=True)

if not API_KEY:
    st.info(
        "TMDb API key not configured — recommendations and ratings work offline, "
        "and posters/trailers will appear once `TMBD_API_Key` is added in Streamlit Secrets."
    )

movies_list = movies["title"].values
st.markdown("<p style='font-size: 22px; margin-bottom: -8px;'>🎬 Choose a movie from the list:</p>", unsafe_allow_html=True)

selected_movie = st.selectbox(
    label="Select a movie",
    options=movies_list,
    index=None,
    placeholder="Search or choose a movie first...",
    label_visibility="collapsed",
)

with st.expander("🎯 Filter by Genre", expanded=False):
    genre_options = ["All"] + sorted({g for sublist in movies["genres"] for g in sublist})
    selected_genre = st.selectbox("Select Genre", options=genre_options, key="genre_filter")

if st.button("🎥 Show Recommendations", type="primary"):
    if not selected_movie:
        st.error("⚠️ Please select a movie first.")
    else:
        recs = recommend(movies, similarity, selected_movie, selected_genre)
        if recs:
            cols = st.columns(len(recs))
            for col, row in zip(cols, recs):
                with col:
                    render_movie_card(row)
        else:
            st.error("⚠️ No recommendations found for this movie and genre filter. Try another combination.")

if not selected_movie:
    st.markdown("<h3 style='margin-top: 40px;'>🔥 Top Trending Movies</h3>", unsafe_allow_html=True)
    trending = movies.copy()
    if selected_genre != "All":
        trending = trending[trending["genres"].apply(lambda gs: selected_genre in gs)]
    top_trending = trending.sort_values(by="weighted_average", ascending=False).head(10)

    cols = st.columns(5)
    for i, (_, row) in enumerate(top_trending.iterrows()):
        with cols[i % 5]:
            render_movie_card(row)
