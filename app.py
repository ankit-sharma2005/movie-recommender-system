import json
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st
from urllib3.util.retry import Retry

BASE_DIR = Path(__file__).resolve().parent
PLACEHOLDER_POSTER = "https://via.placeholder.com/500x750?text=No+Poster"
TMDB_API_KEY = "b57956cfc7b1f5e9caa823ec1375d7b0"


def create_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    return session


http_session = create_session()


@st.cache_data(show_spinner=False)
def fetch_poster(movie_id: int) -> str:
    if movie_id <= 0:
        return PLACEHOLDER_POSTER

    url = (
        f"https://api.themoviedb.org/3/movie/{movie_id}"
        f"?api_key={TMDB_API_KEY}&language=en-US"
    )
    try:
        response = http_session.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        poster_path = data.get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except requests.RequestException:
        pass
    return PLACEHOLDER_POSTER


@st.cache_resource(show_spinner=False)
def load_artifacts():
    with open(BASE_DIR / "movies_clean.pkl", "rb") as f:
        movies = pickle.load(f)

    with open(BASE_DIR / "tfidf_matrix.pkl", "rb") as f:
        tfidf_matrix = pickle.load(f)

    collab_path = BASE_DIR / "collab_sim.pkl"
    collab_sim = None
    if collab_path.exists():
        with open(collab_path, "rb") as f:
            collab_sim = pickle.load(f)

    metrics_path = BASE_DIR / "eval_metrics.json"
    metrics = None
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return movies, tfidf_matrix, collab_sim, metrics


def build_user_content_scores(
    seed_movie_title: str,
    liked_titles: list[str],
    movies_df: pd.DataFrame,
    tfidf_mat,
) -> np.ndarray:
    if liked_titles:
        liked_indices = movies_df.index[movies_df["title"].isin(liked_titles)].tolist()
        if liked_indices:
            user_profile = np.asarray(tfidf_mat[liked_indices].mean(axis=0))
            return cosine_similarity(user_profile, tfidf_mat).ravel()

    seed_matches = movies_df.index[movies_df["title"] == seed_movie_title].tolist()
    seed_idx = seed_matches[0] if seed_matches else 0
    return cosine_similarity(tfidf_mat[seed_idx], tfidf_mat).ravel()


def recommend_movies(
    seed_movie_title: str,
    liked_titles: list[str],
    movies_df: pd.DataFrame,
    tfidf_mat,
    collab_sim,
    top_n: int = 5,
    alpha: float = 0.7,
    genre_filter: str = "All",
) -> pd.DataFrame:
    content_scores = build_user_content_scores(
        seed_movie_title, liked_titles, movies_df, tfidf_mat
    )

    if collab_sim is not None and len(collab_sim) == len(movies_df):
        anchor_titles = liked_titles if liked_titles else [seed_movie_title]
        anchor_indices = movies_df.index[movies_df["title"].isin(anchor_titles)].tolist()
        if anchor_indices:
            collab_scores = np.asarray(collab_sim[anchor_indices].mean(axis=0)).ravel()
            final_scores = alpha * content_scores + (1.0 - alpha) * collab_scores
        else:
            final_scores = content_scores
    else:
        final_scores = content_scores

    df_ranked = movies_df.copy()
    df_ranked["score"] = final_scores

    excluded = set(liked_titles) | {seed_movie_title}
    df_ranked = df_ranked[~df_ranked["title"].isin(excluded)]

    if genre_filter and genre_filter.strip().lower() != "all":
        df_ranked = df_ranked[
            df_ranked["genre_list"]
            .astype(str)
            .str.contains(genre_filter.strip(), case=False, na=False)
        ]

    top_df = (
        df_ranked.sort_values(by="score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
        .copy()
    )
    top_df["poster"] = top_df["movie_id"].apply(lambda mid: fetch_poster(int(mid)))
    return top_df


st.set_page_config(page_title="Movie Recommender System", layout="wide")
st.title("Movie Recommender System")

movies, tfidf_matrix, collab_sim, metrics = load_artifacts()

if "watch_history" not in st.session_state:
    st.session_state.watch_history = []

with st.sidebar:
    st.header("Preferences & Watch History")
    top_n = st.slider("Top-N Recommendations", min_value=3, max_value=10, value=5)
    genre_filter = st.text_input("Genre / Tag Filter (optional)", value="All")

    alpha = 1.0
    if collab_sim is not None:
        alpha = st.slider(
            "Content vs. Collaborative Weight (α)",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.1,
        )

    st.subheader("Watched / Liked Movies")
    if st.session_state.watch_history:
        for item in st.session_state.watch_history:
            st.write(f"• {item}")
        if st.button("Clear Watch History"):
            st.session_state.watch_history = []
            st.rerun()
    else:
        st.caption("No movies added yet. Add titles to personalize your profile.")

    if metrics:
        st.subheader("Offline Evaluation")
        st.json(metrics)

selected_movie_name = st.selectbox(
    "Select a reference movie:",
    movies["title"].values,
)

col_btn1, col_btn2 = st.columns([1, 1])
with col_btn1:
    if st.button("Add to Watched / Liked"):
        if selected_movie_name not in st.session_state.watch_history:
            st.session_state.watch_history.append(selected_movie_name)
            st.rerun()

with col_btn2:
    run_rec = st.button("Recommend")

if run_rec:
    recs = recommend_movies(
        seed_movie_title=selected_movie_name,
        liked_titles=st.session_state.watch_history,
        movies_df=movies,
        tfidf_mat=tfidf_matrix,
        collab_sim=collab_sim,
        top_n=top_n,
        alpha=alpha,
        genre_filter=genre_filter,
    )

    if recs.empty:
        st.warning("No matching movies found for that filter.")
    else:
        num_cols = min(len(recs), 5)
        cols = st.columns(num_cols)
        for idx, row in recs.iterrows():
            with cols[idx % num_cols]:
                st.caption(f"#{idx + 1} {row['title']} ({row['score']:.2f})")
                st.image(row["poster"], use_container_width=True)