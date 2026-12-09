'''import streamlit as st
import pickle
import pandas as pd
import requests
def fetch_poster(movie_id):
    response = requests.get('https://api.themoviedb.org/3/movie/{}?api_key=b57956cfc7b1f5e9caa823ec1375d7b0&language=en-US'.format(movie_id))
    data = response.json()
    return "https://image.tmdb.org/t/p/w500/" + data['poster_path']
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)),reverse = True,key = lambda x:x[1])[1:6]
    recommended_movies = []
    recommended_movies_posters = []
    for i in movies_list:
        movie_id = movies.iloc[i[0]].movie_id
        # fetch poster from api
        recommended_movies.append(movies.iloc[i[0]].title)
        recommended_movies_posters.append(fetch_poster(movie_id))
    return recommended_movies, recommended_movies_posters
movies_dict = pickle.load(open('movie_dict.pkl','rb'))
movies = pd.DataFrame(movies_dict)
similarity = pickle.load(open('similarity.pkl','rb'))
st.title('Movie Recommender System')
selected_movie_name = st.selectbox('How would you like to be contacted?',movies['title'].values)

if st.button('recommend'):
    name,posters = recommend(selected_movie_name)
    col1, col2, col3, col4, col5 = st.columns(3)
    with col1:
        st.header(name[0])
        st.image(posters[0])
    with col2:
        st.header(name[1])
        st.image(posters[1])
    with col3:
        st.header(name[2])
        st.image(posters[2])
    with col4:
        st.header(name[3])
        st.image(posters[3])
    with col5:
        st.header(name[4])
        st.image(posters[4])

    for i in recommendations:
        st.write(i)'''

import pickle
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import streamlit as st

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
    except requests.RequestException as exc:
        st.warning(f"Could not load poster for movie ID {movie_id}: {exc}")
    return PLACEHOLDER_POSTER


def recommend(movie: str):
    movie_index = movies[movies["title"] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(
        list(enumerate(distances)), reverse=True, key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    recommended_movies_posters = []

    for idx, _ in movies_list:
        movie_id = int(movies.iloc[idx].movie_id)
        recommended_movies.append(movies.iloc[idx].title)
        recommended_movies_posters.append(fetch_poster(movie_id))

    return recommended_movies, recommended_movies_posters


movies_dict = pickle.load(open("movie_dict.pkl", "rb"))
movies = pd.DataFrame(movies_dict)
similarity = pickle.load(open("similarity.pkl", "rb"))

st.title("Movie Recommender System")
selected_movie_name = st.selectbox(
    "Select a movie to get recommendations:",
    movies["title"].values,
)

if st.button("Recommend"):
    names, posters = recommend(selected_movie_name)
    cols = st.columns(5)

    for col, movie_title, poster_url in zip(cols, names, posters):
        with col:
            st.caption(movie_title)
            st.image(poster_url, use_container_width=True)