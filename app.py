# app.py — CineMatch Hybrid Movie Recommender

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import requests
import re
import nltk
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import google.generativeai as genai
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from difflib import get_close_matches

# ── NLTK setup ──
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Page config ──
st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Dark cinematic theme ──
st.markdown("""
<style>
[data-testid="stSidebar"] {
    background-color: #1a1a2e;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.movie-card {
    background-color: #16213e;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 15px;
    border-left: 4px solid #e94560;
}
.metric-card {
    background-color: #16213e;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ── Load all artifacts (cached — only runs once) ──
@st.cache_resource
def load_artifacts():
    df          = pd.read_pickle("df.pkl")
    tfidf_mat   = pickle.load(open("tfidf_matrix.pkl", "rb"))
    indices     = pickle.load(open("indices.pkl", "rb"))
    tfidf       = pickle.load(open("tfidf.pkl", "rb"))
    svd         = pickle.load(open("svd_model.pkl", "rb"))
    id_map      = pd.read_pickle("id_map.pkl")
    global_mean = pickle.load(open("global_mean.pkl", "rb"))
    ratings     = pd.read_csv("ratings_small.csv",
                              usecols=['userId','movieId','rating'])
    return df, tfidf_mat, indices, tfidf, svd, id_map, global_mean, ratings

df, tfidf_matrix, indices, tfidf, svd, id_map, global_mean, ratings = load_artifacts()

# ── API setup ──
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
gemini_model = genai.GenerativeModel("gemini-2.5-flash")
TMDB_API_KEY = st.secrets["TMDB_API_KEY"]

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ────────────────────────────────────────────
# HELPER FUNCTIONS
# ────────────────────────────────────────────

def preprocess_text(text):
    text  = str(text).lower()
    text  = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

@st.cache_data
def get_poster_url(tmdb_id):
    try:
        url  = f"https://api.themoviedb.org/3/movie/{tmdb_id}?api_key={TMDB_API_KEY}"
        data = requests.get(url, timeout=5).json()
        path = data.get('poster_path')
        return f"https://image.tmdb.org/t/p/w500{path}" if path else None
    except:
        return None

def format_name(name):
    return re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', name)

def get_story_keywords(movie1, movie2, n=5):
    try:
        t1  = df.loc[df['title'] == movie1, 'overview'].iloc[0]
        t2  = df.loc[df['title'] == movie2, 'overview'].iloc[0]
        vec = TfidfVectorizer(stop_words='english')
        mat = vec.fit_transform([t1, t2])
        sim = mat[0].multiply(mat[1])
        scores = sim.toarray()[0]
        words  = np.array(vec.get_feature_names_out())
        mask   = np.array([len(w) >= 4 for w in words]) & (scores > 0)
        words, scores = words[mask], scores[mask]
        if len(words) == 0:
            return []
        return list(words[scores.argsort()[::-1][:n]])
    except:
        return []

def get_cast_match(movie1, movie2):
    try:
        c1 = set(df[df['title'] == movie1]['top_cast'].iloc[0].split())
        c2 = set(df[df['title'] == movie2]['top_cast'].iloc[0].split())
        return list(c1 & c2)
    except:
        return []

def explain(movie1, movie2):
    exp = {}
    try:
        exp['Genre Match'] = df[df.title == movie2]['genres'].iloc[0]
    except: pass
    kw = get_story_keywords(movie1, movie2)
    if kw:
        exp['Similar Story Elements'] = kw
    cast = get_cast_match(movie1, movie2)
    if cast:
        exp['Cast Match'] = [format_name(x) for x in cast]
    try:
        d1 = df[df.title == movie1]['director_clean'].iloc[0]
        d2 = df[df.title == movie2]['director_clean'].iloc[0]
        if d1 == d2 and d1 != "":
            exp['Director Match'] = format_name(d1)
    except: pass
    return exp

def llm_explain(movie1, movie2, facts):
    clean = {k: v for k, v in facts.items()
             if v and v != [] and v != ''}
    if not clean:
        return (f'"{movie2}" matches your taste based on overall '
                f'thematic similarity to "{movie1}".')
    facts_text = "\n".join([f"- {k}: {v}" for k, v in clean.items()])
    prompt = f"""You are explaining a movie recommendation to a user 
in a friendly, concise way. The user watched "{movie1}" and is being 
recommended "{movie2}".
Here are the ONLY verified facts you may use:
{facts_text}
Write 2-3 natural sentences. Do not invent plot details or connections 
not listed. Do not put words in quotes unless they are proper names."""
    try:
        return gemini_model.generate_content(prompt).text
    except:
        return (f'"{movie2}" is recommended based on similar genres '
                f'and themes to "{movie1}".')

def hybrid_recommend(user_id, movie, n=5, pool=20):
    if movie not in indices:
        sug = get_close_matches(movie, df['title'].tolist(), n=1)
        msg = f"'{movie}' not found."
        if sug:
            msg += f" Did you mean '{sug[0]}'?"
        raise ValueError(msg)
    idx    = indices[movie]
    scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    c_idx  = scores.argsort()[::-1][1:pool+1]
    cands  = df.iloc[c_idx].copy()
    cands['similarity_score'] = scores[c_idx]

    def predicted(tmdb_id):
        row = id_map[id_map['id'] == tmdb_id]
        if len(row) == 0:
            return global_mean
        return svd.predict(user_id, row['movieId'].iloc[0]).est

    cands['predicted_rating'] = cands['id'].apply(predicted)
    cands['hybrid_score'] = (
        cands['similarity_score'] * 0.7 +
        (cands['predicted_rating'] / 5) * 0.3
    )
    return cands.sort_values('hybrid_score', ascending=False).head(n)

def get_user_profile(user_id, top_n=5):
    u = ratings[ratings['userId'] == user_id].copy()
    if u.empty:
        return pd.DataFrame()
    u = u.merge(id_map, on='movieId', how='left').dropna(subset=['id'])
    u['id'] = u['id'].astype(int)
    u = u.merge(df[['id','title','genres']], on='id', how='left').dropna(subset=['title'])
    return u.sort_values('rating', ascending=False).head(top_n)[['title','genres','rating']]

def get_favorite_genres(user_id):
    p = get_user_profile(user_id, top_n=20)
    if p.empty:
        return []
    all_g = " ".join(p['genres'].fillna('').tolist())
    return [g for g, _ in Counter(all_g.split()).most_common(3)]

def search_by_genre(genre_query, n=10, min_votes=50):
    q = genre_query.lower().strip()
    m = df[df['genres'].str.lower().str.contains(q, na=False)]
    if m.empty:
        raise ValueError(f"No genre matching '{genre_query}' found.")
    return m[m['vote_count_num'] >= min_votes].sort_values(
        'weighted_rating', ascending=False).head(n)

def search_by_text(query, n=10):
    vec    = tfidf.transform([preprocess_text(query)])
    scores = cosine_similarity(vec, tfidf_matrix).flatten()
    top    = scores.argsort()[::-1][:n]
    result = df.iloc[top].copy()
    result['similarity_score'] = scores[top]
    return result

# ────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ────────────────────────────────────────────
st.sidebar.title("🎬 CineMatch")
st.sidebar.markdown("*Hybrid Movie Recommender*")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", ["📊 EDA Dashboard", "🍿 Recommendations"])

# ────────────────────────────────────────────
# PAGE 1 — EDA DASHBOARD
# ────────────────────────────────────────────
if page == "📊 EDA Dashboard":
    st.title("📊 Movie Dataset — Exploratory Data Analysis")
    st.caption("Insights from the movie catalog powering CineMatch.")

    # ── Metric row ──
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Movies",   f"{len(df):,}")
    c2.metric("Avg Rating",     f"{df['vote_average'].mean():.2f}")
    c3.metric("Unique Directors", f"{(df['director_clean'] != '').sum():,}")
    c4.metric("Avg Popularity", f"{pd.to_numeric(df['popularity'], errors='coerce').mean():.1f}")

    st.markdown("---")

    # chart background helper
    def style_ax(ax, fig):
        ax.set_facecolor('#1c1f26')
        fig.patch.set_facecolor('#1c1f26')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#444')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')

    # ── Row 1 ──
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Vote Average Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(df['vote_average'].dropna(), bins=30,
                color='#e94560', edgecolor='black', alpha=0.85)
        ax.set_xlabel("Vote Average")
        ax.set_ylabel("Count")
        style_ax(ax, fig)
        st.pyplot(fig)

    with col2:
        st.subheader("Top 15 Genres by Movie Count")
        genre_exp   = df['genres'].str.split().explode()
        genre_counts = genre_exp.value_counts().head(15)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(genre_counts.index[::-1], genre_counts.values[::-1],
                color='#0f3460')
        style_ax(ax, fig)
        st.pyplot(fig)

    # ── Row 2 ──
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Popularity vs Vote Average")
        samp = df.sample(min(2000, len(df)), random_state=42)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(samp['vote_average'],
                   pd.to_numeric(samp['popularity'], errors='coerce'),
                   alpha=0.4, color='#e94560', s=10)
        ax.set_xlabel("Vote Average")
        ax.set_ylabel("Popularity")
        style_ax(ax, fig)
        st.pyplot(fig)

    with col2:
        st.subheader("Weighted vs Raw Rating — Top 20 Movies")
        st.caption("Shows why weighted rating matters for low-vote movies")
        top20 = df.nlargest(20, 'vote_count_num')[
            ['title', 'vote_average', 'weighted_rating']]
        fig, ax = plt.subplots(figsize=(7, 4))
        x = range(len(top20))
        ax.plot(x, top20['vote_average'],
                label='Raw Rating', color='#e94560', marker='o', markersize=4)
        ax.plot(x, top20['weighted_rating'],
                label='Weighted Rating', color='#00b4d8', marker='s', markersize=4)
        ax.legend(facecolor='#1c1f26', labelcolor='white')
        style_ax(ax, fig)
        st.pyplot(fig)

    # ── Row 3 ──
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Top 10 Most Prolific Directors")
        top_dir = (df[df['director_clean'] != '']['director_clean']
                   .apply(format_name)
                   .value_counts()
                   .head(10))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(top_dir.index[::-1], top_dir.values[::-1], color='#533483')
        style_ax(ax, fig)
        st.pyplot(fig)

    with col2:
        st.subheader("Top 10 Most Popular Movies")
        top_pop = df.copy()
        top_pop['popularity'] = pd.to_numeric(top_pop['popularity'], errors='coerce')
        top_pop = top_pop.nlargest(10, 'popularity')[['title', 'popularity']]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(top_pop['title'][::-1], top_pop['popularity'][::-1],
                color='#e94560')
        style_ax(ax, fig)
        st.pyplot(fig)

    # ── Release year (only if column exists) ──
    if 'release_year' in df.columns:
        st.subheader("Movies Released Per Year")
        yc = df['release_year'].value_counts().sort_index()
        yc = yc[yc.index >= 1960]
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(yc.index, yc.values, color='#e94560')
        ax.fill_between(yc.index, yc.values, alpha=0.25, color='#e94560')
        ax.set_xlabel("Year")
        ax.set_ylabel("Movie Count")
        style_ax(ax, fig)
        st.pyplot(fig)

# ────────────────────────────────────────────
# PAGE 2 — RECOMMENDATIONS
# ────────────────────────────────────────────
elif page == "🍿 Recommendations":
    st.title("🍿 CineMatch — Personalized Recommendations")

    # ── User selector in sidebar ──
    st.sidebar.markdown("---")
    st.sidebar.subheader("👤 Switch User (Demo)")
    st.sidebar.caption("Different users get different recommendations based on their taste.")

    demo_users = [1, 2, 5, 9, 15, 25, 42, 100, 200, 300]
    user_id = st.sidebar.selectbox(
        "Select a user",
        options=demo_users,
        format_func=lambda x: f"User {x}"
    )

    # ── User profile card in sidebar ──
    profile   = get_user_profile(user_id, top_n=5)
    fav_genres = get_favorite_genres(user_id)

    st.sidebar.markdown(f"**Favorite Genres:**  \n{', '.join(fav_genres) if fav_genres else 'Not enough data'}")
    st.sidebar.markdown("**Top Rated Movies:**")
    if not profile.empty:
        for _, row in profile.iterrows():
            stars = "⭐" * int(round(row['rating']))
            st.sidebar.markdown(f"{stars} **{row['title']}** ({row['rating']}/5)")
    else:
        st.sidebar.markdown("*No ratings found for this user.*")

    # ── Tabs ──
    tab1, tab2, tab3 = st.tabs(["🎬 Movie Search", "🎭 Genre Search", "💭 Mood Search"])

    # ── TAB 1: HYBRID RECOMMENDATIONS ──
    with tab1:
        st.subheader(f"Recommendations personalised for User {user_id}")
        st.caption("Combines content similarity + your personal rating predictions via SVD collaborative filtering.")

        movie_input = st.text_input(
            "Enter a movie you like:",
            placeholder="e.g. Toy Story, Avatar, Inception"
        )
        col_a, col_b = st.columns(2)
        with col_a:
            n_results = st.slider("Number of recommendations", 3, 10, 5)
        with col_b:
            use_llm = st.checkbox("AI explanations (Gemini)", value=True)

        if st.button("🎬 Get Recommendations", type="primary"):
            if not movie_input.strip():
                st.warning("Please enter a movie title.")
            else:
                with st.spinner("Finding your perfect movies..."):
                    try:
                        results = hybrid_recommend(
                            user_id, movie_input.strip(), n=n_results
                        )
                        st.markdown(f"### Because you liked **{movie_input}**:")
                        st.markdown("---")

                        for _, row in results.iterrows():
                            poster_url = get_poster_url(int(row['id']))
                            col1, col2 = st.columns([1, 3])

                            with col1:
                                if poster_url:
                                    st.image(poster_url, width=160)
                                else:
                                    st.markdown("🎬 *No poster*")

                            with col2:
                                st.markdown(f"### {row['title']}")
                                st.markdown(f"**Genres:** {row['genres']}")

                                mc, sc, pc = st.columns(3)
                                mc.metric("Weighted Rating", f"{row['weighted_rating']:.2f}")
                                sc.metric("Similarity",      f"{row['similarity_score']:.2f}")
                                pc.metric("Predicted Rating",f"{row['predicted_rating']:.2f}")

                                if use_llm:
                                    with st.spinner("Generating explanation..."):
                                        facts = explain(movie_input.strip(), row['title'])
                                        exp   = llm_explain(movie_input.strip(), row['title'], facts)
                                        st.info(f"💡 {exp}")

                            st.markdown("---")

                    except ValueError as e:
                        st.error(str(e))
                    except Exception as e:
                        st.error(f"Something went wrong: {str(e)}")

    # ── TAB 2: GENRE SEARCH ──
    with tab2:
        st.subheader("Browse Top Movies by Genre")
        genre_input = st.text_input(
            "Enter a genre:",
            placeholder="e.g. Science Fiction, Comedy, Thriller, Horror"
        )
        n_genre = st.slider("Results to show", 6, 20, 9, key="genre_n")

        if st.button("🎭 Search Genre", type="primary"):
            if not genre_input.strip():
                st.warning("Please enter a genre.")
            else:
                with st.spinner(f"Finding top {genre_input} movies..."):
                    try:
                        results = search_by_genre(genre_input.strip(), n=n_genre)
                        st.markdown(f"### Top **{genre_input}** Movies")

                        cols = st.columns(3)
                        for i, (_, row) in enumerate(results.iterrows()):
                            with cols[i % 3]:
                                poster = get_poster_url(int(row['id']))
                                if poster:
                                    st.image(poster, use_container_width=True)
                                else:
                                    st.markdown(
                                        """<div style='height:300px; background-color:#16213e; 
                                        border-radius:8px; display:flex; align-items:center; 
                                        justify-content:center; color:#666; font-size:40px;'>🎬</div>""",
                                        unsafe_allow_html=True
                                    )
                                st.markdown(f"**{row['title']}**")
                                st.markdown(f"⭐ {row['weighted_rating']:.2f}")
                                st.caption(row['genres'])
                                st.markdown("---")
                    except ValueError as e:
                        st.error(str(e))

    # ── TAB 3: MOOD / TEXT SEARCH ──
    with tab3:
        st.subheader("Search by Mood or Description")
        st.caption("Describe what you're in the mood for — matched against movie overviews, genres, and taglines.")

        text_input = st.text_input(
            "Describe what you want:",
            placeholder="e.g. dark sci-fi with space exploration and betrayal"
        )
        n_text = st.slider("Results to show", 6, 20, 9, key="text_n")

        if st.button("💭 Search by Mood", type="primary"):
            if not text_input.strip():
                st.warning("Please describe what you're looking for.")
            else:
                with st.spinner("Searching..."):
                    results = search_by_text(text_input.strip(), n=n_text)
                    st.markdown(f"### Movies matching: *{text_input}*")

                    cols = st.columns(3)
                    for i, (_, row) in enumerate(results.iterrows()):
                        with cols[i % 3]:
                            poster = get_poster_url(int(row['id']))
                            if poster:
                                st.image(poster, use_container_width=True)
                            else:
                                st.markdown(
                                    """<div style='height:300px; background-color:#16213e; 
                                    border-radius:8px; display:flex; align-items:center; 
                                    justify-content:center; color:#666; font-size:40px;'>🎬</div>""",
                                    unsafe_allow_html=True
                                )
                            st.markdown(f"**{row['title']}**")
                            st.markdown(f"⭐ {row['weighted_rating']:.2f}")
                            st.caption(row['genres'])
                            st.markdown("---")