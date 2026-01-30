import streamlit as st
import numpy as np
import pandas as pd
from recommender import recommend_books
import ast

st.set_page_config(
    page_title="Book Recommender",
    layout="wide"
)

st.markdown("""
<style>
.genre-tag {
    display: inline-block;
    background-color: #eef2ff;
    color: #1e3a8a;
    padding: 4px 10px;
    margin: 2px 6px 2px 0;
    border-radius: 16px;
    font-size: 12px;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

st.title("Book Recommendation System")
st.caption("Content-based recommendations with explainable reasoning")

@st.cache_data
def load_data():
    books=pd.read_csv("raw_books.csv")
    embeddings=np.load("book_embeddings.npy")
    return books, embeddings
books, embeddings=load_data()

books["genres"] = books["genres"].apply(
    lambda x: ast.literal_eval(x) if isinstance(x, str) else x
)


max_popularity = np.log1p(books["numRatings"].max())

st.subheader("Choose a book you've read")
book_index=st.selectbox(
    "Start typing to search...", 
    books.index,
    format_func=lambda i:books.loc[i, "title"]
)

st.sidebar.header("Preferences")
prefer_popular=st.sidebar.checkbox(
    "Prefer popular books",
    value=True
)
strict_genre=st.sidebar.checkbox(
    "Strict genre match",
    value=False
)
recs=recommend_books(book_index, books, embeddings, max_popularity, top_k=6, prefer_popular=prefer_popular, strict_genre=strict_genre)
st.subheader("Recommended books")

for _, row in recs.iterrows():
    col1, col2=st.columns([1,4])
    with col1:
        if isinstance(row["coverImg"], str) and row["coverImg"].startswith("http"):
            st.image(row["coverImg"], width=120)
        else:
            st.write("📕")
    with col2:
        st.markdown(f"### {row['title']}")
        st.caption(f"{row['author']} • ⭐ {row['rating']} • {row['numRatings']} ratings")
        if isinstance(row["description"], str) and row["description"].strip():
            st.write(row["description"][:400] + "....")
        if isinstance(row["genres"], list):
            genre_html=""
            for g in row["genres"][:5]:
                genre_html+=f"<span class='genre-tag'>{g}</span>"
            st.markdown(genre_html, unsafe_allow_html=True)
        st.write(row["why"])
        st.markdown("---")
