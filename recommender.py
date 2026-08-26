from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def popularity_score(numRatings):
    if numRatings<=0:
        return 0.0
    return np.log1p(numRatings)

def recommendability_score(title):
    if not isinstance(title, str):
        return 1.0
    t=title.lower()
    low_value_keywords=["sampler", "collection", "box set", "bundle", "complete works", "esampler"]
    for kw in low_value_keywords:
        if kw in t:
            return 0.5
    return 1.0

def core_genres(genres, k=2):
    if not isinstance(genres, list):
        return []
    return [g.lower() for g in genres[:k]]

def genre_score(query_genres, rec_genres):
    q_core=set(core_genres(query_genres))
    r_core=set(core_genres(rec_genres))
    if q_core & r_core:
        return 1.0
    if set(g.lower() for g in query_genres) & set(g.lower() for g in rec_genres):
        return 0.7
    return 0.4


def compute_final_score(similarity, rating, numRatings, title, query_genres, rec_genres, max_popularity, prefer_popular=True):
    quality=rating/5.0 if not np.isnan(rating) else 0.0
    popularity=popularity_score(numRatings)
    pop_norm=popularity/max_popularity if max_popularity>0 else 0.0
    pop_weight=0.4 if prefer_popular else 0.2
    rec=recommendability_score(title)
    intent=genre_score(query_genres, rec_genres)
    return similarity*(0.6 + pop_weight + 0.3*pop_norm)*quality*rec*intent

def generate_explanation(query_book, rec_book):
    reasons=[]

    if query_book["author"]==rec_book["author"]:
        reasons.append("same author")

    if genre_score(query_book["genres"], rec_book["genres"])==1.0:
        reasons.append("similar primary genre")
    if rec_book["rating"]>=4.0 and rec_book["numRatings"]>=10000:
        reasons.append("highly rated")
    if rec_book["numRatings"]>=50000:
        reasons.append("popular among readers")

    if not reasons:
        return "recommended due to overall similarity"
    return "Recommended because " + ", ".join(reasons)

def recommend_books(
    book_index,
    books,
    embeddings,
    max_popularity,
    top_k=6,
    prefer_popular=True,
    strict_genre=False
):
    query_vec = embeddings[book_index].reshape(1, -1)
    sims = cosine_similarity(query_vec, embeddings)[0]

    candidate_idx = np.argsort(sims)[::-1][1:200]
    query_book = books.iloc[book_index]

    scored = []

    for idx in candidate_idx:
        row = books.iloc[idx]

        if strict_genre:
            if genre_score(query_book["genres"], row["genres"]) < 1.0:
                continue

        score = compute_final_score(
            sims[idx],
            row["rating"],
            row["numRatings"],
            row["title"],
            query_book["genres"],
            row["genres"],
            max_popularity, prefer_popular
        )

        scored.append((idx, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    top_idx = [i for i, _ in scored[:top_k]]

    result = books.iloc[top_idx].copy()
    result["why"] = [
        generate_explanation(query_book, books.iloc[i])
        for i in top_idx
    ]

    return result
