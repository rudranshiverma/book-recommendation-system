# Explainable Book Recommendation System
## Overview
This project is a content-based book recommendation system that suggests books similar to a user-selected title using semantic similarity rather than exact keyword matching.

Instead of recommending books according to just genre-overlap or popularity, this system focuses on meaning-level similarity, re-ranking on various parameters for real-world utility and human-readable explanations for each recommendation.

This project doesn't just answer *"Which books are similar?"* but also *"Which recommendations would a real reader actually prefer, and why?"*

## Key Features
### Semantic Similarity using Sentence Embeddings
- Book descriptions, genres, and author information are embedded using Sentence Transformers.
- This allow the system to capture meaningful similarity, not just shared keywords.
- It handles paraphrasing and varied writing styles.
---
### Popularity-Aware Re-Ranking
Pure similarity ends up surfacing samplers, box sets, obscure editions and books with very few readers. To address this, the system re-ranks similar books using:
- average rating
- number of ratings (log-scaled)
- optional user preference for popularity

This improves practical usefulness

---
### Intent Alignment to Reduce Genre Leakage
Books belong to multiple genres, which can cause a thriller-centric book with a romantic subplot to be recommended for a romance novel. To mitigate this:
- the system prioritizes primary genre alignment
- optional "strict genre matching" filter provided in UI
- similarity alone doesn't define recommendation score
---
### Explainable Recommendations
Rule based recommendation explanation is provided for each book, such as:
- "Recommended because similar primary genre"
- "Recommended because highly rated"
- "Recommended because same author"

Explanations depend on calculated genre-overlap score as well as book popularity. This makes the system transparent.

---
### Interactive Streamlit UI
This project includes a simple UI built with streamlit:
- search-as-you-type book selection
- book cover display
- descriptions
- genre tags rendered as labels
- user controlled preference toggles

## How the System Works
### 1. Data Preparation
- Book metadata includes title, author, description, genres, ratings, and popularity signals.
- Missing descriptions are handled safely to avoid embedding errors
### 2. Embedding Generation (Offline)
- A sentence-transformer model encodes each book's combined textual representation.
- Embeddings are precomputed and saved to disk to avoid recomputation at runtime.
### 3. Candidate Retrieval
Given a selected book, cosine similarity is used to retrieve the top-N most similar candidates.
### 4. Re-ranking and Filtering
Candidates are re-scored using:
- semantic similarity
- normalized popularity
- rating quality
- intent alignment
- optional strict genre filtering

This step improves recommendation quality over naive similarity.
### 5. Explanation Generation
For each final recommendation, a lightweight rule-based explanation is generated based on:
- shared author
- genre alignment
- popularity and rating thresholds

## Tech Stack
- Python
- Sentence Transformers
- Scikit-learn
- Streamlit
- Pandas/NumPy

## Limitations
- No collaborative filtering (no user interaction data)
- Recommendations depend on metadata quality

These limitations are acknowledged and left as future extensions.

## Screenshots
### Home
![Home](screenshots/home.png)

### Recommendations
![Recommendations](screenshots/recommendation.png)

### Preference-Toggle
![Preference-Toggle](screenshots/preference-toggle.png)

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py