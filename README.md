# Hybrid Course & Book Recommendation Engine

An interactive recommendation system built with **Python**, **Scikit-Learn**, and **Streamlit** that blends **Content-Based Filtering (TF-IDF + Cosine Similarity)** and **Item-Item Collaborative Filtering** to generate personalized technical learning paths.

🚀 **Live Demo:** [Try the Interactive Recommender Here](https://oscar-recommender.streamlit.app/)

## System Architecture
```mermaid
flowchart LR
    A[Item Metadata<br/>Category & Keywords] --> B[TF-IDF Vectorizer<br/>Content Cosine Similarity]
    C[User-Item Ratings Matrix<br/>60 Users × 12 Items] --> D[Item-Item Matrix<br/>Collaborative Similarity]
    B --> E[Hybrid Blending Engine<br/>α·Content + (1-α)·Collab]
    D --> E
    E --> F[Streamlit Web App<br/>Top-N Recommendations]
```

## Project Structure
* `src/recommender.py` — Builds TF-IDF content vectors and user-item interaction matrices, computes pairwise cosine similarities, and blends both scores using a tunable weight parameter ($\alpha$).
* `app.py` — Interactive Streamlit interface allowing users to select reference courses, adjust the content-vs-collaborative slider, and inspect similarity breakdowns.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Hybrid Scoring Formulation:** Resolves the cold-start limitations of pure collaborative filtering by blending content similarity with behavioral user-rating patterns.
* **Vectorized Linear Algebra:** Computes item-to-item similarity matrices directly using cosine similarity over normalized TF-IDF and rating vectors.
* **Interactive Weight Tuning:** Lets users dynamically shift recommendation behavior from pure metadata matching ($\alpha = 1.0$) to pure behavioral similarity ($\alpha = 0.0$).

<img width="935" height="319" alt="image" src="https://github.com/user-attachments/assets/7c17ffa4-d00c-4878-98f4-02e157d4d4de" />
