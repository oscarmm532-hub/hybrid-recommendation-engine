import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def get_catalog_and_ratings():
  """Catálogo de cursos/libros técnicos y matriz de valoraciones de usuarios."""
  items = [
      (1, "Python for Data Engineering & ETL", "Data Engineering", "python pandas etl pipelines airflow sql data cleaning"),
      (2, "SQL Masterclass: Window Functions & CTEs", "Databases", "sql postgresql cte window functions query optimization analytics"),
      (3, "Practical Machine Learning with Scikit-Learn", "Machine Learning", "python scikit-learn classification regression feature engineering"),
      (4, "Time Series Forecasting & Demand Modeling", "Machine Learning", "time series forecasting seasonality arima gradient boosting python"),
      (5, "Natural Language Processing in Production", "NLP & AI", "nlp text mining tf-idf sentiment analysis embeddings python"),
      (6, "NoSQL Data Modeling with MongoDB", "Databases", "mongodb nosql document database aggregation pipelines json"),
      (7, "Predictive Maintenance & Anomaly Detection", "Machine Learning", "anomaly detection isolation forest sensors telemetry maintenance"),
      (8, "Interactive Data Apps with Streamlit", "Visualization", "streamlit python web app dashboard deployment visualization"),
      (9, "Statistical A/B Testing & Experimentation", "Statistics", "statistics hypothesis testing ab testing scipy probability"),
      (10, "Cloud Data Warehousing & Parquet Pipelines", "Data Engineering", "cloud warehouse parquet spark etl big data sql"),
      (11, "Deep Learning & Neural Networks Foundations", "NLP & AI", "deep learning neural networks pytorch embeddings classification"),
      (12, "Business Intelligence & KPI Storytelling", "Visualization", "business intelligence kpi dashboard matplotlib executive reporting"),
  ]
  catalog_df = pd.DataFrame(
      items, columns=["item_id", "title", "category", "tags"]
  )

  # Matriz simulada de 60 usuarios x 12 ítems (escala 1 a 5, 0 = no visto)
  np.random.seed(42)
  n_users = 60
  n_items = len(catalog_df)
  ratings = np.zeros((n_users, n_items))

  for u in range(n_users):
    # Perfil de afinidad del usuario (Data Engineering, ML/AI o Analytics/BI)
    cluster = u % 3
    if cluster == 0:  # Perfil Data Engineering & SQL
      preferred = [0, 1, 5, 9]
    elif cluster == 1:  # Perfil Machine Learning & NLP
      preferred = [2, 3, 4, 6, 10]
    else:  # Perfil Analytics, Stats & Visualization
      preferred = [1, 7, 8, 11]

    for idx in range(n_items):
      if idx in preferred and np.random.rand() < 0.80:
        ratings[u, idx] = np.random.choice([4, 5], p=[0.35, 0.65])
      elif np.random.rand() < 0.20:
        ratings[u, idx] = np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2])

  ratings_df = pd.DataFrame(
      ratings,
      index=[f"User_{u+1:02d}" for u in range(n_users)],
      columns=catalog_df["title"],
  )
  return catalog_df, ratings_df


class HybridRecommender:

  def __init__(self):
    self.catalog_df, self.ratings_df = get_catalog_and_ratings()
    self._build_similarity_matrices()

  def _build_similarity_matrices(self):
    # 1. Similitud basada en contenido (TF-IDF sobre categoría + etiquetas)
    corpus = self.catalog_df["category"] + " " + self.catalog_df["tags"]
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(corpus)
    self.content_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # 2. Similitud colaborativa ítem-ítem (Cosine Similarity sobre vectores de ratings)
    item_user_matrix = self.ratings_df.T.values
    self.collab_sim = cosine_similarity(item_user_matrix, item_user_matrix)

  def recommend(self, selected_title: str, alpha: float = 0.5, top_n: int = 5):
    """Combina similitud de contenido (alpha) y colaborativa (1 - alpha)."""
    idx = self.catalog_df[self.catalog_df["title"] == selected_title].index[0]

    content_scores = self.content_sim[idx]
    collab_scores = self.collab_sim[idx]
    hybrid_scores = alpha * content_scores + (1.0 - alpha) * collab_scores

    results = self.catalog_df.copy()
    results["content_score"] = np.round(content_scores * 100, 1)
    results["collaborative_score"] = np.round(collab_scores * 100, 1)
    results["hybrid_score"] = np.round(hybrid_scores * 100, 1)

    # Excluir el ítem seleccionado y ordenar por puntaje híbrido
    results = results[results["title"] != selected_title]
    results = results.sort_values(by="hybrid_score", ascending=False).head(top_n)
    return results[[
        "title",
        "category",
        "hybrid_score",
        "content_score",
        "collaborative_score",
    ]]


if __name__ == "__main__":
  engine = HybridRecommender()
  recs = engine.recommend("Python for Data Engineering & ETL", alpha=0.5)
  print(recs.to_string(index=False))
