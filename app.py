import os
import sys
import matplotlib.pyplot as plt
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from recommender import HybridRecommender

st.set_page_config(
    page_title="Hybrid Recommendation Engine", page_icon="🎯", layout="wide"
)

st.title("🎯 Hybrid Course & Book Recommendation Engine")
st.markdown(
    "Combines **Content-Based Filtering (TF-IDF + Cosine Similarity)** and"
    " **Item-Item Collaborative Filtering** to generate personalized"
    " technical learning paths."
)


@st.cache_resource
def load_engine():
  return HybridRecommender()


engine = load_engine()

with st.sidebar:
  st.header("Recommendation Controls")
  selected_item = st.selectbox(
      "Select a Reference Course / Book:",
      engine.catalog_df["title"].tolist(),
  )
  alpha = st.slider(
      "Hybrid Weight (α = Content vs. Collaborative)",
      min_value=0.0,
      max_value=1.0,
      value=0.5,
      step=0.1,
      help="1.0 = 100% Content-Based | 0.0 = 100% Collaborative Filtering",
  )
  top_n = st.slider("Number of Recommendations", min_value=3, max_value=8, value=5)

# Mostrar detalles del ítem seleccionado
item_info = engine.catalog_df[
    engine.catalog_df["title"] == selected_item
].iloc[0]
st.info(
    f"**Selected Item:** {item_info['title']} | **Category:**"
    f" {item_info['category']} | **Keywords:** `{item_info['tags']}`"
)

recs = engine.recommend(selected_item, alpha=alpha, top_n=top_n)

col_left, col_right = st.columns([1.2, 1])

with col_left:
  st.subheader(f"Top {top_n} Recommended Resources")
  st.dataframe(
      recs.rename(
          columns={
              "title": "Recommended Title",
              "category": "Category",
              "hybrid_score": "Hybrid Match (%)",
              "content_score": "Content Sim (%)",
              "collaborative_score": "Collab Sim (%)",
          }
      ),
      use_container_width=True,
      hide_index=True,
  )

with col_right:
  st.subheader("Similarity Score Breakdown")
  fig, ax = plt.subplots(figsize=(6.5, 4), dpi=150)
  plot_df = recs.iloc[::-1]
  short_titles = [
      t[:28] + "..." if len(t) > 28 else t for t in plot_df["title"]
  ]

  ax.barh(
      short_titles,
      plot_df["hybrid_score"],
      color="#2563eb",
      label="Hybrid Score (%)",
  )
  ax.set_xlabel("Similarity Score (%)")
  ax.set_xlim(0, 100)
  ax.grid(axis="x", linestyle="--", alpha=0.4)
  plt.tight_layout()
  st.pyplot(fig)
