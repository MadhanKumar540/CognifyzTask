import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ================================
# LOAD DATA
# ================================
df = pd.read_csv("Dataset .csv")
df.columns = [c.strip() for c in df.columns]

# Dataset column names
CUISINE_COL = "Cuisines"
PRICE_COL = "Price range"
RATING_COL = "Aggregate rating"

# Fill missing values
df[CUISINE_COL] = df[CUISINE_COL].fillna("")
df[PRICE_COL] = df[PRICE_COL].fillna(df[PRICE_COL].median())
df[RATING_COL] = pd.to_numeric(df[RATING_COL], errors="coerce").fillna(0)

# ================================
# CREATE FEATURES
# ================================
df["combined_features"] = (
    df[CUISINE_COL].astype(str) + " " +
    df[PRICE_COL].astype(str)
)

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["combined_features"])

st.title("🍽️ Restaurant Recommendation System")
st.write("Find the best restaurants based on your preferences!")

# ================================
# USER INPUT (UI)
# ================================
user_cuisine = st.text_input("Enter preferred cuisine", "Italian")

user_min_price = st.slider(
    "Select minimum price range (1 = Cheap, 4 = Expensive)",
    min_value=1, max_value=4, value=1
)

user_min_rating = st.slider(
    "Select minimum restaurant rating",
    min_value=0.0, max_value=5.0, value=3.0, step=0.1
)

top_n = st.number_input("How many results do you want?", min_value=1, max_value=50, value=10)

# ================================
# RUN RECOMMENDATION
# ================================
if st.button("Get Recommendations"):
    user_query = user_cuisine + " " + str(user_min_price)
    user_vector = vectorizer.transform([user_query])

    similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()
    df["similarity"] = similarity_scores

    recommended = df.copy()

    # filters
    recommended = recommended[recommended[PRICE_COL] >= user_min_price]
    recommended = recommended[recommended[RATING_COL] >= user_min_rating]

    # sort
    recommended = recommended.sort_values("similarity", ascending=False)

    st.subheader("🔎 Top Restaurant Recommendations")

    if recommended.empty:
        st.error("❌ No restaurants match your filters. Try lowering the rating or price.")
    else:
        st.dataframe(
            recommended[["Restaurant Name", CUISINE_COL, PRICE_COL, RATING_COL, "similarity"]]
            .head(top_n)
        )
