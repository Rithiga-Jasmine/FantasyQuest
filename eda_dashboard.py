
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
from collections import Counter
from pathlib import Path

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="FantasyQuest AI - EDA",
    page_icon="",
    layout="wide"
)

# -------------------------------
# SIMPLE PROFESSIONAL CSS
# -------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #ffffff;
        color: #222222;
    }

    h1, h2, h3 {
        color: #222222 !important;
        font-weight: 600 !important;
    }

    p, label {
        color: #444444;
    }

    [data-testid="stMetric"] {
        background-color: #fafafa;
        border: 1px solid #dddddd;
        padding: 16px;
        border-radius: 5px;
    }

    [data-testid="stMetricValue"] {
        color: #222222;
    }

    section[data-testid="stSidebar"] {
        background-color: #f7f7f7;
        border-right: 1px solid #dddddd;
    }

    div[data-testid="stVerticalBlock"] > div {
        gap: 0.8rem;
    }

    hr {
        border-color: #dddddd;
    }
</style>
""", unsafe_allow_html=True)


# -------------------------------
# LOAD DATASET
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed_fantasy_stories.csv"

if not DATA_PATH.exists():
    st.error("Dataset not found. Check the CSV file location.")
    st.stop()

df = pd.read_csv(DATA_PATH)

required_columns = ["genre", "story_text"]

if not all(col in df.columns for col in required_columns):
    st.error("Required columns are missing from the dataset.")
    st.write("Available columns:", list(df.columns))
    st.stop()

df["genre"] = df["genre"].fillna("Unknown")
df["story_text"] = df["story_text"].fillna("").astype(str)

if "word_count" not in df.columns:
    df["word_count"] = df["story_text"].str.split().str.len()

df["word_count"] = pd.to_numeric(
    df["word_count"], errors="coerce"
)

df["word_count"] = df["word_count"].fillna(0)


# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("EDA Dashboard")
st.sidebar.markdown("---")

genres = sorted(df["genre"].unique())

selected_genre = st.sidebar.selectbox(
    "Select Genre",
    ["All Genres"] + genres
)

if selected_genre == "All Genres":
    filtered_df = df.copy()
else:
    filtered_df = df[
        df["genre"] == selected_genre
    ].copy()

st.sidebar.markdown("---")
st.sidebar.caption("FantasyQuest AI")
st.sidebar.caption("Dataset Analysis")


# -------------------------------
# MAIN HEADER
# -------------------------------

st.title("FantasyQuest AI")

st.markdown(
    "### Exploratory Data Analysis"
)

st.caption(
    "Analysis of fantasy storytelling data collected "
    "from Hugging Face."
)

st.divider()


# -------------------------------
# DATASET OVERVIEW
# -------------------------------

st.subheader("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Total Stories", len(filtered_df))

with c2:
    st.metric("Genres", filtered_df["genre"].nunique())

with c3:
    avg = filtered_df["word_count"].mean()
    st.metric("Average Word Count", round(avg, 2))

with c4:
    missing = int(filtered_df.isnull().sum().sum())
    st.metric("Missing Values", missing)

st.divider()


# -------------------------------
# CHART STYLE
# -------------------------------

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#999999",
    "axes.labelcolor": "#333333",
    "text.color": "#222222",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "font.size": 10
})


# -------------------------------
# 1. GENRE DISTRIBUTION
# -------------------------------

st.subheader("1. Genre Distribution")

st.caption(
    "Number of stories belonging to each fantasy genre."
)

genre_counts = df["genre"].value_counts()

fig1, ax1 = plt.subplots(figsize=(8, 4))

genre_counts.plot(
    kind="bar",
    ax=ax1,
    color="#777777",
    edgecolor="#444444"
)

ax1.set_xlabel("Genre")
ax1.set_ylabel("Number of Stories")
ax1.tick_params(axis="x", rotation=0)

ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

plt.tight_layout()

st.pyplot(fig1)
plt.close(fig1)

st.divider()


# -------------------------------
# 2. STORY LENGTH DISTRIBUTION
# -------------------------------

st.subheader("2. Story Length Distribution")

st.caption(
    "Distribution of word counts across the selected stories."
)

fig2, ax2 = plt.subplots(figsize=(8, 4))

ax2.hist(
    filtered_df["word_count"],
    bins=10,
    color="#888888",
    edgecolor="#444444"
)

ax2.set_xlabel("Word Count")
ax2.set_ylabel("Number of Stories")

ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout()

st.pyplot(fig2)
plt.close(fig2)

st.divider()


# -------------------------------
# 3. STORY LENGTH BY GENRE
# -------------------------------

st.subheader("3. Story Length Comparison")

st.caption(
    "Comparison of word count variation between genres."
)

fig3, ax3 = plt.subplots(figsize=(8, 4))

filtered_df.boxplot(
    column="word_count",
    by="genre",
    ax=ax3,
    grid=False,
    patch_artist=True,
    boxprops=dict(facecolor="#dddddd")
)

ax3.set_title("")
fig3.suptitle("")
ax3.set_xlabel("Genre")
ax3.set_ylabel("Word Count")

ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)

plt.tight_layout()

st.pyplot(fig3)
plt.close(fig3)

st.divider()


# -------------------------------
# 4. AVERAGE WORD COUNT
# -------------------------------

st.subheader("4. Average Word Count by Genre")

st.caption(
    "Average story length for each fantasy genre."
)

average_words = filtered_df.groupby(
    "genre"
)["word_count"].mean()

fig4, ax4 = plt.subplots(figsize=(8, 4))

average_words.plot(
    kind="bar",
    ax=ax4,
    color="#777777",
    edgecolor="#444444"
)

ax4.set_xlabel("Genre")
ax4.set_ylabel("Average Word Count")
ax4.tick_params(axis="x", rotation=0)

ax4.spines["top"].set_visible(False)
ax4.spines["right"].set_visible(False)

plt.tight_layout()

st.pyplot(fig4)
plt.close(fig4)

st.divider()


# -------------------------------
# 5. MOST FREQUENT WORDS
# -------------------------------

st.subheader("5. Most Frequent Words")

st.caption(
    "Fifteen most frequently occurring words "
    "in the selected fantasy stories."
)

all_text = " ".join(
    filtered_df["story_text"].tolist()
).lower()

words = re.findall(
    r"\b[a-zA-Z]{3,}\b",
    all_text
)

stop_words = {
    "the", "and", "was", "for", "with",
    "that", "you", "his", "her", "they",
    "she", "him", "from", "into", "but",
    "not", "had", "are", "this", "have",
    "were", "their", "then", "your", "what",
    "when", "who", "which", "would", "could",
    "there", "them", "its", "has", "been"
}

filtered_words = [
    word for word in words
    if word not in stop_words
]

word_counts = Counter(
    filtered_words
).most_common(15)

if word_counts:

    word_df = pd.DataFrame(
        word_counts,
        columns=["Word", "Frequency"]
    )

    fig5, ax5 = plt.subplots(figsize=(9, 5))

    ax5.barh(
        word_df["Word"],
        word_df["Frequency"],
        color="#888888",
        edgecolor="#444444"
    )

    ax5.set_xlabel("Frequency")
    ax5.set_ylabel("Word")
    ax5.invert_yaxis()

    ax5.spines["top"].set_visible(False)
    ax5.spines["right"].set_visible(False)

    plt.tight_layout()

    st.pyplot(fig5)
    plt.close(fig5)

else:
    st.info("No words available for analysis.")

st.divider()


# -------------------------------
# DATASET DETAILS
# -------------------------------

st.subheader("Dataset Details")

col1, col2 = st.columns(2)

with col1:
    st.write("**Dataset Shape:**", df.shape)
    st.write("**Columns:**", list(df.columns))
    st.write("**Duplicate Records:**", df.duplicated().sum())

with col2:
    st.write("**Missing Values:**")
    st.dataframe(
        df.isnull().sum().rename("Missing Count"),
        width="stretch"
    )

with st.expander("View Dataset Records"):
    st.dataframe(
        filtered_df,
        width="stretch"
    )


# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "FantasyQuest AI | Exploratory Data Analysis | "
    "Python, Pandas, Matplotlib and Streamlit"
)
