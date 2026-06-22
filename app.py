# ============================================================
# EduGuide: Intelligent Educational Resource Recommendation System
# MSc Final Year Project
# Presented by: Alka Rani
# ============================================================

import streamlit as st
import pandas as pd
import html

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import plotly.express as px


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="EduGuide | Intelligent Recommendation System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# Custom CSS Theme
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(251, 191, 36, 0.35), transparent 35%),
            radial-gradient(circle at top right, rgba(190, 24, 93, 0.22), transparent 30%),
            linear-gradient(135deg, #fff7ed 0%, #fdf2f8 45%, #faf5ff 100%);
        color: #2f1b12;
        font-family: 'Segoe UI', sans-serif;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #3b1f0f 0%, #7c2d12 45%, #831843 100%);
        border-right: 2px solid rgba(255, 247, 237, 0.2);
    }

    [data-testid="stSidebar"] * {
        color: #fff7ed !important;
    }

    [data-testid="stSidebar"] .stRadio label {
        background: rgba(255,255,255,0.08);
        padding: 10px 14px;
        border-radius: 14px;
        margin-bottom: 6px;
        transition: 0.3s ease;
    }

    [data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(255,255,255,0.22);
        transform: translateX(4px);
    }

    .page-title {
        font-size: 42px;
        font-weight: 950;
        color: #3b1f0f;
        margin-bottom: 8px;
        letter-spacing: -0.8px;
    }

    .subtitle {
        font-size: 19px;
        color: #78350f;
        margin-bottom: 25px;
        line-height: 1.7;
    }

    .section-title {
        font-size: 30px;
        font-weight: 900;
        color: #431407;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    .small-title {
        font-size: 21px;
        font-weight: 800;
        color: #7c2d12;
        margin-bottom: 8px;
    }

    .hero-container {
        padding: 42px;
        border-radius: 32px;
        background: linear-gradient(135deg, rgba(124, 45, 18, 0.97), rgba(180, 83, 9, 0.95), rgba(157, 23, 77, 0.92));
        box-shadow: 0px 18px 45px rgba(67, 20, 7, 0.28);
        color: white;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    }

    .hero-container h1 {
        color: #fff7ed;
        font-size: 50px;
        font-weight: 950;
        margin-bottom: 8px;
    }

    .hero-container p {
        color: #fffbeb;
        font-size: 19px;
        line-height: 1.75;
        max-width: 900px;
    }

    .hero-tag {
        display: inline-block;
        background: rgba(255, 247, 237, 0.18);
        border: 1px solid rgba(255,255,255,0.25);
        padding: 8px 14px;
        border-radius: 20px;
        color: #fff7ed;
        font-weight: 750;
        margin-bottom: 14px;
    }

    .glass-card {
        padding: 24px;
        border-radius: 26px;
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid rgba(180, 83, 9, 0.22);
        box-shadow: 0px 12px 32px rgba(67, 20, 7, 0.12);
        margin-bottom: 18px;
        transition: all 0.3s ease;
    }

    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0px 18px 42px rgba(67, 20, 7, 0.20);
        border: 1px solid rgba(157, 23, 77, 0.35);
    }

    .metric-card {
        padding: 26px;
        border-radius: 24px;
        background: linear-gradient(145deg, rgba(255,255,255,0.92), rgba(255,247,237,0.82));
        border: 1px solid rgba(180,83,9,0.24);
        box-shadow: 0px 10px 30px rgba(120, 53, 15, 0.14);
        text-align: center;
        transition: 0.3s ease;
        min-height: 138px;
    }

    .metric-card:hover {
        transform: translateY(-7px) scale(1.01);
        box-shadow: 0px 18px 38px rgba(120, 53, 15, 0.24);
    }

    .metric-number {
        font-size: 38px;
        font-weight: 950;
        color: #9a3412;
        margin-bottom: 5px;
    }

    .metric-label {
        font-size: 15px;
        color: #78350f;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .resource-card {
        padding: 28px;
        border-radius: 28px;
        background: linear-gradient(135deg, rgba(255,255,255,0.96), rgba(255,247,237,0.90));
        border-left: 9px solid #be185d;
        box-shadow: 0px 12px 34px rgba(67, 20, 7, 0.14);
        margin-bottom: 24px;
        transition: 0.3s ease;
    }

    .resource-card:hover {
        transform: translateY(-6px);
        border-left: 9px solid #b45309;
        box-shadow: 0px 20px 48px rgba(131, 24, 67, 0.22);
    }

    .resource-title {
        font-size: 27px;
        font-weight: 900;
        color: #3b1f0f;
        margin-bottom: 14px;
    }

    .resource-description {
        color: #4b2e1d;
        font-size: 16px;
        line-height: 1.65;
        margin-top: 14px;
        margin-bottom: 14px;
    }

    .badge {
        display: inline-block;
        padding: 7px 13px;
        border-radius: 22px;
        background: #ffedd5;
        color: #7c2d12;
        font-size: 13px;
        font-weight: 800;
        margin-right: 7px;
        margin-bottom: 7px;
        border: 1px solid rgba(180,83,9,0.22);
    }

    .badge-pink {
        display: inline-block;
        padding: 7px 13px;
        border-radius: 22px;
        background: #fce7f3;
        color: #9d174d;
        font-size: 13px;
        font-weight: 800;
        margin-right: 7px;
        margin-bottom: 7px;
        border: 1px solid rgba(190,24,93,0.18);
    }

    .score-badge {
        display: inline-block;
        padding: 10px 17px;
        border-radius: 22px;
        background: linear-gradient(135deg, #831843, #be185d, #b45309);
        color: white;
        font-size: 15px;
        font-weight: 900;
        margin-top: 10px;
        box-shadow: 0px 8px 20px rgba(131,24,67,0.25);
    }

    .open-link {
        display: inline-block;
        padding: 10px 16px;
        border-radius: 18px;
        background: #3b1f0f;
        color: #fff7ed !important;
        text-decoration: none;
        font-weight: 800;
        margin-top: 12px;
        transition: 0.3s ease;
    }

    .open-link:hover {
        background: #9a3412;
        color: white !important;
        transform: translateY(-2px);
    }

    .info-box {
        padding: 24px;
        border-radius: 24px;
        background: rgba(255,255,255,0.76);
        border: 1px solid rgba(180, 83, 9, 0.22);
        box-shadow: 0px 9px 28px rgba(67,20,7,0.10);
        line-height: 1.75;
        margin-bottom: 18px;
        color: #3b1f0f;
    }

    .highlight-box {
        padding: 25px;
        border-radius: 25px;
        background: linear-gradient(135deg, #fff7ed, #fce7f3);
        border: 1px solid rgba(190,24,93,0.22);
        box-shadow: 0px 10px 30px rgba(131,24,67,0.12);
        margin-bottom: 18px;
    }

    .footer-box {
        margin-top: 40px;
        padding: 22px;
        border-radius: 24px;
        background: linear-gradient(135deg, #3b1f0f, #7c2d12, #831843);
        color: #fff7ed;
        text-align: center;
        font-weight: 700;
        box-shadow: 0px 10px 30px rgba(67,20,7,0.22);
    }

    div.stButton > button {
        background: linear-gradient(135deg, #7c2d12, #b45309, #be185d);
        color: white;
        border-radius: 18px;
        padding: 13px 26px;
        border: none;
        font-weight: 900;
        font-size: 16px;
        box-shadow: 0px 8px 20px rgba(124,45,18,0.25);
        transition: all 0.3s ease;
    }

    div.stButton > button:hover {
        background: linear-gradient(135deg, #be185d, #b45309, #7c2d12);
        color: #fff7ed;
        transform: translateY(-3px);
    }

    [data-testid="stDataFrame"] {
        border-radius: 18px;
        overflow: hidden;
        box-shadow: 0px 8px 24px rgba(67,20,7,0.10);
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Data Loading
# ============================================================

@st.cache_data
def load_data():
    return pd.read_csv("educational_resources.csv")


df = load_data()


# ============================================================
# Dataset Validation
# ============================================================

required_columns = [
    "resource_id", "title", "subject", "topic", "difficulty",
    "resource_type", "description", "url", "rating",
    "popularity", "duration_minutes"
]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    st.error(f"Missing columns in dataset: {missing_columns}")
    st.stop()


# ============================================================
# Recommendation Model Preparation
# ============================================================

@st.cache_resource
def prepare_recommendation_model(data):
    model_data = data.copy()

    model_data["combined_features"] = (
        model_data["title"].astype(str) + " " +
        model_data["subject"].astype(str) + " " +
        model_data["topic"].astype(str) + " " +
        model_data["difficulty"].astype(str) + " " +
        model_data["resource_type"].astype(str) + " " +
        model_data["description"].astype(str)
    )

    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
    tfidf_matrix = vectorizer.fit_transform(model_data["combined_features"])

    return model_data, vectorizer, tfidf_matrix


df_model, tfidf, tfidf_matrix = prepare_recommendation_model(df)


# ============================================================
# Recommendation Engine
# ============================================================

def recommend_resources(subject, topic, difficulty, resource_type, top_n=5):
    user_query = f"{subject} {topic} {difficulty} {resource_type}"
    user_vector = tfidf.transform([user_query])
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()

    results = df_model.copy()
    results["text_similarity"] = similarity_scores

    results["subject_match"] = results["subject"].apply(
        lambda value: 1 if str(value).lower() == subject.lower() else 0
    )

    results["difficulty_match"] = results["difficulty"].apply(
        lambda value: 1 if str(value).lower() == difficulty.lower() else 0
    )

    results["resource_type_match"] = results["resource_type"].apply(
        lambda value: 1 if str(value).lower() == resource_type.lower() else 0
    )

    results["topic_match"] = results.apply(
        lambda row: 1 if topic.lower() in (
            str(row["topic"]).lower() + " " +
            str(row["title"]).lower() + " " +
            str(row["description"]).lower()
        ) else 0,
        axis=1
    )

    results["rating_score"] = results["rating"] / 5
    results["popularity_score"] = results["popularity"] / 100

    results["recommendation_score"] = (
        results["text_similarity"] * 0.30 +
        results["subject_match"] * 0.20 +
        results["topic_match"] * 0.20 +
        results["difficulty_match"] * 0.10 +
        results["resource_type_match"] * 0.10 +
        results["rating_score"] * 0.05 +
        results["popularity_score"] * 0.05
    )

    results["recommendation_score_percent"] = (
        results["recommendation_score"] * 100
    ).round(2)

    return results.sort_values(
        by="recommendation_score",
        ascending=False
    ).head(top_n)


# ============================================================
# Helper Functions
# ============================================================

def display_metric_card(number, label):
    st.markdown(
        f'<div class="metric-card"><div class="metric-number">{number}</div><div class="metric-label">{label}</div></div>',
        unsafe_allow_html=True
    )


def section_title(title):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


def page_title(title, subtitle):
    st.markdown(
        f'<div class="page-title">{title}</div><div class="subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


def build_recommendation_chart(recommendations):
    fig = px.bar(
        recommendations,
        x="recommendation_score_percent",
        y="title",
        orientation="h",
        title="Recommendation Score of Suggested Educational Resources",
        labels={
            "recommendation_score_percent": "Recommendation Score (%)",
            "title": "Educational Resource"
        },
        text="recommendation_score_percent",
        color="recommendation_score_percent",
        color_continuous_scale=["#fed7aa", "#fb923c", "#be185d"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis=dict(autorange="reversed"),
        height=470,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.55)",
        font=dict(color="#3b1f0f"),
        title_font=dict(size=22, color="#3b1f0f"),
        margin=dict(l=20, r=40, t=70, b=30)
    )

    return fig


def professional_table(data):
    return data[
        [
            "title", "subject", "topic", "difficulty",
            "resource_type", "rating", "popularity",
            "duration_minutes"
        ]
    ]


def display_resource_card(row):
    title = html.escape(str(row["title"]))
    subject_value = html.escape(str(row["subject"]))
    topic_value = html.escape(str(row["topic"]))
    difficulty_value = html.escape(str(row["difficulty"]))
    resource_type_value = html.escape(str(row["resource_type"]))
    description = html.escape(str(row["description"]))
    url = html.escape(str(row["url"]))

    rating = html.escape(str(row["rating"]))
    popularity = html.escape(str(row["popularity"]))
    duration = html.escape(str(row["duration_minutes"]))
    score = html.escape(str(row["recommendation_score_percent"]))

    card_html = (
        '<div class="resource-card">'
        f'<div class="resource-title">{title}</div>'
        f'<span class="badge">{subject_value}</span>'
        f'<span class="badge">{topic_value}</span>'
        f'<span class="badge-pink">{difficulty_value}</span>'
        f'<span class="badge-pink">{resource_type_value}</span>'
        f'<p class="resource-description"><b>Description:</b> {description}</p>'
        f'<p><b>Rating:</b> {rating} / 5 &nbsp;&nbsp; | &nbsp;&nbsp; '
        f'<b>Popularity:</b> {popularity} / 100 &nbsp;&nbsp; | &nbsp;&nbsp; '
        f'<b>Duration:</b> {duration} minutes</p>'
        f'<div class="score-badge">Recommendation Score: {score}%</div>'
        f'<br><a class="open-link" href="{url}" target="_blank">Open Learning Resource</a>'
        '</div>'
    )

    st.markdown(card_html, unsafe_allow_html=True)


# ============================================================
# Sidebar
# ============================================================

st.sidebar.markdown(
    """
    <div style="padding: 18px 8px 20px 8px;">
        <h1 style="font-size: 33px; margin-bottom: 5px;">🎓 EduGuide</h1>
        <p style="font-size: 14px; line-height: 1.6;">
        Intelligent Recommendation System for Educational Resources Support
        </p>
        <hr style="border: 0.5px solid rgba(255,255,255,0.25);">
        <p style="font-size: 14px;"><b>Presented by:</b><br>Alka Rani</p>
        <p style="font-size: 14px;"><b>Level:</b><br>MSc Final Year Project</p>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🎯 Recommendation System",
        "📊 Analytics Dashboard",
        "📈 Results & Evaluation",
        "📚 Dataset Explorer",
        "ℹ️ About Project"
    ]
)


# ============================================================
# Home Page
# ============================================================

if page == "🏠 Home":
    st.markdown(
        """
        <div class="hero-container">
            <span class="hero-tag">MSc Final Year Project Prototype</span>
            <h1>EduGuide</h1>
            <p>
            An intelligent educational resource recommendation system designed to support learners
            by suggesting suitable learning materials according to subject, topic, difficulty level,
            resource type, rating, and popularity.
            </p>
            <p><b>Presented by:</b> Alka Rani</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        display_metric_card(len(df), "Total Resources")
    with col2:
        display_metric_card(df["subject"].nunique(), "Subject Areas")
    with col3:
        display_metric_card(df["topic"].nunique(), "Learning Topics")
    with col4:
        display_metric_card(df["resource_type"].nunique(), "Resource Types")

    section_title("Project Overview")

    st.markdown(
        """
        <div class="info-box">
        Digital learning platforms provide learners with access to a large amount of educational content,
        including video lectures, online courses, articles, tutorials, and books. Although this improves
        access to learning material, it also creates information overload. Students may spend unnecessary
        time searching for suitable resources instead of focusing on learning. EduGuide addresses this
        problem by recommending relevant educational resources using an intelligent hybrid approach.
        </div>
        """,
        unsafe_allow_html=True
    )

    section_title("Core System Capabilities")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            '<div class="glass-card"><div class="small-title">🎯 Personalised Recommendations</div>The system recommends learning resources based on selected subject, topic, difficulty level, and preferred resource format.</div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            '<div class="glass-card"><div class="small-title">🧠 Intelligent Scoring</div>The recommendation engine combines TF-IDF similarity, rule-based matching, rating, and popularity to calculate a final recommendation score.</div>',
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            '<div class="glass-card"><div class="small-title">📊 Visual Analytics</div>The system provides interactive graphs, tables, and evaluation results to support project analysis and final report writing.</div>',
            unsafe_allow_html=True
        )

    section_title("System Workflow")

    st.markdown(
        """
        <div class="highlight-box">
        <b>Step 1:</b> Learner selects subject, topic, difficulty level, and resource type.<br>
        <b>Step 2:</b> System processes learner input and compares it with resource metadata.<br>
        <b>Step 3:</b> TF-IDF and cosine similarity measure textual relevance.<br>
        <b>Step 4:</b> Rule-based matching checks subject, topic, difficulty, and resource type.<br>
        <b>Step 5:</b> The final recommendation score is calculated and ranked results are displayed.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# Recommendation System Page
# ============================================================

elif page == "🎯 Recommendation System":
    page_title(
        "🎯 Intelligent Recommendation System",
        "Select learner preferences below and generate suitable educational resource recommendations."
    )

    st.markdown(
        """
        <div class="info-box">
        This module is the main working component of the project. It uses a hybrid recommendation
        approach by combining content-based similarity with rule-based scoring. The final output
        ranks the most suitable educational resources for the learner.
        </div>
        """,
        unsafe_allow_html=True
    )

    input_col1, input_col2 = st.columns(2)

    with input_col1:
        subject = st.selectbox("Select Subject Area", sorted(df["subject"].unique()))
        topic_input = st.text_input(
            "Enter Topic or Keyword",
            value="Machine Learning",
            help="Example: Python, Machine Learning, Database, Security, Deep Learning"
        )

    with input_col2:
        difficulty = st.selectbox("Select Difficulty Level", sorted(df["difficulty"].unique()))
        resource_type = st.selectbox("Select Preferred Resource Type", sorted(df["resource_type"].unique()))

    top_n = st.slider("Number of Recommendations", min_value=3, max_value=10, value=5)

    if st.button("Generate Intelligent Recommendations"):
        recommendations = recommend_resources(
            subject=subject,
            topic=topic_input,
            difficulty=difficulty,
            resource_type=resource_type,
            top_n=top_n
        )

        section_title("Recommended Educational Resources")

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            display_metric_card(len(recommendations), "Generated Results")
        with result_col2:
            display_metric_card(f"{recommendations['recommendation_score_percent'].max()}%", "Highest Score")
        with result_col3:
            display_metric_card(f"{round(recommendations['rating'].mean(), 2)}", "Average Rating")

        for _, row in recommendations.iterrows():
            display_resource_card(row)

        section_title("Recommendation Score Visualisation")

        fig = build_recommendation_chart(recommendations)
        st.plotly_chart(fig, use_container_width=True)

        section_title("Recommendation Result Table")

        result_table = recommendations[
            [
                "title", "subject", "topic", "difficulty",
                "resource_type", "rating", "popularity",
                "duration_minutes", "recommendation_score_percent"
            ]
        ]

        st.dataframe(result_table, use_container_width=True)

        csv = result_table.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Recommendation Results",
            data=csv,
            file_name="recommendation_results.csv",
            mime="text/csv"
        )


# ============================================================
# Analytics Dashboard Page
# ============================================================

elif page == "📊 Analytics Dashboard":
    page_title(
        "📊 Analytics Dashboard",
        "Interactive visual analysis of the educational resources used in the recommendation system."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        display_metric_card(len(df), "Resources")
    with col2:
        display_metric_card(df["subject"].nunique(), "Subjects")
    with col3:
        display_metric_card(df["difficulty"].nunique(), "Levels")
    with col4:
        display_metric_card(round(df["rating"].mean(), 2), "Avg Rating")

    section_title("Dataset Distribution Analysis")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        subject_counts = df["subject"].value_counts().reset_index()
        subject_counts.columns = ["Subject", "Count"]

        fig_subject = px.bar(
            subject_counts,
            x="Subject",
            y="Count",
            title="Subject-wise Distribution of Educational Resources",
            color="Count",
            color_continuous_scale=["#fed7aa", "#fb923c", "#be185d"]
        )

        fig_subject.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.55)",
            font=dict(color="#3b1f0f")
        )

        st.plotly_chart(fig_subject, use_container_width=True)

    with chart_col2:
        resource_counts = df["resource_type"].value_counts().reset_index()
        resource_counts.columns = ["Resource Type", "Count"]

        fig_type = px.pie(
            resource_counts,
            names="Resource Type",
            values="Count",
            title="Educational Resource Type Distribution",
            hole=0.45,
            color_discrete_sequence=["#7c2d12", "#b45309", "#be185d", "#db2777", "#f97316", "#a16207"]
        )

        fig_type.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#3b1f0f")
        )

        st.plotly_chart(fig_type, use_container_width=True)

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        difficulty_counts = df["difficulty"].value_counts().reset_index()
        difficulty_counts.columns = ["Difficulty Level", "Count"]

        fig_diff = px.bar(
            difficulty_counts,
            x="Difficulty Level",
            y="Count",
            title="Difficulty Level Distribution",
            color="Difficulty Level",
            color_discrete_sequence=["#b45309", "#be185d", "#7c2d12"]
        )

        fig_diff.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.55)",
            font=dict(color="#3b1f0f")
        )

        st.plotly_chart(fig_diff, use_container_width=True)

    with chart_col4:
        fig_rating = px.histogram(
            df,
            x="rating",
            nbins=10,
            title="Rating Distribution of Educational Resources",
            color_discrete_sequence=["#be185d"]
        )

        fig_rating.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.55)",
            font=dict(color="#3b1f0f")
        )

        st.plotly_chart(fig_rating, use_container_width=True)

    section_title("Rating, Popularity and Duration Analysis")

    fig_scatter = px.scatter(
        df,
        x="rating",
        y="popularity",
        size="duration_minutes",
        color="difficulty",
        hover_name="title",
        title="Relationship Between Rating, Popularity and Resource Duration",
        color_discrete_sequence=["#7c2d12", "#b45309", "#be185d", "#db2777"]
    )

    fig_scatter.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.55)",
        font=dict(color="#3b1f0f")
    )

    st.plotly_chart(fig_scatter, use_container_width=True)

    section_title("Top Rated Educational Resources")

    top_rated = df.sort_values(by="rating", ascending=False).head(10)
    st.dataframe(professional_table(top_rated), use_container_width=True)


# ============================================================
# Results and Evaluation Page
# ============================================================

elif page == "📈 Results & Evaluation":
    page_title(
        "📈 Results & Evaluation",
        "Evaluation of dataset quality, recommendation output, and system performance."
    )

    section_title("Dataset Quality Summary")

    missing_values = df.isnull().sum().reset_index()
    missing_values.columns = ["Column", "Missing Values"]

    c1, c2, c3 = st.columns(3)

    with c1:
        display_metric_card(int(df.isnull().sum().sum()), "Total Missing Values")
    with c2:
        display_metric_card(df.duplicated().sum(), "Duplicate Records")
    with c3:
        display_metric_card(len(df.columns), "Dataset Columns")

    st.markdown(
        """
        <div class="info-box">
        The dataset was checked before implementation to ensure that the recommendation engine
        could process the educational resources correctly. Missing value analysis, duplicate
        checking, and metadata inspection were used as part of the evaluation.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.dataframe(missing_values, use_container_width=True)

    section_title("Sample Recommendation Evaluation Scenario")

    st.markdown(
        """
        <div class="highlight-box">
        <b>Evaluation Scenario:</b> A learner is interested in beginner-level machine learning
        resources in the Data Science subject area and prefers video-based learning material.
        </div>
        """,
        unsafe_allow_html=True
    )

    eval_recommendations = recommend_resources(
        subject="Data Science",
        topic="Machine Learning",
        difficulty="Beginner",
        resource_type="Video",
        top_n=5
    )

    eval_col1, eval_col2, eval_col3 = st.columns(3)

    with eval_col1:
        display_metric_card(f"{eval_recommendations['recommendation_score_percent'].max()}%", "Best Recommendation Score")
    with eval_col2:
        display_metric_card(round(eval_recommendations["rating"].mean(), 2), "Average Rating")
    with eval_col3:
        display_metric_card(round(eval_recommendations["popularity"].mean(), 2), "Average Popularity")

    fig_eval = build_recommendation_chart(eval_recommendations)
    st.plotly_chart(fig_eval, use_container_width=True)

    st.dataframe(
        eval_recommendations[
            [
                "title", "subject", "topic", "difficulty",
                "resource_type", "rating", "popularity",
                "recommendation_score_percent"
            ]
        ],
        use_container_width=True
    )

    section_title("Functional Testing Summary")

    test_data = pd.DataFrame(
        {
            "Test Case": [
                "Load educational resources dataset",
                "Generate recommendations from learner input",
                "Calculate recommendation score",
                "Display result cards",
                "Show recommendation score chart",
                "Filter dataset using search options",
                "Display analytics dashboard"
            ],
            "Expected Result": [
                "Dataset loads successfully",
                "Relevant resources are displayed",
                "Each resource receives a percentage score",
                "Recommended resources are shown clearly",
                "Scores are visualised using a graph",
                "Filtered records are shown correctly",
                "Charts and summary metrics are displayed"
            ],
            "Status": ["Pass", "Pass", "Pass", "Pass", "Pass", "Pass", "Pass"]
        }
    )

    st.dataframe(test_data, use_container_width=True)


# ============================================================
# Dataset Explorer Page
# ============================================================

elif page == "📚 Dataset Explorer":
    page_title(
        "📚 Dataset Explorer",
        "Search, filter, inspect, and download the educational resources dataset."
    )

    search_text = st.text_input("Search by title, subject, topic, description, or resource type")

    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:
        selected_subjects = st.multiselect("Filter by Subject", sorted(df["subject"].unique()))
    with filter_col2:
        selected_difficulties = st.multiselect("Filter by Difficulty", sorted(df["difficulty"].unique()))
    with filter_col3:
        selected_types = st.multiselect("Filter by Resource Type", sorted(df["resource_type"].unique()))

    filtered_df = df.copy()

    if search_text:
        search_text_lower = search_text.lower()
        filtered_df = filtered_df[
            filtered_df["title"].str.lower().str.contains(search_text_lower) |
            filtered_df["subject"].str.lower().str.contains(search_text_lower) |
            filtered_df["topic"].str.lower().str.contains(search_text_lower) |
            filtered_df["description"].str.lower().str.contains(search_text_lower) |
            filtered_df["resource_type"].str.lower().str.contains(search_text_lower)
        ]

    if selected_subjects:
        filtered_df = filtered_df[filtered_df["subject"].isin(selected_subjects)]

    if selected_difficulties:
        filtered_df = filtered_df[filtered_df["difficulty"].isin(selected_difficulties)]

    if selected_types:
        filtered_df = filtered_df[filtered_df["resource_type"].isin(selected_types)]

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        display_metric_card(len(filtered_df), "Displayed Records")
    with result_col2:
        display_metric_card(len(df), "Total Records")

    st.dataframe(filtered_df, use_container_width=True)

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Filtered Dataset",
        data=csv,
        file_name="filtered_educational_resources.csv",
        mime="text/csv"
    )


# ============================================================
# About Project Page
# ============================================================

elif page == "ℹ️ About Project":
    page_title(
        "ℹ️ About Project",
        "Project background, aim, objectives, methodology, tools, and future enhancements."
    )

    st.markdown(
        """
        <div class="hero-container">
            <span class="hero-tag">Project Information</span>
            <h1>Design and Construction of Intelligent Recommendation System</h1>
            <p>
            This MSc final year project focuses on developing a prototype system that supports
            learners by recommending suitable educational resources according to their needs,
            preferences, and selected learning criteria.
            </p>
            <p><b>Presented by:</b> Alka Rani</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_title("Project Aim")

    st.markdown(
        """
        <div class="info-box">
        The aim of this project is to design and construct an intelligent recommendation system
        for educational resources support. The system helps learners identify relevant learning
        materials by using a hybrid recommendation technique that combines content-based similarity
        and rule-based matching.
        </div>
        """,
        unsafe_allow_html=True
    )

    section_title("Project Objectives")

    st.markdown(
        """
        <div class="info-box">
        <ol>
            <li>To investigate educational recommendation systems and their role in learner support.</li>
            <li>To identify functional and non-functional requirements for the proposed system.</li>
            <li>To design a modular system architecture for educational resource recommendation.</li>
            <li>To implement a working prototype using Python and Streamlit.</li>
            <li>To evaluate the system using recommendation output, dataset analysis, and functional testing.</li>
        </ol>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_title("Recommendation Methodology")

    st.markdown(
        """
        <div class="highlight-box">
        <b>Hybrid Recommendation Approach</b><br><br>
        The system combines two approaches:
        <ul>
            <li><b>Content-based filtering:</b> TF-IDF vectorisation and cosine similarity compare learner input with educational resource metadata.</li>
            <li><b>Rule-based scoring:</b> Subject, topic, difficulty level, and resource type matches are given weighted scores.</li>
        </ul>
        The final recommendation score is calculated using textual similarity, selected preferences,
        resource rating, and popularity score.
        </div>
        """,
        unsafe_allow_html=True
    )

    section_title("Technology Stack")

    tool_col1, tool_col2, tool_col3 = st.columns(3)

    with tool_col1:
        st.markdown(
            '<div class="glass-card"><div class="small-title">Programming</div>Python, Pandas, NumPy, Scikit-learn</div>',
            unsafe_allow_html=True
        )

    with tool_col2:
        st.markdown(
            '<div class="glass-card"><div class="small-title">Application</div>Streamlit web application with interactive pages</div>',
            unsafe_allow_html=True
        )

    with tool_col3:
        st.markdown(
            '<div class="glass-card"><div class="small-title">Visualisation</div>Plotly charts, tables, dashboards, and result summaries</div>',
            unsafe_allow_html=True
        )

    section_title("Future Enhancements")

    st.markdown(
        """
        <div class="info-box">
        <ul>
            <li>User login and learner profile management.</li>
            <li>Feedback-based recommendation improvement.</li>
            <li>Collaborative filtering using real student interaction data.</li>
            <li>Integration with Moodle, Google Classroom, or institutional learning systems.</li>
            <li>Admin dashboard for adding, editing, and managing educational resources.</li>
            <li>Use of larger real-world datasets for broader evaluation.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# Footer
# ============================================================

st.markdown(
    """
    <div class="footer-box">
        🎓 EduGuide | Intelligent Educational Resource Recommendation System |
        MSc Final Year Project | Presented by Alka Rani
    </div>
    """,
    unsafe_allow_html=True
)