import streamlit as st
import pandas as pd
import joblib


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Gaming Player Churn Detector",
    page_icon="🎮",
    layout="wide"
)


# ============================================================
# CUSTOM GAMING CSS
# ============================================================

st.markdown(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800&display=swap');

/* ==========================================================
   MAIN APP
   ========================================================== */

.stApp {
    background:
        radial-gradient(
            circle at 15% 20%,
            rgba(0, 255, 255, 0.12),
            transparent 25%
        ),
        radial-gradient(
            circle at 85% 80%,
            rgba(255, 0, 255, 0.12),
            transparent 25%
        ),
        linear-gradient(
            135deg,
            #050510 0%,
            #0b1020 50%,
            #050510 100%
        );

    color: white;
    font-family: 'Orbitron', sans-serif;
}


/* ==========================================================
   MOVING GRID
   ========================================================== */

.stApp::before {
    content: "";
    position: fixed;

    top: 0;
    left: 0;

    width: 100%;
    height: 100%;

    background-image:
        linear-gradient(
            rgba(0, 255, 255, 0.035) 1px,
            transparent 1px
        ),
        linear-gradient(
            90deg,
            rgba(0, 255, 255, 0.035) 1px,
            transparent 1px
        );

    background-size: 50px 50px;

    animation: gridMove 8s linear infinite;

    pointer-events: none;

    z-index: 0;
}

@keyframes gridMove {
    from {
        background-position: 0 0;
    }

    to {
        background-position: 50px 50px;
    }
}


/* ==========================================================
   CONTENT
   ========================================================== */

[data-testid="stAppViewContainer"] {
    position: relative;
    z-index: 1;
}


/* ==========================================================
   HEADINGS
   ========================================================== */

h1 {
    color: white !important;

    text-align: center;

    font-family: 'Orbitron', sans-serif;

    font-weight: 800;

    letter-spacing: 4px;

    text-shadow:
        0 0 8px cyan,
        0 0 20px cyan,
        0 0 40px rgba(0, 255, 255, 0.5);
}

h2,
h3 {
    font-family: 'Orbitron', sans-serif;

    text-shadow:
        0 0 8px rgba(0, 255, 255, 0.6);
}


/* ==========================================================
   INPUT BOXES
   ========================================================== */

.stNumberInput input,
.stTextInput input {

    background-color: rgba(10, 15, 30, 0.9) !important;

    color: white !important;

    border: 1px solid rgba(0, 255, 255, 0.35) !important;

    border-radius: 10px !important;
}


.stNumberInput input:focus,
.stTextInput input:focus {

    border-color: cyan !important;

    box-shadow:
        0 0 12px rgba(0, 255, 255, 0.5) !important;
}


/* ==========================================================
   SELECT BOX
   ========================================================== */

div[data-baseweb="select"] > div {

    background-color: rgba(10, 15, 30, 0.9) !important;

    border: 1px solid rgba(0, 255, 255, 0.35) !important;

    border-radius: 10px !important;
}


/* ==========================================================
   BUTTON
   ========================================================== */

.stButton > button {

    height: 60px;

    border-radius: 14px;

    border: 1px solid cyan;

    background:
        linear-gradient(
            90deg,
            rgba(0, 255, 255, 0.15),
            rgba(255, 0, 255, 0.15)
        );

    color: white;

    font-family: 'Orbitron', sans-serif;

    font-size: 16px;

    font-weight: 700;

    letter-spacing: 2px;

    box-shadow:
        0 0 10px rgba(0, 255, 255, 0.3);

    transition: all 0.3s ease;
}


.stButton > button:hover {

    transform: scale(1.02);

    border-color: magenta;

    box-shadow:
        0 0 15px cyan,
        0 0 35px rgba(255, 0, 255, 0.5);
}


/* ==========================================================
   METRIC CARDS
   ========================================================== */

div[data-testid="stMetric"] {

    background: rgba(10, 15, 30, 0.75);

    border: 1px solid rgba(0, 255, 255, 0.25);

    border-radius: 15px;

    padding: 20px;

    box-shadow:
        0 0 20px rgba(0, 255, 255, 0.08);

    backdrop-filter: blur(10px);
}


/* ==========================================================
   SIDEBAR
   ========================================================== */

section[data-testid="stSidebar"] {

    background:
        linear-gradient(
            180deg,
            rgba(5, 10, 25, 0.98),
            rgba(10, 5, 25, 0.98)
        );

    border-right: 1px solid rgba(0, 255, 255, 0.2);
}


/* ==========================================================
   DIVIDERS
   ========================================================== */

hr {
    border-color: rgba(0, 255, 255, 0.2) !important;
}


/* ==========================================================
   HIDE STREAMLIT MENU
   ========================================================== */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    data = joblib.load("churn_model.pkl")

    pipeline = data["pipeline"]
    features = data["features"]

    return pipeline, features


try:

    pipeline, features = load_model()

except FileNotFoundError:

    st.error(
        "❌ churn_model.pkl was not found. "
        "Make sure it is in the same folder as app.py."
    )

    st.stop()

except Exception as e:

    st.error(
        f"❌ Error loading churn_model.pkl: {e}"
    )

    st.stop()


# ============================================================
# HEADER
# ============================================================

st.caption("AI POWERED GAMING ANALYTICS")

st.title("🎮 GAMING PLAYER")
st.title("CHURN DETECTION")

st.caption("PREDICT • ANALYZE • RETAIN")

st.divider()


# ============================================================
# DESCRIPTION
# ============================================================

st.subheader(
    "Predict player engagement and identify churn risk"
)

st.write(
    "This system uses a Random Forest Machine Learning model "
    "to analyze gaming behavior and predict the player's "
    "engagement level."
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🎮 Gaming Churn System")

st.sidebar.info(
    """
Risk Classification

🔴 Low Engagement
→ High Churn Risk

🟡 Medium Engagement
→ Medium Churn Risk

🟢 High Engagement
→ Low Churn Risk
"""
)

st.sidebar.divider()

st.sidebar.subheader("Model")

st.sidebar.write("🌲 Random Forest")

st.sidebar.write("🎯 Target: EngagementLevel")


# ============================================================
# PLAYER INFORMATION
# ============================================================

st.subheader("👤 Player Information")

col1, col2, col3 = st.columns(3)


# ============================================================
# COLUMN 1
# ============================================================

with col1:

    age = st.number_input(
        "Age",
        min_value=10,
        max_value=100,
        value=25,
        step=1
    )

    gender = st.selectbox(
        "Gender",
        [
            "Male",
            "Female",
            "Other"
        ]
    )

    location = st.text_input(
        "Location",
        value="USA"
    )

    game_genre = st.selectbox(
        "Game Genre",
        [
            "Action",
            "RPG",
            "Strategy",
            "Sports",
            "Simulation",
            "Adventure"
        ]
    )


# ============================================================
# COLUMN 2
# ============================================================

with col2:

    play_time = st.number_input(
        "Play Time (Hours)",
        min_value=0.0,
        max_value=100.0,
        value=10.0,
        step=0.5
    )

    purchases = st.number_input(
        "In-Game Purchases",
        min_value=0,
        max_value=100,
        value=2,
        step=1
    )

    difficulty = st.selectbox(
        "Game Difficulty",
        [
            "Easy",
            "Medium",
            "Hard"
        ]
    )

    sessions = st.number_input(
        "Sessions Per Week",
        min_value=0,
        max_value=100,
        value=5,
        step=1
    )


# ============================================================
# COLUMN 3
# ============================================================

with col3:

    session_duration = st.number_input(
        "Average Session Duration (Minutes)",
        min_value=0,
        max_value=1000,
        value=60,
        step=5
    )

    player_level = st.number_input(
        "Player Level",
        min_value=1,
        max_value=500,
        value=20,
        step=1
    )

    achievements = st.number_input(
        "Achievements Unlocked",
        min_value=0,
        max_value=1000,
        value=10,
        step=1
    )


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.divider()

predict_button = st.button(
    "🔍 DETECT PLAYER CHURN RISK",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    # --------------------------------------------------------
    # CREATE DATAFRAME
    # --------------------------------------------------------

    player_data = pd.DataFrame({

        "Age": [age],

        "Gender": [gender],

        "Location": [location],

        "GameGenre": [game_genre],

        "PlayTimeHours": [play_time],

        "InGamePurchases": [purchases],

        "GameDifficulty": [difficulty],

        "SessionsPerWeek": [sessions],

        "AvgSessionDurationMinutes": [
            session_duration
        ],

        "PlayerLevel": [player_level],

        "AchievementsUnlocked": [
            achievements
        ]
    })


    # --------------------------------------------------------
    # CHECK FEATURES
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in features
        if feature not in player_data.columns
    ]


    if missing_features:

        st.error(
            "❌ Model features are missing: "
            + ", ".join(missing_features)
        )

        st.stop()


    # --------------------------------------------------------
    # CORRECT FEATURE ORDER
    # --------------------------------------------------------

    player_data = player_data[features]


    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    try:

        prediction = pipeline.predict(
            player_data
        )[0]

        probability_dict = {}

        if hasattr(
            pipeline,
            "predict_proba"
        ):

            probabilities = pipeline.predict_proba(
                player_data
            )[0]

            classes = pipeline.classes_

            probability_dict = dict(
                zip(
                    classes,
                    probabilities
                )
            )


    except Exception as e:

        st.error(
            f"❌ Prediction failed: {e}"
        )

        st.stop()


    # ========================================================
    # RESULT
    # ========================================================

    st.divider()

    st.subheader("📊 Prediction Result")


    # --------------------------------------------------------
    # CHURN CLASSIFICATION
    # --------------------------------------------------------

    if prediction == "Low":

        risk = "HIGH"

        risk_icon = "🔴"

        message = (
            "This player has low engagement "
            "and may be likely to churn."
        )


    elif prediction == "Medium":

        risk = "MEDIUM"

        risk_icon = "🟡"

        message = (
            "This player has moderate engagement "
            "and has a medium churn risk."
        )


    elif prediction == "High":

        risk = "LOW"

        risk_icon = "🟢"

        message = (
            "This player has high engagement "
            "and is likely to remain active."
        )


    else:

        risk = "UNKNOWN"

        risk_icon = "⚪"

        message = (
            f"The model returned: {prediction}"
        )


    # ========================================================
    # RESULT CARDS
    # ========================================================

    result1, result2, result3 = st.columns(3)


    with result1:

        st.metric(
            "Engagement Level",
            prediction
        )


    with result2:

        st.metric(
            "Churn Risk",
            f"{risk_icon} {risk}"
        )


    with result3:

        confidence = probability_dict.get(
            prediction,
            0
        ) * 100

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )


    # ========================================================
    # ANALYSIS
    # ========================================================

    st.info(
        f"**Analysis:** {message}"
    )


    # ========================================================
    # PROBABILITY
    # ========================================================

    st.subheader("📈 Engagement Probability")


    p1, p2, p3 = st.columns(3)


    # --------------------------------------------------------
    # LOW
    # --------------------------------------------------------

    with p1:

        low_probability = (
            probability_dict.get(
                "Low",
                0
            ) * 100
        )

        st.metric(
            "🔴 Low",
            f"{low_probability:.2f}%"
        )

        st.progress(
            int(
                min(
                    max(
                        low_probability,
                        0
                    ),
                    100
                )
            )
        )


    # --------------------------------------------------------
    # MEDIUM
    # --------------------------------------------------------

    with p2:

        medium_probability = (
            probability_dict.get(
                "Medium",
                0
            ) * 100
        )

        st.metric(
            "🟡 Medium",
            f"{medium_probability:.2f}%"
        )

        st.progress(
            int(
                min(
                    max(
                        medium_probability,
                        0
                    ),
                    100
                )
            )
        )


    # --------------------------------------------------------
    # HIGH
    # --------------------------------------------------------

    with p3:

        high_probability = (
            probability_dict.get(
                "High",
                0
            ) * 100
        )

        st.metric(
            "🟢 High",
            f"{high_probability:.2f}%"
        )

        st.progress(
            int(
                min(
                    max(
                        high_probability,
                        0
                    ),
                    100
                )
            )
        )


    # ========================================================
    # RETENTION RECOMMENDATIONS
    # ========================================================

    st.subheader(
        "💡 Player Retention Recommendations"
    )


    if prediction == "Low":

        st.error(
            """
### 🚨 Immediate Retention Actions

• 🎁 Offer a special reward or bonus

• 🔔 Send a personalized re-engagement notification

• 🎁 Provide daily login rewards

• 🎮 Recommend new game content

• ⚡ Offer limited-time challenges

• 👥 Encourage multiplayer activities
"""
        )


    elif prediction == "Medium":

        st.warning(
            """
### ⚠️ Engagement Improvement Actions

• 🏆 Introduce achievement-based rewards

• 👥 Recommend multiplayer events

• 🎯 Provide weekly challenges

• 🗺️ Offer personalized missions

• ⏱️ Encourage longer gaming sessions

• 🎁 Provide milestone rewards
"""
        )


    elif prediction == "High":

        st.success(
            """
### ✅ Keep the Player Engaged

• 🏆 Continue rewarding achievements

• 🔥 Introduce advanced challenges

• 🎮 Recommend new game modes

• 💎 Provide loyalty rewards

• 👥 Encourage social/multiplayer activities

• 🥇 Create exclusive high-level rewards
"""
        )


    # ========================================================
    # PLAYER DATA
    # ========================================================

    with st.expander("🔎 View Player Data"):

        st.dataframe(
            player_data,
            use_container_width=True
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🎮 Gaming Player Churn Detection System | "
    "Random Forest + Streamlit"
)