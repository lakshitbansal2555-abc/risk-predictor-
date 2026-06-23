import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Page config
st.set_page_config(page_title="Autoimmune Predictor", page_icon="🧬")

# Title
st.title("🧬 Autoimmune Disease Predictor")
st.caption("AI-powered early detection system for autoimmune diseases")

# Load dataset
df = pd.read_csv("autoimune.csv")



# Train model
X = df.drop("disease", axis=1)
y = df["disease"]

model = DecisionTreeClassifier()
model.fit(X, y)

# Accuracy
y_pred = model.predict(X)
accuracy = accuracy_score(y, y_pred)

st.sidebar.header("📈 Model Info")
st.sidebar.write(f"Accuracy: {round(accuracy*100,2)}%")

# Sidebar info
st.sidebar.header("ℹ️ About")
st.sidebar.write("Detects early risk of autoimmune diseases ")

# User input
st.header("🩺 Select Your Symptoms")

fatigue = st.checkbox("Fatigue")
joint_pain = st.checkbox("Joint Pain")
skin_rash = st.checkbox("Skin Rash")
fever = st.checkbox("Fever")
hair_loss = st.checkbox("Hair Loss")

# Prediction
if st.button("🔍 Analyze My Health"):

    input_data = [[
        int(fatigue),
        int(joint_pain),
        int(skin_rash),
        int(fever),
        int(hair_loss)
    ]]

    result = model.predict(input_data)[0]
    score = sum(input_data[0]) * 20

    st.subheader("📊 Result")

    if result == "Low":
        st.success(f"Low Risk ✅ | Health Score: {score}/100")
    elif result == "Moderate":
        st.warning(f"Moderate Risk ⚠️ | Health Score: {score}/100")
    else:
        st.error("High Risk 🚨 | Health Score: {score}/100")
        st.write("Possible conditions: Lupus, Rheumatoid Arthritis etc.")

    # Suggestions
    st.subheader("💡 Suggestions")

    if score < 40:
        st.write("✔️ Maintain healthy lifestyle")
        st.write("✔️ Regular exercise")
    elif score < 80:
        st.write("✔️ Improve sleep and diet")
        st.write("✔️ Reduce stress")
    else:
        st.write("⚠️ Consult a doctor immediately")
        st.write("⚠️ Get medical tests done")