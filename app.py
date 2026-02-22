import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# Ensure src folder accessible
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from scorer import score_response

st.set_page_config(
    page_title="AI Fairness & Trust Recovery Engine",
    layout="wide"
)

st.markdown("""
# ✈ AI-Based Fairness & Trust Recovery Engine  
### Behavioural Economics + AI Analytics for Airline Complaint Handling
""")

st.markdown("---")

# =========================
# FILE UPLOAD
# =========================

uploaded_file = st.file_uploader("Upload Airline Response CSV", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    results = df["Response_Text"].apply(score_response)
    df[[
        "Empathy",
        "Ownership",
        "Blame",
        "Timeline",
        "Framing",
        "Sentiment",
        "Fairness_Index",
        "Escalation_Risk"
    ]] = pd.DataFrame(results.tolist(), index=df.index)

    # =========================
    # FAIRNESS THRESHOLD SLIDER
    # =========================
    st.markdown("## ⚙ Dynamic Fairness Simulation")

    threshold = st.slider("Select Fairness Threshold for Low Risk Classification", 40, 90, 70)

    df["Dynamic_Risk"] = df["Fairness_Index"].apply(
        lambda x: "Low" if x >= threshold else "High"
    )

    # =========================
    # KPI METRICS
    # =========================
    st.markdown("## 📊 Executive Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Average Fairness Score", round(df["Fairness_Index"].mean(), 2))
    col2.metric("High Risk % (Dynamic)", round((df["Dynamic_Risk"] == "High").mean() * 100, 2))
    col3.metric("Average Sentiment", round(df["Sentiment"].mean(), 2))

    st.markdown("---")

    # =========================
    # INTERACTIVE CHARTS
    # =========================
    st.markdown("## 📈 Fairness Analytics")

    colA, colB = st.columns(2)

    if "Type" in df.columns:
        fig1 = px.bar(df, x="Type", y="Fairness_Index",
                      color="Type",
                      title="Fairness Score by Response Type",
                      barmode="group")
        colA.plotly_chart(fig1, use_container_width=True)

    fig2 = px.pie(df, names="Dynamic_Risk",
                  title="Escalation Risk Distribution (Dynamic)")
    colB.plotly_chart(fig2, use_container_width=True)

    fig3 = px.scatter(df, x="Sentiment", y="Fairness_Index",
                      color="Type" if "Type" in df.columns else None,
                      title="Sentiment vs Fairness Index")
    st.plotly_chart(fig3, use_container_width=True)

    dims = ["Empathy", "Ownership", "Blame", "Timeline", "Framing"]

    fig4 = px.box(df, y=dims,
                  title="Behavioural Dimension Distribution")
    st.plotly_chart(fig4, use_container_width=True)

    # =========================
    # HIGH RISK TABLE
    # =========================
    st.markdown("## ⚠ Top High-Risk Responses")
    st.dataframe(df.sort_values("Fairness_Index").head(5))

    # Download button
    st.download_button(
        label="⬇ Download Scored Dataset",
        data=df.to_csv(index=False),
        file_name="scored_airline_responses.csv",
        mime="text/csv"
    )

# =========================
# LIVE SCORING
# =========================

st.markdown("---")
st.markdown("## 📝 Live Response Scoring")

user_input = st.text_area("Enter an airline complaint response:")

if st.button("Score Response"):

    if user_input.strip() != "":
        result = score_response(user_input)

        col1, col2 = st.columns(2)

        col1.write(f"**Empathy:** {result[0]}")
        col1.write(f"**Ownership:** {result[1]}")
        col1.write(f"**Blame:** {result[2]}")
        col1.write(f"**Timeline:** {result[3]}")
        col1.write(f"**Framing:** {result[4]}")

        col2.write(f"**Sentiment:** {round(result[5], 2)}")
        col2.write(f"**Fairness Index:** {round(result[6], 2)}")

        # Gauge Chart
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result[6],
            title={'text': "Fairness Index"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "lightgreen"},
                'steps': [
                    {'range': [0, 40], 'color': "red"},
                    {'range': [40, 70], 'color': "orange"},
                    {'range': [70, 100], 'color': "green"},
                ],
            }
        ))

        st.plotly_chart(gauge, use_container_width=True)

        # Risk Progress Bar
        if result[7] == "High":
            st.error("Escalation Risk: HIGH")
            st.progress(20)
        elif result[7] == "Medium":
            st.warning("Escalation Risk: MEDIUM")
            st.progress(60)
        else:
            st.success("Escalation Risk: LOW")
            st.progress(90)

        # Radar Chart
        radar = go.Figure()
        radar.add_trace(go.Scatterpolar(
            r=[result[0], result[1], result[3], result[4], 20-result[2]],
            theta=["Empathy","Ownership","Timeline","Framing","Low Blame"],
            fill='toself'
        ))
        radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0,20])),
            title="Behavioural Fairness Profile"
        )
        st.plotly_chart(radar, use_container_width=True)

        # AI Suggestions
        suggestions = []

        if result[0] < 10:
            suggestions.append("Strengthen emotional acknowledgment.")
        if result[1] < 10:
            suggestions.append("Include clear ownership statement.")
        if result[2] > 10:
            suggestions.append("Reduce blame-heavy language.")
        if result[3] < 10:
            suggestions.append("Add specific timeline or next steps.")
        if result[4] < 10:
            suggestions.append("Frame compensation as restoration, not goodwill.")

        if suggestions:
            st.markdown("### 💡 AI Improvement Suggestions")
            for s in suggestions:
                st.write("-", s)

    else:
        st.warning("Please enter a response.")
        

# =========================
# COMPARATIVE SIMULATION
# =========================

st.markdown("---")
st.markdown("## 🔄 Comparative Response Simulation")

colA, colB = st.columns(2)

policy_text = colA.text_area("Policy-Style Response")
behavioral_text = colB.text_area("Behavioural-Style Response")

if st.button("Compare Responses"):

    if policy_text and behavioral_text:
        policy_score = score_response(policy_text)
        behavioral_score = score_response(behavioral_text)

        comparison_df = pd.DataFrame({
            "Metric": ["Fairness Index"],
            "Policy Response": [policy_score[6]],
            "Behavioural Response": [behavioral_score[6]]
        })

        fig_compare = px.bar(
            comparison_df,
            x="Metric",
            y=["Policy Response", "Behavioural Response"],
            barmode="group",
            title="Fairness Comparison"
        )

        st.plotly_chart(fig_compare, use_container_width=True)

        if behavioral_score[6] > policy_score[6]:
            st.success("Behavioural response demonstrates higher fairness performance.")
        else:
            st.warning("Behavioural response does not significantly outperform policy response.")