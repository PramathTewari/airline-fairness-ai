import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def create_dashboard(df):

    sns.set(style="whitegrid")

    # 1. Average Fairness by Type
    plt.figure()
    sns.barplot(x="Type", y="Fairness_Index", data=df)
    plt.title("Average Fairness Score by Response Type")
    plt.savefig("dashboard_1_avg_fairness.png")

    # 2. Fairness Distribution
    plt.figure()
    sns.histplot(df["Fairness_Index"], bins=5)
    plt.title("Fairness Score Distribution")
    plt.savefig("dashboard_2_distribution.png")

    # 3. Escalation Risk Pie
    plt.figure()
    df["Escalation_Risk"].value_counts().plot.pie(autopct='%1.1f%%')
    plt.title("Escalation Risk Breakdown")
    plt.ylabel("")
    plt.savefig("dashboard_3_risk.png")

    # 4. Dimension Comparison
    dims = ["Empathy","Ownership","Blame","Timeline","Framing"]
    df.groupby("Type")[dims].mean().plot(kind="bar")
    plt.title("Behavioural Dimension Comparison")
    plt.savefig("dashboard_4_dimensions.png")

    # 5. Correlation Heatmap
    plt.figure()
    sns.heatmap(df[dims + ["Fairness_Index"]].corr(), annot=True)
    plt.title("Correlation Heatmap")
    plt.savefig("dashboard_5_correlation.png")

    # 6. Sentiment vs Fairness
    plt.figure()
    sns.scatterplot(x="Sentiment", y="Fairness_Index", hue="Type", data=df)
    plt.title("Sentiment vs Fairness Index")
    plt.savefig("dashboard_6_sentiment.png")