import pandas as pd
from textblob import TextBlob
import numpy as np

# Keyword Dictionaries
EMPATHY_WORDS = ["understand", "inconvenience", "frustrating", "appreciate", "regret", "disruptive", "apologize"]
OWNERSHIP_WORDS = ["we take responsibility", "we acknowledge", "we recognize", "we apologize", "we are accountable"]
BLAME_WORDS = ["due to weather", "beyond our control", "operational constraints", "air traffic", "as per policy"]
TIMELINE_WORDS = ["by", "on", "will reflect", "March", "date"]
RESTORATION_WORDS = ["offset", "restore", "make up", "priority", "voucher"]

def count_keywords(text, keywords):
    text = text.lower()
    return sum(1 for word in keywords if word in text)

def score_response(text):
    empathy = count_keywords(text, EMPATHY_WORDS)
    ownership = count_keywords(text, OWNERSHIP_WORDS)
    blame = count_keywords(text, BLAME_WORDS)
    timeline = count_keywords(text, TIMELINE_WORDS)
    framing = count_keywords(text, RESTORATION_WORDS)

    sentiment = TextBlob(text).sentiment.polarity

    # Normalize scores
    empathy_score = min(empathy * 4, 20)
    ownership_score = min(ownership * 5, 20)
    blame_score = min(blame * 4, 20)
    timeline_score = min(timeline * 5, 20)
    framing_score = min(framing * 5, 20)

    fairness_index = (
        0.25 * empathy_score +
        0.25 * ownership_score +
        0.15 * timeline_score +
        0.15 * framing_score +
        0.20 * (20 - blame_score)
    )

    if fairness_index > 70:
        risk = "Low"
    elif fairness_index > 40:
        risk = "Medium"
    else:
        risk = "High"

    return empathy_score, ownership_score, blame_score, timeline_score, framing_score, sentiment, fairness_index, risk

def process_data(input_path, output_path):
    df = pd.read_csv(input_path)

    results = df["Response_Text"].apply(score_response)
    df[["Empathy","Ownership","Blame","Timeline","Framing","Sentiment","Fairness_Index","Escalation_Risk"]] = pd.DataFrame(results.tolist(), index=df.index)

    df.to_csv(output_path, index=False)
    return df