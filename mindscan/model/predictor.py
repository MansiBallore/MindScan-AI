import re
import pickle
import os
import numpy as np

#  Paths 
_BASE = os.path.dirname(__file__)
_MODEL_DIR = os.path.join(_BASE, "saved_models")

#  NLP Lexicons 
NEGATION_WORDS = {
    "not","no","never","none","nothing","nobody","nowhere",
    "cannot","can't","won't","don't","doesn't","didn't",
    "isn't","aren't","wasn't","weren't","haven't","hasn't"
}
DEPRESSION_MARKERS  = {"hopeless","worthless","empty","numb","hollow","meaningless","exhausted","drained","lifeless","trapped","alone","burden","crying","dark","despair","void","miserable"}
ANXIETY_MARKERS     = {"worried","nervous","panic","fear","dread","apprehensive","tense","restless","overthinking","spiral","racing","shaking","catastrophe","worst"}
SUICIDAL_MARKERS    = {"kill","die","death","suicide","goodbye","overdose","disappear","no point","end it","giving up","can't go on","last time"}
STRESS_MARKERS      = {"overwhelmed","pressure","deadline","burnout","overloaded","juggling","barely","coping","struggling","hectic","swamped"}
BIPOLAR_MARKERS     = {"euphoric","invincible","grandiose","manic","crash","extreme","highs","lows","impulsive","reckless"}

LABEL_META = {
    "Normal": {
        "emoji": "✅", "color": "#3B6D11", "bg": "#EAF3DE",
        "advice": "No significant mental health indicators detected. The text reflects balanced emotional expression.",
        "resources": []
    },
    "Depression": {
        "emoji": "💙", "color": "#185FA5", "bg": "#E6F1FB",
        "advice": "The text contains markers associated with depressive states — low energy, hopelessness, or withdrawal themes. Consider reaching out to a counselor.",
        "resources": ["iCall (India): 9152987821", "Vandrevala Foundation: 1860-2662-345"]
    },
    "Suicidal": {
        "emoji": "🆘", "color": "#A32D2D", "bg": "#FCEBEB",
        "advice": "⚠️ The text may contain indicators of suicidal ideation. Please seek immediate professional support.",
        "resources": ["iCall (India): 9152987821", "Vandrevala Foundation: 1860-2662-345", "988 Lifeline (US): 988", "findahelpline.com"]
    },
    "Anxiety": {
        "emoji": "😰", "color": "#854F0B", "bg": "#FAEEDA",
        "advice": "The text reflects anxious thought patterns. Breathing exercises, mindfulness, or professional counseling can help.",
        "resources": ["iCall (India): 9152987821"]
    },
    "Bipolar": {
        "emoji": "🔄", "color": "#3C3489", "bg": "#EEEDFE",
        "advice": "The text may reflect mood instability patterns. A clinical evaluation by a psychiatrist is recommended.",
        "resources": ["iCall (India): 9152987821", "NIMHANS Helpline: 080-46110007"]
    },
    "Stress": {
        "emoji": "😤", "color": "#993556", "bg": "#FBEAF0",
        "advice": "The text shows elevated stress markers — pressure, overwhelm, or coping difficulties. Stress management strategies can help.",
        "resources": ["iCall (India): 9152987821"]
    },
    "Personality disorder": {
        "emoji": "🌀", "color": "#0F6E56", "bg": "#E1F5EE",
        "advice": "The text contains patterns associated with personality-related difficulties. Professional psychological assessment is recommended.",
        "resources": ["iCall (India): 9152987821", "NIMHANS Helpline: 080-46110007"]
    },
}


#Preprocessing

def _expand_contractions(text: str) -> str:
    m = {
        "i'm":"i am","i've":"i have","i'll":"i will","i'd":"i would",
        "you're":"you are","you've":"you have","he's":"he is","she's":"she is",
        "it's":"it is","we're":"we are","they're":"they are",
        "can't":"cannot","won't":"will not","don't":"do not",
        "doesn't":"does not","didn't":"did not","isn't":"is not",
        "aren't":"are not","wasn't":"was not","weren't":"were not",
        "couldn't":"could not","wouldn't":"would not","shouldn't":"should not",
    }
    for k, v in m.items():
        text = text.replace(k, v)
    return text


def _handle_negations(text: str) -> str:
    words = text.split()
    result = []
    negate = False
    for w in words:
        if w in NEGATION_WORDS:
            negate = True
            result.append(w)
        elif negate and re.match(r"^[a-z]+$", w):
            result.append(f"not_{w}")
            negate = False
        else:
            result.append(w)
            negate = False
    return " ".join(result)


def preprocess(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|@\S+|#\S+", " ", text)
    text = _expand_contractions(text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^a-z\s_]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _handle_negations(text)
    tokens = set(text.split())
    extras = []
    if tokens & DEPRESSION_MARKERS:  extras.append("__depression_signal__")
    if tokens & ANXIETY_MARKERS:     extras.append("__anxiety_signal__")
    if tokens & SUICIDAL_MARKERS:    extras.append("__suicidal_signal__")
    if tokens & STRESS_MARKERS:      extras.append("__stress_signal__")
    if tokens & BIPOLAR_MARKERS:     extras.append("__bipolar_signal__")
    return (text + " " + " ".join(extras)).strip()


#Model loader (singleton)

_model = None
_vectorizer = None
_metadata = None


def load_model():
    global _model, _vectorizer, _metadata
    if _model is None:
        with open(f"{_MODEL_DIR}/model.pkl", "rb") as f:
            _model = pickle.load(f)
        with open(f"{_MODEL_DIR}/vectorizer.pkl", "rb") as f:
            _vectorizer = pickle.load(f)
        with open(f"{_MODEL_DIR}/metadata.pkl", "rb") as f:
            _metadata = pickle.load(f)
    return _model, _vectorizer, _metadata


#Inference

def predict(text: str) -> dict:
    model, vectorizer, metadata = load_model()
    processed = preprocess(text)
    tfidf = vectorizer.transform([processed])
    label = model.predict(tfidf)[0]
    proba = model.predict_proba(tfidf)[0]
    scores = {
        str(l): round(float(p) * 100, 1)
        for l, p in zip(model.classes_, proba)
    }
    scores_sorted = dict(sorted(scores.items(), key=lambda x: -x[1]))
    meta = LABEL_META.get(label, LABEL_META["Normal"])
    return {
        "label":      label,
        "confidence": round(float(max(proba)) * 100, 1),
        "scores":     scores_sorted,
        "advice":     meta["advice"],
        "resources":  meta["resources"],
        "emoji":      meta["emoji"],
        "color":      meta["color"],
        "bg":         meta["bg"],
    }
