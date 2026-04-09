import pandas as pd
import numpy as np
import re
import os
import time
import pickle
import warnings
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")

#Config
DATA_PATH    = "data/Combined_Data.csv"
MODEL_DIR    = "model/saved_models"
RANDOM_SEED  = 42
TEST_SIZE    = 0.20
MAX_FEATURES = 60000
NGRAM_RANGE  = (1, 2)

LABELS = ["Normal","Depression","Suicidal","Anxiety","Bipolar","Stress","Personality disorder"]
os.makedirs(MODEL_DIR, exist_ok=True)

#NLP lexicons
NEGATION_WORDS     = {"not","no","never","none","nothing","nobody","nowhere","cannot","can't","won't","don't","doesn't","didn't","isn't","aren't","wasn't","weren't"}
DEPRESSION_MARKERS = {"hopeless","worthless","empty","numb","hollow","meaningless","exhausted","drained","lifeless","trapped","alone","burden","crying","dark","despair","void","miserable"}
ANXIETY_MARKERS    = {"worried","nervous","panic","fear","dread","apprehensive","tense","restless","overthinking","spiral","racing","shaking","catastrophe"}
SUICIDAL_MARKERS   = {"kill","die","death","suicide","goodbye","overdose","disappear","no point","end it","giving up","can't go on"}
STRESS_MARKERS     = {"overwhelmed","pressure","deadline","burnout","overloaded","juggling","barely","coping","struggling","hectic","swamped"}
BIPOLAR_MARKERS    = {"euphoric","invincible","grandiose","manic","crash","extreme","highs","lows","impulsive","reckless"}

# Preprocessing
def expand_contractions(t):
    m={"i'm":"i am","i've":"i have","i'll":"i will","i'd":"i would","you're":"you are","can't":"cannot","won't":"will not","don't":"do not","doesn't":"does not","didn't":"did not","isn't":"is not","aren't":"are not","wasn't":"was not","couldn't":"could not","wouldn't":"would not","shouldn't":"should not"}
    for k,v in m.items(): t=t.replace(k,v)
    return t

def handle_negations(text):
    words=text.split(); result=[]; negate=False
    for w in words:
        if w in NEGATION_WORDS: negate=True; result.append(w)
        elif negate and re.match(r"^[a-z]+$",w): result.append(f"not_{w}"); negate=False
        else: result.append(w); negate=False
    return " ".join(result)

def preprocess(text):
    text=str(text).lower()
    text=re.sub(r"http\S+|www\S+|@\S+|#\S+"," ",text)
    text=expand_contractions(text)
    text=re.sub(r"(.)\1{2,}",r"\1\1",text)
    text=re.sub(r"[^a-z\s_]"," ",text)
    text=re.sub(r"\s+"," ",text).strip()
    text=handle_negations(text)
    tokens=set(text.split())
    extras=[]
    if tokens&DEPRESSION_MARKERS: extras.append("__depression_signal__")
    if tokens&ANXIETY_MARKERS:    extras.append("__anxiety_signal__")
    if tokens&SUICIDAL_MARKERS:   extras.append("__suicidal_signal__")
    if tokens&STRESS_MARKERS:     extras.append("__stress_signal__")
    if tokens&BIPOLAR_MARKERS:    extras.append("__bipolar_signal__")
    return (text+" "+" ".join(extras)).strip()

# Main
def main():
    print("="*60)
    print("  MindScan AI — Model Training")
    print("="*60)

    print("\n📂 Loading data...")
    df = pd.read_csv(DATA_PATH, encoding="latin1")
    df.dropna(subset=["text","label"], inplace=True)
    df = df[df["label"].isin(LABELS)].copy()
    df["text"] = df["text"].astype(str)
    print(f"   {len(df):,} samples | {df['label'].nunique()} classes")
    print(df["label"].value_counts().to_string())

    print("\n⚙️  Preprocessing...")
    t0 = time.time()
    df["processed"] = df["text"].apply(preprocess)
    print(f"   Done in {time.time()-t0:.1f}s")

    X_train,X_test,y_train,y_test = train_test_split(
        df["processed"], df["label"], test_size=TEST_SIZE,
        random_state=RANDOM_SEED, stratify=df["label"]
    )
    print(f"\n📊 Train: {len(X_train):,} | Test: {len(X_test):,}")

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes, weights))

    print("\n🔢 Building TF-IDF features...")
    vec = TfidfVectorizer(
        max_features=MAX_FEATURES, ngram_range=NGRAM_RANGE,
        sublinear_tf=True, stop_words="english", min_df=2, max_df=0.95,
        token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z_]+\b",
    )
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)
    print(f"   Matrix: {Xtr.shape}")

    print("\n🏋️  Training models...\n")
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=5, solver="lbfgs", class_weight=class_weights, random_state=RANDOM_SEED),
        "Linear SVC":          CalibratedClassifierCV(LinearSVC(max_iter=2000, C=1.0, random_state=RANDOM_SEED), cv=3),
        "Naive Bayes":         MultinomialNB(alpha=0.1),
    }
    results = {}
    for name, model in candidates.items():
        t = time.time()
        model.fit(Xtr, y_train)
        acc = accuracy_score(y_test, model.predict(Xte))
        results[name] = (model, acc)
        marker = "✅" if acc == max(r[1] for r in results.values()) else "  "
        print(f"  {marker} {name:<30} acc={acc:.4f}  ({time.time()-t:.1f}s)")

    best_name = max(results, key=lambda k: results[k][1])
    best_model, best_acc = results[best_name]
    print(f"\n🏆 Best: {best_name} ({best_acc:.4f})\n")

    print(classification_report(y_test, best_model.predict(Xte), target_names=LABELS))

    print("📈 5-Fold Cross Validation...")
    cv = LogisticRegression(max_iter=1000, C=5, solver="lbfgs", class_weight=class_weights, random_state=RANDOM_SEED)
    scores = cross_val_score(cv, Xtr, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED), scoring="accuracy", n_jobs=-1)
    print(f"   CV: {scores.mean():.4f} ± {scores.std():.4f}")

    print(f"\n💾 Saving to {MODEL_DIR}/")
    final = LogisticRegression(max_iter=1000, C=5, solver="lbfgs", class_weight=class_weights, random_state=RANDOM_SEED)
    final.fit(Xtr, y_train)
    with open(f"{MODEL_DIR}/model.pkl","wb") as f: pickle.dump(final,f)
    with open(f"{MODEL_DIR}/vectorizer.pkl","wb") as f: pickle.dump(vec,f)
    meta = {"labels":list(final.classes_),"accuracy":float(best_acc),"train_size":len(X_train),"test_size":len(X_test),"features":MAX_FEATURES,"ngram_range":NGRAM_RANGE}
    with open(f"{MODEL_DIR}/metadata.pkl","wb") as f: pickle.dump(meta,f)
    print("   ✅ model.pkl  vectorizer.pkl  metadata.pkl\n")
    print("✅ Training complete!")

if __name__ == "__main__":
    main()
