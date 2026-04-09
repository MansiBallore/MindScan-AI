import streamlit as st
import requests
import json
import re
from datetime import datetime

# Page config (MUST be first Streamlit call)
st.set_page_config(
    page_title="MindScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Config
API_URL = "http://localhost:5000"   # Change to deployed URL in production

LABEL_COLORS = {
    "Normal":               {"color": "#3B6D11", "bg": "#EAF3DE", "bar": "#639922", "emoji": "✅"},
    "Depression":           {"color": "#185FA5", "bg": "#E6F1FB", "bar": "#378ADD", "emoji": "💙"},
    "Suicidal":             {"color": "#A32D2D", "bg": "#FCEBEB", "bar": "#E24B4A", "emoji": "🆘"},
    "Anxiety":              {"color": "#854F0B", "bg": "#FAEEDA", "bar": "#EF9F27", "emoji": "😰"},
    "Bipolar":              {"color": "#3C3489", "bg": "#EEEDFE", "bar": "#7F77DD", "emoji": "🔄"},
    "Stress":               {"color": "#993556", "bg": "#FBEAF0", "bar": "#D4537E", "emoji": "😤"},
    "Personality disorder": {"color": "#0F6E56", "bg": "#E1F5EE", "bar": "#1D9E75", "emoji": "🌀"},
}

# Custom CSS 
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.main { background-color: #f5f7f2; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: white;
    border-right: 1px solid #f0f0f0;
}
[data-testid="stSidebar"] .block-container { padding-top: 1rem; }

/* Result cards */
.result-card {
    border-radius: 14px;
    padding: 1.4rem;
    margin: 1rem 0;
    border: 1.5px solid rgba(0,0,0,0.07);
}
.label-big {
    font-size: 2rem;
    font-weight: 700;
    margin: 4px 0;
}
.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 99px;
    font-size: 13px;
    font-weight: 600;
    margin: 2px 4px 2px 0;
}
.advice-box {
    background: #f9f9f9;
    border-left: 4px solid #1D9E75;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 14px;
    color: #444;
    line-height: 1.7;
    margin: 12px 0;
}
.crisis-box {
    background: #FCEBEB;
    border-radius: 10px;
    padding: 14px 16px;
    margin: 10px 0;
}
.hist-item {
    background: white;
    border: 1.5px solid #f0f0f0;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 10px;
}
.stat-card {
    background: #f8f9f6;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}
.stat-val { font-size: 2rem; font-weight: 700; color: #1a1a1a; }
.stat-lbl { font-size: 13px; color: #888; margin-top: 4px; }

/* Auth form */
.auth-card {
    background: white;
    border-radius: 18px;
    padding: 2rem;
    box-shadow: 0 8px 40px rgba(0,0,0,0.09);
    max-width: 420px;
    margin: 2rem auto;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* Button styling */
.stButton > button {
    background: #1D9E75;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.5rem 1.5rem;
    font-weight: 600;
    font-family: 'DM Sans', sans-serif;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.88; background: #1D9E75; color: white; }
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    border-radius: 10px;
    border: 1.5px solid #e0e0e0;
    font-family: 'DM Sans', sans-serif;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #1D9E75;
    box-shadow: 0 0 0 2px rgba(29,158,117,0.15);
}
</style>
""", unsafe_allow_html=True)


#Session state init
for key, default in [
    ("token", None), ("user", None), ("page", "analyze"),
    ("history", []), ("last_result", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


#API helpers

def api(method: str, path: str, data: dict = None, auth: bool = True) -> tuple[dict | None, str | None]:
    """Call the Flask API. Returns (data, error_message)."""
    headers = {"Content-Type": "application/json"}
    if auth and st.session_state.token:
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    try:
        resp = getattr(requests, method)(
            f"{API_URL}{path}",
            json=data,
            headers=headers,
            timeout=10,
        )
        result = resp.json()
        if resp.status_code >= 400:
            return None, result.get("error", "Request failed")
        return result, None
    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to backend. Make sure the Flask server is running."
    except Exception as e:
        return None, str(e)


def load_history():
    data, err = api("get", "/api/history")
    if data is not None:
        st.session_state.history = data


# Auth pages 
def page_auth():
    st.markdown("""
    <div style="text-align:center;margin-bottom:1.5rem;">
        <div style="font-size:3rem">🧠</div>
        <h1 style="font-size:2rem;font-weight:700;margin:0;color:#1a1a1a;">MindScan AI</h1>
        <p style="color:#888;font-size:15px;margin-top:6px;">Mental health text analysis platform</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        tab_login, tab_reg = st.tabs(["🔑 Sign in", "✏️ Create account"])

        with tab_login:
            with st.form("login_form"):
                email    = st.text_input("Email", placeholder="you@example.com")
                password = st.text_input("Password", type="password", placeholder="••••••••")
                submitted = st.form_submit_button("Sign in", use_container_width=True)
                if submitted:
                    if not email or not password:
                        st.error("Please fill in all fields.")
                    else:
                        data, err = api("post", "/api/login", {"email": email, "password": password}, auth=False)
                        if err:
                            st.error(err)
                        else:
                            st.session_state.token = data["token"]
                            st.session_state.user  = data["user"]
                            load_history()
                            st.success("Welcome back! 👋")
                            st.rerun()

        with tab_reg:
            with st.form("register_form"):
                name     = st.text_input("Full name", placeholder="Your name")
                email    = st.text_input("Email", placeholder="you@example.com", key="reg_email")
                password = st.text_input("Password", type="password", placeholder="Min 6 characters", key="reg_pass")
                submitted = st.form_submit_button("Create account", use_container_width=True)
                if submitted:
                    if not name or not email or not password:
                        st.error("Please fill in all fields.")
                    elif len(password) < 6:
                        st.error("Password must be at least 6 characters.")
                    else:
                        data, err = api("post", "/api/register", {"name": name, "email": email, "password": password}, auth=False)
                        if err:
                            st.error(err)
                        else:
                            st.session_state.token = data["token"]
                            st.session_state.user  = data["user"]
                            st.session_state.history = []
                            st.success("Account created! Welcome 🎉")
                            st.rerun()

        st.markdown("""
        <p style="text-align:center;font-size:12px;color:#aaa;margin-top:12px;">
        ⚠️ For research purposes only — not a medical diagnostic tool.
        </p>
        """, unsafe_allow_html=True)


# Sidebar 

def render_sidebar():
    user = st.session_state.user
    with st.sidebar:
        st.markdown(f"""
        <div style="padding:0 0.5rem 1rem;">
            <div style="width:44px;height:44px;border-radius:50%;background:#1D9E75;
                        display:flex;align-items:center;justify-content:center;
                        color:white;font-size:18px;font-weight:700;margin-bottom:10px;">
                {user['name'][0].upper()}
            </div>
            <div style="font-size:14px;font-weight:600;color:#1a1a1a;">{user['name']}</div>
            <div style="font-size:12px;color:#aaa;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{user['email']}</div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        pages = [
            ("🔍", "Analyze",   "analyze"),
            ("🕐", "History",   "history"),
            ("📊", "Dashboard", "dashboard"),
            ("ℹ️",  "About",     "about"),
        ]
        for icon, label, key in pages:
            if st.button(f"{icon}  {label}", key=f"nav_{key}",
                         use_container_width=True,
                         type="primary" if st.session_state.page == key else "secondary"):
                st.session_state.page = key
                st.rerun()

        st.divider()
        if st.button("🚪  Sign out", use_container_width=True, type="secondary"):
            for k in ["token", "user", "history", "last_result"]:
                st.session_state[k] = None if k != "history" else []
            st.session_state.page = "analyze"
            st.rerun()


#Analyze page
def page_analyze():
    st.markdown("## 🔍 Analyze text")
    st.markdown("Enter any text to classify its mental health context using NLP + ML.")

    EXAMPLES = [
        "I feel so empty and numb, like nothing matters anymore and I can't even get out of bed",
        "I'm so stressed about my exams, haven't slept in days and keep overthinking everything",
        "Feeling really good today! Had a productive morning and caught up with old friends.",
        "I don't see any reason to go on. Everyone would be better off without me.",
        "My mood keeps swinging wildly — yesterday I felt on top of the world, today I feel worthless",
    ]

    with st.expander("📝 Try an example"):
        for i, ex in enumerate(EXAMPLES):
            if st.button(f"{ex[:60]}…", key=f"ex_{i}", use_container_width=True):
                st.session_state["example_text"] = ex

    default_text = st.session_state.pop("example_text", "")
    text = st.text_area(
        "Your text",
        value=default_text,
        height=130,
        placeholder="Type or paste text here — journal entry, social media post, message...",
        label_visibility="collapsed",
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        analyze_clicked = st.button("Analyze →", type="primary", use_container_width=True)
    with col2:
        if st.button("Clear", use_container_width=False):
            st.session_state.last_result = None
            st.rerun()

    if analyze_clicked:
        if not text or len(text.strip()) < 3:
            st.warning("Please enter at least a few words to analyze.")
        else:
            with st.spinner("Analyzing text..."):
                data, err = api("post", "/api/predict", {"text": text})
            if err:
                st.error(f"Error: {err}")
            else:
                st.session_state.last_result = data
                load_history()

    # Result 
    result = st.session_state.last_result
    if result:
        label = result["label"]
        cfg   = LABEL_COLORS.get(label, LABEL_COLORS["Normal"])

        st.markdown(f"""
        <div class="result-card" style="background:{cfg['bg']};">
            <div style="font-size:12px;color:{cfg['color']};text-transform:uppercase;letter-spacing:.08em;font-weight:700;">
                Classification result
            </div>
            <div class="label-big" style="color:{cfg['color']};">
                {cfg['emoji']} {label}
            </div>
            <span class="badge" style="background:rgba(255,255,255,.7);color:{cfg['color']};">
                Confidence: {result['confidence']}%
            </span>
        </div>
        """, unsafe_allow_html=True)

        # Score bars
        st.markdown("**Score distribution across all classes**")
        scores = result.get("scores", {})
        for lbl, score in scores.items():
            c = LABEL_COLORS.get(lbl, LABEL_COLORS["Normal"])
            col_lbl, col_bar, col_pct = st.columns([2.5, 6, 1])
            with col_lbl:
                st.markdown(f"<span style='font-size:13px;color:#555;'>{lbl}</span>", unsafe_allow_html=True)
            with col_bar:
                st.progress(int(score))
            with col_pct:
                st.markdown(f"<span style='font-size:13px;font-weight:600;'>{score:.1f}%</span>", unsafe_allow_html=True)

        st.markdown(f'<div class="advice-box">{result["advice"]}</div>', unsafe_allow_html=True)

        resources = result.get("resources", [])
        if resources:
            st.markdown("""
            <div class="crisis-box">
                <strong style="color:#A32D2D;font-size:14px;">⚠️ Crisis resources</strong>
            """, unsafe_allow_html=True)
            for r in resources:
                st.markdown(f'<div style="color:#A32D2D;font-size:13px;margin-top:4px;">📞 {r}</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)


# History page 

def page_history():
    st.markdown("## 🕐 Analysis history")
    load_history()
    history = st.session_state.history

    if not history:
        st.info("No analyses yet. Head to the Analyze page to get started!")
        return

    st.markdown(f"**{len(history)} total analyses**")
    st.markdown("---")

    for entry in history:
        cfg   = LABEL_COLORS.get(entry["label"], LABEL_COLORS["Normal"])
        ts    = entry.get("timestamp", "")
        try:
            ts = datetime.fromisoformat(ts).strftime("%d %b %Y, %H:%M")
        except Exception:
            pass

        with st.container():
            col1, col2 = st.columns([10, 1])
            with col1:
                st.markdown(f"""
                <div class="hist-item">
                    <div style="font-size:13px;color:#333;line-height:1.5;margin-bottom:8px;">
                        {entry.get('text_preview', entry.get('text','')[:120])}
                    </div>
                    <span class="badge" style="background:{cfg['bg']};color:{cfg['color']};">
                        {cfg['emoji']} {entry['label']}
                    </span>
                    <span style="font-size:12px;color:#aaa;margin-left:8px;">
                        {entry['confidence']}% confidence · {ts}
                    </span>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                if st.button("✕", key=f"del_{entry['id']}", help="Delete"):
                    api("delete", f"/api/history/{entry['id']}")
                    load_history()
                    st.rerun()


#Dashboard page 

def page_dashboard():
    st.markdown("## 📊 Dashboard")
    data, err = api("get", "/api/history/stats")

    if err:
        st.error(f"Could not load stats: {err}")
        return

    total     = data.get("total", 0)
    dist      = data.get("distribution", {})
    avg_conf  = data.get("avg_confidence", 0)
    most_com  = data.get("most_common", "—")

    # Stat cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="stat-val">{total}</div><div class="stat-lbl">Total analyses</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-val" style="font-size:1.4rem;">{most_com}</div><div class="stat-lbl">Most common result</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-val">{avg_conf}%</div><div class="stat-lbl">Avg confidence</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    if not dist:
        st.info("Run some analyses to see your distribution chart here.")
        return

    st.markdown("**Result distribution**")
    max_count = max(dist.values())
    for label, count in sorted(dist.items(), key=lambda x: -x[1]):
        cfg = LABEL_COLORS.get(label, LABEL_COLORS["Normal"])
        col_lbl, col_bar, col_cnt = st.columns([2.5, 6, 1])
        with col_lbl:
            st.markdown(f"<span style='font-size:13px;color:#555;'>{cfg['emoji']} {label}</span>", unsafe_allow_html=True)
        with col_bar:
            st.progress(int(count / max_count * 100))
        with col_cnt:
            st.markdown(f"<span style='font-size:13px;color:#888;'>{count}</span>", unsafe_allow_html=True)

    # Pie chart using streamlit native
    st.markdown("---")
    st.markdown("**Breakdown**")
    import pandas as pd
    df_chart = pd.DataFrame(list(dist.items()), columns=["Label", "Count"])
    st.bar_chart(df_chart.set_index("Label"))


# About page 

def page_about():
    st.markdown("## ℹ️ About MindScan AI")
    st.markdown("---")
st.subheader("👥 Registered Users Database")

if st.button("View Users Database"):
    response = requests.get(f"{API_URL}/api/debug/users")

    if response.status_code == 200 and response.text:
        data = response.json()

        import pandas as pd
        df = pd.DataFrame(data)

        if not df.empty:
            df = df[["name", "email", "created_at"]]
            df.columns = ["Name", "Email", "Created At"]

            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No registered users found.")
    else:
        st.error("Could not fetch users from backend.")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### 🤖 Algorithm
        **TF-IDF + Logistic Regression**
        - 60,000 features (unigrams + bigrams)
        - Sublinear TF scaling
        - Class-weight balancing
        - **~77% accuracy** on 53k samples

        ### 📊 Dataset
        - 53,044 labeled text samples
        - 7 mental health categories
        - 80/20 stratified train/test split

        ### 🧪 Models Benchmarked
        | Model | Accuracy |
        |-------|----------|
        | ✅ Logistic Regression | **77.15%** |
        | Linear SVC | 76.20% |
        | Naive Bayes | 70.30% |
        """)

    with col2:
        st.markdown("""
        ### 🔬 NLP Pipeline
        1. Lowercase + URL removal
        2. Contraction expansion (`can't` → `cannot`)
        3. Negation handling (`not happy` → `not_happy`)
        4. Repeated char fix (`soooo` → `soo`)
        5. Domain lexicon injection (`__depression_signal__`)
        6. TF-IDF vectorization

        ### 🏷️ Classes Detected
        """)
        for label, cfg in LABEL_COLORS.items():
            st.markdown(
                f'<span class="badge" style="background:{cfg["bg"]};color:{cfg["color"]};">'
                f'{cfg["emoji"]} {label}</span>',
                unsafe_allow_html=True
            )

    st.divider()
    st.error("""
    **⚠️ Disclaimer**
    This tool is for **research and educational purposes only**.
    It is NOT a medical diagnostic tool. Results must not be used as a substitute
    for professional mental health evaluation. If you or someone you know is in crisis,
    please contact a qualified mental health professional immediately.
    """)


# Main router 

def main():
    if not st.session_state.token or not st.session_state.user:
        page_auth()
        return

    render_sidebar()

    page = st.session_state.page
    if page == "analyze":
        page_analyze()
    elif page == "history":
        page_history()
    elif page == "dashboard":
        page_dashboard()
    elif page == "about":
        page_about()


if __name__ == "__main__":
    main()
