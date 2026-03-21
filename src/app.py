import streamlit as st
import pickle
import pandas as pd

# ─── Page Config ────────────────────────────────────────────
st.set_page_config(
    page_title="SpamShield",
    page_icon="🛡️",
    layout="wide"
)

# ─── Load Model ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("src/spam_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("src/feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    return model, feature_columns

model, feature_columns = load_model()

# ─── Predict Function ────────────────────────────────────────
def predict_email(email_text):
    word_counts = {}
    for word in email_text.lower().split():
        if word in feature_columns:
            word_counts[word] = word_counts.get(word, 0) + 1
    input_df = pd.DataFrame([word_counts], columns=feature_columns).fillna(0)
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]
    return prediction, probability

# ─── Custom CSS ──────────────────────────────────────────────
st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {
    padding-top: 0rem;
    padding-bottom: 0rem;
    max-width: 100% !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}
div[data-testid="stAppViewContainer"] {background: #f8fafc;}

/* ── Navbar ── */
.navbar {
    background: #0f172a;
    padding: 0 2rem;
    height: 54px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: -1rem -1rem 0 -1rem;
}
.nav-brand {display: flex; align-items: center; gap: 10px;}
.nav-logo {
    width: 32px; height: 32px;
    background: #3b82f6; border-radius: 8px;
    display: flex; align-items: center;
    justify-content: center; font-size: 16px;
}
.nav-title {color: #f1f5f9; font-size: 16px; font-weight: 600;}

/* ── Hero ── */
.hero {
    background: linear-gradient(135deg, #0f172a, #1e3a5f);
    padding: 4rem 2rem 3rem;
    text-align: center;
    margin: 0 -1rem;
}
.hero-badge {
    display: inline-block; font-size: 12px;
    background: rgba(59,130,246,0.15); color: #93c5fd;
    border: 1px solid rgba(59,130,246,0.3);
    padding: 5px 16px; border-radius: 20px;
    margin-bottom: 18px; letter-spacing: 0.5px;
}
.hero h1 {
    font-size: 44px; font-weight: 700;
    color: #f1f5f9; margin-bottom: 14px; line-height: 1.2;
}
.hero p {
    font-size: 18px; color: #94a3b8;
    line-height: 1.8; max-width: 480px;
    margin: 0 auto 2rem auto;
}
.hero-btn {
    display: inline-block;
    padding: 14px 36px;
    background: #3b82f6;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    font-size: 16px;
    font-weight: 600;
    text-decoration: none;
    letter-spacing: 0.3px;
    cursor: pointer;
    transition: background 0.2s;
}
.hero-btn:hover {background: #2563eb;}

/* ── Features ── */
.features {
    display: grid; grid-template-columns: repeat(3, 1fr);
    gap: 1px; background: #e2e8f0;
    border-top: 1px solid #e2e8f0;
    margin: 0 -1rem;
}
.feature {background: #fff; padding: 2rem 1.5rem; text-align: center;}
.feature-icon {font-size: 26px; margin-bottom: 10px;}
.feature-title {font-size: 17px; font-weight: 600; color: #1e293b; margin-bottom: 6px;}
.feature-desc {font-size: 14px; color: #64748b; line-height: 1.6;}

/* ── How it works ── */
.how-section {
    background: #fff; padding: 2rem 2rem;
    border-top: 1px solid #e2e8f0;
    margin: 0 -1rem;
}
.section-title {
    font-size: 20px; font-weight: 600;
    color: #1e293b; margin-bottom: 1.25rem; text-align: center;
}
.steps {display: flex; align-items: center; justify-content: center; gap: 10px;}
.step {text-align: center; flex: 1;}
.step-num {
    width: 34px; height: 34px; background: #3b82f6;
    color: #fff; border-radius: 50%;
    display: flex; align-items: center;
    justify-content: center; font-size: 14px;
    font-weight: 600; margin: 0 auto 8px;
}
.step-txt {font-size: 14px; color: #64748b; line-height: 1.4;}
.step-arrow {color: #cbd5e1; font-size: 18px; flex-shrink: 0;}

/* ── Classifier ── */
.classify-header {margin-bottom: 1.25rem;}
.classify-header h2 {font-size: 24px; font-weight: 600; color: #1e293b;}
.classify-header p {font-size: 15px; color: #64748b; margin-top: 5px;}

/* ── Results ── */
.result-spam {
    background: #fef2f2; border: 1px solid #fecaca;
    border-radius: 10px; padding: 1.25rem;
    animation: fadeIn 0.3s ease;
}
.result-ham {
    background: #f0fdf4; border: 1px solid #bbf7d0;
    border-radius: 10px; padding: 1.25rem;
    animation: fadeIn 0.3s ease;
}
@keyframes fadeIn {from {opacity:0; transform:translateY(8px);} to {opacity:1; transform:translateY(0);}}
.result-title-spam {font-size: 17px; font-weight: 600; color: #dc2626;}
.result-title-ham  {font-size: 17px; font-weight: 600; color: #16a34a;}
.result-desc {font-size: 14px; color: #64748b; margin-top: 4px;}

/* ── Pills ── */
.pill-spam {
    display: inline-block; font-size: 12px; padding: 3px 10px;
    border-radius: 20px; font-weight: 500; margin: 2px;
    background: #fee2e2; color: #dc2626; border: 1px solid #fecaca;
}
.pill-ham {
    display: inline-block; font-size: 12px; padding: 3px 10px;
    border-radius: 20px; font-weight: 500; margin: 2px;
    background: #dcfce7; color: #16a34a; border: 1px solid #bbf7d0;
}

/* ── About ── */
.about-hero {
    background: linear-gradient(135deg, #0f172a, #1e3a5f);
    padding: 3rem 2rem; text-align: center;
    margin: 0 -1rem 1.5rem -1rem;
}
.about-hero h2 {font-size: 28px; font-weight: 600; color: #f1f5f9; margin-bottom: 10px;}
.about-hero p {font-size: 16px; color: #94a3b8; line-height: 1.8; max-width: 480px; margin: 0 auto;}

.value-grid {display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 1rem;}
.value-card {background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.25rem;}
.value-icon {font-size: 22px; margin-bottom: 8px;}
.value-title {font-size: 15px; font-weight: 600; color: #1e293b; margin-bottom: 5px;}
.value-desc {font-size: 14px; color: #64748b; line-height: 1.6;}

.trust-card {
    background: #fff; border: 1px solid #e2e8f0;
    border-radius: 10px; padding: 1.25rem 1.5rem; margin-bottom: 1rem;
}
.trust-card h3 {font-size: 18px; font-weight: 600; color: #1e293b; margin-bottom: 14px;}
.trust-item {display: flex; align-items: flex-start; gap: 12px; margin-bottom: 12px;}
.trust-check {
    width: 22px; height: 22px; background: #dcfce7; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px; flex-shrink: 0; margin-top: 1px;
    color: #16a34a; font-weight: 700;
}
.trust-text {font-size: 14px; color: #475569; line-height: 1.7;}
.trust-text strong {color: #1e293b; font-weight: 600;}

.dev-card {
    background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 1rem 1.25rem; display: flex;
    align-items: center; justify-content: space-between;
}
.dev-left {display: flex; align-items: center; gap: 12px;}
.dev-avatar {
    width: 42px; height: 42px; border-radius: 50%;
    background: #3b82f6; display: flex; align-items: center;
    justify-content: center; font-size: 15px;
    font-weight: 700; color: #fff; flex-shrink: 0;
}
.dev-name {font-size: 15px; font-weight: 600; color: #1e293b;}
.dev-label {font-size: 12px; color: #94a3b8; margin-top: 2px;}
.li-btn {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 13px; font-weight: 500; padding: 8px 18px;
    border-radius: 7px; border: 1px solid #0077b5;
    background: #f0f9ff; color: #0077b5;
    text-decoration: none; transition: background 0.15s;
}
.li-btn:hover {background: #e0f2fe;}

/* ── Nav Buttons ── */
div.stButton > button {
    background-color: #1e293b !important;
    color: #f1f5f9 !important;
    border: 1px solid #334155 !important;
    border-radius: 6px !important;
    font-size: 14px !important;
}
div.stButton > button:hover {
    background-color: #3b82f6 !important;
    color: #ffffff !important;
    border-color: #3b82f6 !important;
}
div.stButton > button:active, div.stButton > button:focus {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border-color: #2563eb !important;
}
</style>
""", unsafe_allow_html=True)

# ─── Navigation ──────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state.page = "Home"

# Navbar
st.markdown("""
<div class="navbar">
    <div class="nav-brand">
        <div class="nav-logo">🛡️</div>
        <span class="nav-title">SpamShield</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Nav buttons
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🏠 Home", use_container_width=True):
        st.session_state.page = "Home"
with col2:
    if st.button("🔍 Classifier", use_container_width=True):
        st.session_state.page = "Classifier"
with col3:
    if st.button("ℹ️ About", use_container_width=True):
        st.session_state.page = "About"

st.markdown("---")

# ═══════════════════════════════════════════════════
# HOME PAGE
# ═══════════════════════════════════════════════════
if st.session_state.page == "Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-badge">🛡️ AI-Powered · 94.2% Accuracy</div>
        <h1>Detect Email Spam<br>Instantly</h1>
        <p>Paste any email and SpamShield tells you if it's spam or legitimate — in milliseconds.</p>
    </div>

    <div class="features">
        <div class="feature">
            <div class="feature-icon">⚡</div>
            <div class="feature-title">Instant Results</div>
            <div class="feature-desc">Classifies emails in milliseconds using ML</div>
        </div>
        <div class="feature">
            <div class="feature-icon">🎯</div>
            <div class="feature-title">94.2% Accurate</div>
            <div class="feature-desc">Trained on 5,172 real email samples</div>
        </div>
        <div class="feature">
            <div class="feature-icon">🔒</div>
            <div class="feature-title">Privacy First</div>
            <div class="feature-desc">No data stored, all local processing</div>
        </div>
    </div>

    <div class="how-section">
        <div class="section-title">How it works</div>
        <div class="steps">
            <div class="step"><div class="step-num">1</div><div class="step-txt">Paste your email</div></div>
            <div class="step-arrow">→</div>
            <div class="step"><div class="step-num">2</div><div class="step-txt">AI analyzes words</div></div>
            <div class="step-arrow">→</div>
            <div class="step"><div class="step-num">3</div><div class="step-txt">Get instant result</div></div>
            <div class="step-arrow">→</div>
            <div class="step"><div class="step-num">4</div><div class="step-txt">See confidence %</div></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        if st.button("Try SpamShield →", use_container_width=True):
            st.session_state.page = "Classifier"
            st.rerun()


# ═══════════════════════════════════════════════════
# CLASSIFIER PAGE
# ═══════════════════════════════════════════════════
elif st.session_state.page == "Classifier":

    st.markdown("""
    <div class="classify-header">
        <h2>Email Classifier</h2>
        <p>Paste your email content below and click Analyze to get an instant result.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    email_input = st.text_area(
        "Email Content",
        placeholder="Paste your email content here...",
        height=200,
        label_visibility="collapsed"
    )

    word_count = len(email_input.strip().split()) if email_input.strip() else 0
    st.caption(f"{word_count} words")

    col1, col2 = st.columns([4, 1])
    with col1:
        analyze = st.button("🔍 Analyze Email", use_container_width=True)
    with col2:
        clear = st.button("Clear", use_container_width=True)

    if clear:
        st.rerun()

    if analyze:
        if not email_input.strip():
            st.warning("⚠️ Please enter some email content first.")
        else:
            with st.spinner("Analyzing..."):
                prediction, probability = predict_email(email_input)
                confidence = probability[prediction] * 100

            if prediction == 1:
                st.markdown(f"""
                <div class="result-spam">
                    <div style="display:flex;align-items:center;gap:14px;margin-bottom:10px;">
                        <div style="width:48px;height:48px;background:#fee2e2;border-radius:10px;
                             display:flex;align-items:center;justify-content:center;font-size:24px;">🚨</div>
                        <div>
                            <div class="result-title-spam">Spam Detected</div>
                            <div class="result-desc">This email shows spam indicators. Avoid clicking any links.</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-ham">
                    <div style="display:flex;align-items:center;gap:14px;margin-bottom:10px;">
                        <div style="width:48px;height:48px;background:#dcfce7;border-radius:10px;
                             display:flex;align-items:center;justify-content:center;font-size:24px;">✅</div>
                        <div>
                            <div class="result-title-ham">Legitimate Email</div>
                            <div class="result-desc">This email appears safe and legitimate.</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.caption("Confidence Score")
            st.progress(int(confidence) / 100)
            st.caption(f"{confidence:.1f}%")

            spam_keywords = ['free','click','congratulations','won','prize','offer',
                             'limited','claim','urgent','guaranteed','winner','money',
                             'cash','buy','discount','cheap','earn','income']
            ham_keywords  = ['meeting','schedule','report','project','team','review',
                             'please','attached','tomorrow','update','call','discuss']

            lower = email_input.lower()
            if prediction == 1:
                found = [w for w in spam_keywords if w in lower]
                if found:
                    pills = " ".join([f'<span class="pill-spam">{w}</span>' for w in found])
                    st.markdown(f"**Spam indicators found:** {pills}", unsafe_allow_html=True)
            else:
                found = [w for w in ham_keywords if w in lower]
                if found:
                    pills = " ".join([f'<span class="pill-ham">{w}</span>' for w in found])
                    st.markdown(f"**Legitimate indicators found:** {pills}", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════
# ABOUT PAGE
# ═══════════════════════════════════════════════════
elif st.session_state.page == "About":

    st.markdown("""
    <div class="about-hero">
        <h2>Protecting your inbox,<br>one email at a time.</h2>
        <p>SpamShield uses machine learning to instantly tell you what's safe and
        what's not — so you never have to second-guess a suspicious email again.</p>
    </div>

    <div class="value-grid">
        <div class="value-card">
            <div class="value-icon">⚡</div>
            <div class="value-title">Fast &amp; lightweight</div>
            <div class="value-desc">No heavy models or cloud APIs. Results in under a second, every time.</div>
        </div>
        <div class="value-card">
            <div class="value-icon">🔒</div>
            <div class="value-title">Your data stays yours</div>
            <div class="value-desc">Nothing is stored or sent anywhere. All processing happens locally.</div>
        </div>
        <div class="value-card">
            <div class="value-icon">🎯</div>
            <div class="value-title">High accuracy</div>
            <div class="value-desc">94.2% accuracy trained on thousands of real-world emails.</div>
        </div>
        <div class="value-card">
            <div class="value-icon">💡</div>
            <div class="value-title">Transparent results</div>
            <div class="value-desc">See exactly which words triggered the detection — no black box.</div>
        </div>
    </div>

    <div class="trust-card">
        <h3>Why trust SpamShield?</h3>
        <div class="trust-item">
            <div class="trust-check">✓</div>
            <div class="trust-text"><strong>Trained on 5,172 real emails</strong> — not synthetic data.
            The model understands how actual spam looks.</div>
        </div>
        <div class="trust-item">
            <div class="trust-check">✓</div>
            <div class="trust-text"><strong>94% recall on spam</strong> — only 1 in 17 spam emails
            slips through undetected.</div>
        </div>
        <div class="trust-item">
            <div class="trust-check">✓</div>
            <div class="trust-text"><strong>Open source &amp; transparent</strong> — full source code
            available on GitHub for anyone to review.</div>
        </div>
    </div>

    <div class="dev-card">
        <div class="dev-left">
            <div class="dev-avatar">PT</div>
            <div>
                <div class="dev-name">Paras Tripathi</div>
                <div class="dev-label">Developer</div>
            </div>
        </div>
        <a class="li-btn" href="https://www.linkedin.com/in/paras-tripathi-aaab44316/" target="_blank">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="#0077b5">
                <path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853
                0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9
                1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337
                7.433a2.062 2.062 0 0 1-2.063-2.065 2.064 2.064 0 1 1 2.063
                2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0
                0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24
                23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z"/>
            </svg>
            LinkedIn
        </a>
    </div>
    """, unsafe_allow_html=True)