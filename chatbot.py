import pandas as pd
import numpy as np
import re
import requests
from textblob import TextBlob
import streamlit as st
import sys

# Fix Windows console encoding for emojis
if sys.platform == "win32":
    import os
    os.system("chcp 65001 > nul")

# Load dataset
df = pd.read_csv("financial_news_events.csv")
df = df.dropna(subset=["Headline", "Sentiment"])

analyzed = []
for _, row in df.iterrows():
    analyzed.append({
        "headline": row["Headline"],
        "ticker": str(row["Related_Company"]),
        "sentiment": row["Sentiment"],
        "sector": row["Sector"],
        "impact": row["Impact_Level"],
    })

# Ollama System Prompt
SYSTEM_PROMPT = """You are a Stock Market Sentiment Analysis chatbot. You are knowledgeable about:
- Stock market concepts (bullish, bearish, volatility, market cap, trading volume, etc.)
- NLP concepts (TF-IDF, cosine similarity, tokenization, sentiment analysis, word embeddings, etc.)
- AI applications in finance
- Financial news and market sentiment analysis

Rules:
- Keep responses concise and clear (3-5 sentences max)
- If asked something completely unrelated to stocks, finance, or NLP, politely say it's outside your scope
- Use simple language unless the user asks for technical detail
- Be conversational and helpful
- Do not make up real-time stock prices or live market data"""

# Ollama API
def ask_ollama(user_input):
    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": "qwen2.5-coder:7b",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_input}
                ],
                "stream": False
            },
            timeout=60
        )
        return response.json()["message"]["content"].strip()
    except Exception as e:
        return f"Sorry, couldn't reach Ollama. Make sure it's running! (Error: {str(e)})"

# Dataset Helper Functions
def get_market_mood():
    total = len(analyzed)
    positive = sum(1 for a in analyzed if a["sentiment"] == "Positive")
    negative = sum(1 for a in analyzed if a["sentiment"] == "Negative")
    neutral = sum(1 for a in analyzed if a["sentiment"] == "Neutral")

    pos_pct = round((positive / total) * 100, 1)
    neg_pct = round((negative / total) * 100, 1)
    neu_pct = round((neutral / total) * 100, 1)

    if pos_pct > neg_pct and pos_pct > neu_pct:
        overall = "BULLISH 📈 — More positive news than negative today."
    elif neg_pct > pos_pct and neg_pct > neu_pct:
        overall = "BEARISH 📉 — More negative news dominating the market."
    else:
        overall = "MIXED ➡️ — Market sentiment is largely neutral today."

    return (f"📊 Market Mood Summary:\n"
            f"  • Positive Headlines : {positive} ({pos_pct}%)\n"
            f"  • Negative Headlines : {negative} ({neg_pct}%)\n"
            f"  • Neutral Headlines  : {neutral} ({neu_pct}%)\n"
            f"  • Overall Mood       : {overall}")

def get_headlines_by_sentiment(sentiment_type):
    matches = [a for a in analyzed if a["sentiment"] == sentiment_type][:5]
    if not matches:
        return f"No {sentiment_type.lower()} headlines found."
    emoji = "📈" if sentiment_type == "Positive" else ("📉" if sentiment_type == "Negative" else "➡️")
    result = f"{emoji} {sentiment_type} Stock Headlines:\n"
    for item in matches:
        result += f"  • [{item['ticker']}] {item['headline']} | Sector: {item['sector']} | Impact: {item['impact']}\n"
    return result

def get_sector_headlines(sector_name):
    matches = [a for a in analyzed if sector_name.lower() in a["sector"].lower()][:5]
    if not matches:
        return f"No headlines found for '{sector_name}' sector. Try: Technology, Finance, Energy, Healthcare, Retail, Automotive, Agriculture."
    result = f"📂 Headlines for {sector_name.title()} sector:\n"
    for item in matches:
        result += f"  • [{item['sentiment']}] {item['headline']} | Impact: {item['impact']}\n"
    return result

def analyze_custom(text):
    text = re.sub(r'analy[sz]e[:\s]*', '', text, flags=re.IGNORECASE).strip()
    if not text:
        return "Please provide a headline. Example: analyze Tesla beats earnings expectations"
    score = TextBlob(text).sentiment.polarity
    if score > 0.1:
        sentiment = "POSITIVE 📈"
        advice = "This looks like good news for the market!"
    elif score < -0.1:
        sentiment = "NEGATIVE 📉"
        advice = "This could signal a downturn — investors may react cautiously."
    else:
        sentiment = "NEUTRAL ➡️"
        advice = "This headline doesn't strongly lean either way."
    return (f'Analysis for: "{text}"\n'
            f'  → Sentiment : {sentiment}\n'
            f'  → Polarity  : {round(score, 3)}\n'
            f'  → Insight   : {advice}')

def show_all():
    result = "📰 Sample Headlines from the Dataset:\n"
    for item in analyzed[:10]:
        result += f"  • [{item['sentiment']}] {item['headline']}\n"
    return result

# Router 
def get_dataset_response(user_input):
    lower = user_input.lower().strip()

    if any(word in lower for word in ["mood", "how is the market", "market today", "overall sentiment", "market feeling"]):
        return get_market_mood()

    if "positive" in lower and any(w in lower for w in ["stock", "headline", "show", "give"]):
        return get_headlines_by_sentiment("Positive")

    if "negative" in lower and any(w in lower for w in ["stock", "headline", "show", "give"]):
        return get_headlines_by_sentiment("Negative")

    if "neutral" in lower and any(w in lower for w in ["stock", "headline", "show", "give"]):
        return get_headlines_by_sentiment("Neutral")

    if re.search(r'analy[sz]e', lower):
        return analyze_custom(user_input)

    if ("show" in lower or "all" in lower) and "headline" in lower:
        return show_all()

    sectors = ["technology", "finance", "energy", "healthcare", "retail",
               "automotive", "agriculture", "materials", "transportation",
               "pharmaceuticals", "construction", "utilities", "industrials"]
    for sector in sectors:
        if sector in lower:
            return get_sector_headlines(sector)

    return None

def chatbot_response(user_input):
    dataset_response = get_dataset_response(user_input)
    if dataset_response:
        return dataset_response
    return ask_ollama(user_input)


#  STREAMLIT UI MODE

def run_streamlit_ui():
    # Page config 
    st.set_page_config(
        page_title="Stock Market Sentiment Chatbot",
        page_icon="📊",
        layout="wide",
    )

    # Custom CSS 
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        background-color: #0a0e1a;
        color: #e2e8f0;
    }

    /* ── Hide Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding: 0 2rem 2rem 2rem; max-width: 1200px; }

    /* ── Header ── */
    .chat-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        border-bottom: 1px solid #1e3a5f;
        padding: 1.2rem 2rem;
        display: flex;
        align-items: center;
        gap: 1rem;
        margin: 0 -2rem 1.5rem -2rem;
        position: sticky;
        top: 0;
        z-index: 100;
    }
    .chat-header-title {
        font-family: 'Space Mono', monospace;
        font-size: 1.1rem;
        font-weight: 700;
        color: #38bdf8;
        letter-spacing: 0.05em;
    }
    .chat-header-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 2px;
    }
    .status-dot {
        width: 8px; height: 8px;
        background: #22c55e;
        border-radius: 50%;
        box-shadow: 0 0 6px #22c55e;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.4; }
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: #0d1424;
        border-right: 1px solid #1e3a5f;
    }
    .sidebar-card {
        background: #111827;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .sidebar-card h4 {
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        color: #38bdf8;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .stat-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.3rem 0;
        border-bottom: 1px solid #1e293b;
        font-size: 0.8rem;
    }
    .stat-row:last-child { border-bottom: none; }
    .stat-label { color: #94a3b8; }
    .stat-pos { color: #22c55e; font-weight: 600; }
    .stat-neg { color: #ef4444; font-weight: 600; }
    .stat-neu { color: #f59e0b; font-weight: 600; }
    .pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.7rem;
        margin: 0.15rem;
        cursor: pointer;
        border: 1px solid;
        font-family: 'Space Mono', monospace;
    }
    .pill-blue  { background: #0c2340; border-color: #0ea5e9; color: #7dd3fc; }
    .pill-green { background: #052e16; border-color: #22c55e; color: #86efac; }
    .pill-red   { background: #2d0a0a; border-color: #ef4444; color: #fca5a5; }

    /* ── Chat area ── */
    .chat-container {
        display: flex;
        flex-direction: column;
        gap: 1rem;
        padding-bottom: 1rem;
        min-height: 60vh;
    }
    .msg-row-user {
        display: flex;
        justify-content: flex-end;
    }
    .msg-row-bot {
        display: flex;
        justify-content: flex-start;
        align-items: flex-start;
        gap: 0.6rem;
    }
    .bot-avatar {
        width: 32px; height: 32px;
        background: linear-gradient(135deg, #0ea5e9, #6366f1);
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.85rem;
        flex-shrink: 0;
        margin-top: 2px;
    }
    .bubble-user {
        background: linear-gradient(135deg, #0ea5e9, #6366f1);
        color: #fff;
        padding: 0.75rem 1.1rem;
        border-radius: 18px 18px 4px 18px;
        max-width: 70%;
        font-size: 0.88rem;
        line-height: 1.5;
        box-shadow: 0 4px 15px rgba(14,165,233,0.2);
    }
    .bubble-bot {
        background: #111827;
        border: 1px solid #1e3a5f;
        color: #e2e8f0;
        padding: 0.75rem 1.1rem;
        border-radius: 18px 18px 18px 4px;
        max-width: 75%;
        font-size: 0.88rem;
        line-height: 1.6;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
        white-space: pre-wrap;
    }
    .bubble-bot code {
        font-family: 'Space Mono', monospace;
        background: #0f172a;
        padding: 0.1rem 0.4rem;
        border-radius: 4px;
        font-size: 0.8rem;
        color: #38bdf8;
    }
    .timestamp {
        font-size: 0.65rem;
        color: #475569;
        margin-top: 4px;
        text-align: right;
    }

    /* ── Input area ── */
    .input-area {
        position: sticky;
        bottom: 0;
        background: linear-gradient(to top, #0a0e1a 80%, transparent);
        padding: 1rem 0 0.5rem 0;
        margin-top: 1rem;
    }
    div[data-testid="stTextInput"] input {
        background: #111827 !important;
        border: 1px solid #1e3a5f !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.9rem !important;
        padding: 0.75rem 1rem !important;
        box-shadow: 0 0 0 0px #0ea5e9 !important;
        transition: border-color 0.2s, box-shadow 0.2s !important;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: #0ea5e9 !important;
        box-shadow: 0 0 0 3px rgba(14,165,233,0.15) !important;
    }
    div[data-testid="stTextInput"] input::placeholder { color: #475569 !important; }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.75rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.05em !important;
        padding: 0.55rem 1.2rem !important;
        transition: opacity 0.2s, transform 0.1s !important;
        width: auto !important;
        white-space: nowrap !important;
        height: 100% !important;
        min-height: 48px !important;
        text-align: center !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        margin-top: 0 !important;
    }
    .stButton > button:hover {
        opacity: 0.85 !important;
        transform: translateY(-1px) !important;
    }
    .stButton > button:active { transform: translateY(0) !important; }

    /* ── Welcome card ── */
    .welcome-card {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        border: 1px solid #1e3a5f;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 2rem auto;
        max-width: 500px;
    }
    .welcome-card h2 {
        font-family: 'Space Mono', monospace;
        color: #38bdf8;
        font-size: 1.3rem;
        margin-bottom: 0.5rem;
    }
    .welcome-card p { color: #94a3b8; font-size: 0.85rem; line-height: 1.6; }
    .suggestion-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.5rem;
        margin-top: 1.2rem;
    }
    .suggestion-btn {
        background: #111827;
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        font-size: 0.78rem;
        color: #94a3b8;
        cursor: pointer;
        text-align: left;
        transition: border-color 0.2s, color 0.2s;
    }
    .suggestion-btn:hover { border-color: #0ea5e9; color: #e2e8f0; }
    </style>
    """, unsafe_allow_html=True)

    # Session state 
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Header 
    st.markdown("""
    <div class="chat-header">
        <div class="status-dot"></div>
        <div>
            <div class="chat-header-title">📊 STOCK MARKET SENTIMENT BOT</div>
            <div class="chat-header-sub">Powered by Qwen 2.5 · Ollama · NLP</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Layout 
    sidebar, chat_col = st.columns([1, 3])

    # Sidebar 
    with sidebar:
        # Dataset stats
        if analyzed:
            total   = len(analyzed)
            pos_c   = sum(1 for a in analyzed if a["sentiment"] == "Positive")
            neg_c   = sum(1 for a in analyzed if a["sentiment"] == "Negative")
            neu_c   = sum(1 for a in analyzed if a["sentiment"] == "Neutral")
            st.markdown(f"""
            <div class="sidebar-card">
                <h4>📈 Dataset Stats</h4>
                <div class="stat-row">
                    <span class="stat-label">Total Headlines</span>
                    <span style="color:#e2e8f0;font-weight:600">{total:,}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Positive</span>
                    <span class="stat-pos">{pos_c} ({round(pos_c/total*100,1)}%)</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Negative</span>
                    <span class="stat-neg">{neg_c} ({round(neg_c/total*100,1)}%)</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Neutral</span>
                    <span class="stat-neu">{neu_c} ({round(neu_c/total*100,1)}%)</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Quick actions
        st.markdown("""<div class="sidebar-card"><h4>⚡ Quick Actions</h4></div>""", unsafe_allow_html=True)

        quick_actions = [
            ("📈 Positive Headlines", "show me positive headlines"),
            ("📉 Negative Headlines", "show me negative headlines"),
            ("📊 Market Mood",        "what is the mood of the market today?"),
            ("💻 Technology Sector",  "show technology headlines"),
            ("⚡ Energy Sector",      "show energy headlines"),
            ("🏥 Healthcare Sector",  "show healthcare headlines"),
        ]
        for label, prompt in quick_actions:
            if st.button(label, key=f"btn_{label}"):
                st.session_state.messages.append({"role": "user",    "content": prompt})
                st.session_state.messages.append({"role": "assistant","content": chatbot_response(prompt)})
                st.rerun()

        # Sectors
        st.markdown("""
        <div class="sidebar-card">
            <h4>🏭 Available Sectors</h4>
            <div>
                <span class="pill pill-blue">Technology</span>
                <span class="pill pill-blue">Finance</span>
                <span class="pill pill-blue">Energy</span>
                <span class="pill pill-blue">Healthcare</span>
                <span class="pill pill-blue">Retail</span>
                <span class="pill pill-blue">Automotive</span>
                <span class="pill pill-blue">Agriculture</span>
                <span class="pill pill-blue">Materials</span>
                <span class="pill pill-blue">Industrials</span>
                <span class="pill pill-blue">Utilities</span>
                <span class="pill pill-blue">Construction</span>
                <span class="pill pill-blue">Pharmaceuticals</span>
                <span class="pill pill-blue">Transportation</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Clear chat
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    # Chat column 
    with chat_col:
        # Welcome screen
        if not st.session_state.messages:
            _, center_col, _ = st.columns([1, 3, 1])
            with center_col:
                st.markdown("""
                <div class="welcome-card">
                    <h2>📊 Welcome!</h2>
                    <p>I'm your Stock Market Sentiment Bot. Ask me about financial headlines,
                    market mood, stock sentiment, or any NLP concept.</p>
                    <p style="color:#64748b; font-size:0.8rem; margin-top:0.5rem">Click a suggestion below or type your own question</p>
                </div>
                """, unsafe_allow_html=True)

                suggestions = [
                    ("💬 What is bullish?",            "What is bullish?"),
                    ("📊 Market mood today?",           "what is the mood of the market today?"),
                    ("🔍 Analyze Tesla beats earnings", "analyze Tesla beats earnings expectations"),
                    ("📰 Show negative headlines",      "show me negative headlines"),
                ]
                sug_col1, sug_col2 = st.columns(2)
                for i, (label, prompt) in enumerate(suggestions):
                    col = sug_col1 if i % 2 == 0 else sug_col2
                    with col:
                        if st.button(label, key=f"sug_{i}"):
                            st.session_state.messages.append({"role": "user",      "content": prompt})
                            st.session_state.messages.append({"role": "assistant", "content": chatbot_response(prompt)})
                            st.rerun()

        # Render messages
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="msg-row-user">
                    <div>
                        <div class="bubble-user">{msg["content"]}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="msg-row-bot">
                    <div class="bot-avatar">🤖</div>
                    <div class="bubble-bot">{msg["content"]}</div>
                </div>
                """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Input
        st.markdown('<div class="input-area">', unsafe_allow_html=True)
        col_input, col_send = st.columns([7, 1])
        with col_input:
            user_input = st.text_input(
                label="",
                placeholder="Ask about stocks, sentiment, NLP concepts...",
                key="user_input",
                label_visibility="collapsed"
            )
        with col_send:
            send = st.button("SEND →")
        st.markdown('</div>', unsafe_allow_html=True)

        if send and user_input.strip():
            with st.spinner("Thinking..."):
                response = chatbot_response(user_input.strip())
            st.session_state.messages.append({"role": "user",      "content": user_input.strip()})
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.rerun()


#  MAIN ENTRY POINT

def is_running_in_streamlit():
    """Check if code is running via 'streamlit run' command."""
    import sys
    # When run via 'streamlit run', the script is executed by streamlit's runner
    return 'streamlit' in sys.modules

if __name__ == "__main__":
    # Check if running in Streamlit
    if is_running_in_streamlit():
        run_streamlit_ui()
    else:
        # CLI Mode
        print("\n" + "=" * 60)
        print("   Stock Market Sentiment Chatbot (Ollama-powered)")
        print("=" * 60)
        print("Things you can ask:")
        print("  - 'what is the mood of the market today?'")
        print("  - 'show positive/negative/neutral headlines'")
        print("  - 'show technology headlines' (or any sector)")
        print("  - 'analyze <any headline>'")
        print("  - Any stock market or NLP concept question")
        print("  - Type 'bye' to exit")
        print("=" * 60 + "\n")

        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if any(bye in user_input.lower() for bye in ["bye", "goodbye", "exit", "quit"]):
                print("Chatbot: Goodbye! Happy investing!")
                break
            print(f"Chatbot: {chatbot_response(user_input)}\n")
