# 📊 Stock Market Sentiment Chatbot

An intent-based Stock Market Sentiment Analysis Chatbot built using Python, NLP, and a local LLM (Qwen 2.5 via Ollama). Built as part of the CSE3246 Natural Language Processing assignment at Manipal University Jaipur.

---

## 🧠 What It Does

- Analyses sentiment of financial news headlines (Positive / Negative / Neutral)
- Shows market mood summary based on 3,000+ real financial headlines
- Filters headlines by sector (Technology, Finance, Energy, Healthcare, and more)
- Analyses any custom headline using TextBlob polarity scoring
- Answers NLP and stock market concept questions using Qwen 2.5 (Ollama)
- Full dark-themed Streamlit web UI

---

## 🗂️ Project Structure
stock-sentiment-chatbot/
│── chatbot.py # Main chatbot logic
│── financial_news_events.csv # Dataset
│── requirements.txt # Dependencies
│── README.md # Project documentation

---

## 📦 Dataset

**Financial News Market Events Dataset 2025**  
Source: [Kaggle — pratyushpuri/financial-news-market-events-dataset-2025](https://www.kaggle.com/datasets/pratyushpuri/financial-news-market-events-dataset-2025)

| Column | Description |
|---|---|
| Headline | Financial news headline text |
| Sentiment | Pre-labeled: Positive / Negative / Neutral |
| Sector | Industry sector (Technology, Finance, Energy, etc.) |
| Related_Company | Company/ticker associated with the headline |
| Impact_Level | High / Medium / Low market impact |

---

## ⚙️ Requirements

- Python 3.10+
- [Ollama](https://ollama.com) installed with `qwen2.5-coder:7b` model

### Install Python dependencies

```bash
pip install streamlit textblob pandas numpy requests
```

### Pull the Ollama model (one time only)

```bash
ollama pull qwen2.5-coder:7b
```

---

## 🚀 How to Run

**Step 1 — Start Ollama in a terminal**
```bash
ollama serve
```

**Step 2 — Run the Streamlit app in another terminal**
```bash
streamlit run app.py
```

**Step 3 — Open in browser**


---

## 💬 What You Can Ask

| Query Type | Example |
|---|---|
| Market mood | "what is the mood of the market today?" |
| Positive headlines | "show me positive headlines" |
| Negative headlines | "show me negative headlines" |
| Sector filter | "show technology headlines" |
| Custom analysis | "analyze Tesla beats earnings expectations" |
| NLP concepts | "what is TF-IDF?" / "what is cosine similarity?" |
| Finance concepts | "what is bullish?" / "what is a bear market?" |

---

## 🏭 Supported Sectors

Technology · Finance · Energy · Healthcare · Retail · Automotive · Agriculture · Materials · Transportation · Pharmaceuticals · Construction · Utilities · Industrials

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| UI Framework | Streamlit |
| Sentiment Analysis | TextBlob |
| Data Handling | Pandas |
| Local LLM | Ollama — Qwen 2.5 Coder 7B |
| NLP | Intent routing + keyword matching |
| Dataset | Kaggle Financial News 2025 |

---

## 📚 References

- Dataset: Kaggle — Financial News Market Events Dataset 2025
- Ollama: https://ollama.com
- Qwen 2.5 Coder: https://huggingface.co/Qwen/Qwen2.5-Coder-7B
- TextBlob: https://textblob.readthedocs.io
- Streamlit: https://streamlit.io

---
