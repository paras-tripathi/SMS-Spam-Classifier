# 🛡️ SpamShield — Email Spam Classifier

![Python](https://img.shields.io/badge/Python-3.13-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8-orange?style=flat-square&logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?style=flat-square&logo=streamlit)
![Accuracy](https://img.shields.io/badge/Accuracy-94.2%25-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

> An AI-powered email spam classifier that instantly detects whether an email is spam or legitimate — built with Python, Scikit-learn, and deployed with Streamlit.

🔗 **[Live Demo →](https://spamshield1.streamlit.app/)** *(replace with your Streamlit URL after deployment)*

---

## 📸 Preview

| Home | Classifier | About |
|------|-----------|-------|
| ![Home](screenshots/home.png) | ![Classifier](screenshots/classifier.png) | ![About](screenshots/about.png) |

---

## ✨ Features

- ⚡ **Instant classification** — detects spam in milliseconds
- 🎯 **94.2% accuracy** — trained on 5,172 real-world emails
- 💡 **Keyword highlights** — shows exactly which words triggered the detection
- 🔒 **Privacy first** — no data stored, all processing happens locally
- 📊 **Confidence score** — shows how confident the model is in its prediction
- 🌐 **3-page web app** — Home, Classifier, and About pages

---

## 🧠 How It Works

```
emails.csv (5,172 emails)
        ↓
Feature & Target Separation
  X = 3,000 word frequency columns
  y = Prediction column (0=Ham, 1=Spam)
        ↓
80/20 Stratified Train/Test Split
        ↓
Multinomial Naive Bayes Classifier
        ↓
94.2% Accuracy  |  94% Recall  |  90% F1-Score
        ↓
Streamlit Web App
```

---

## 📊 Model Performance

| Metric | Ham | Spam |
|--------|-----|------|
| Precision | 98% | 87% |
| Recall | 94% | 94% |
| F1-Score | 96% | 90% |
| **Accuracy** | | **94.2%** |

### Confusion Matrix (Test Set — 1,035 emails)

|  | Predicted Ham | Predicted Spam |
|--|--------------|----------------|
| **Actual Ham** | 692 ✅ | 43 ❌ |
| **Actual Spam** | 17 ❌ | 283 ✅ |

---

## 🗂️ Project Structure

```
Email-Spam-Classifier/
│
├── data/
│   └── emails.csv              # Dataset (5,172 emails, 3,002 columns)
│
├── notebooks/
│   └── spam_classifier.ipynb   # Full ML pipeline notebook
│
├── src/
│   ├── app.py                  # Streamlit web app
│   ├── spam_model.pkl          # Trained Naive Bayes model
│   └── feature_columns.pkl     # Saved feature column names
│
├── requirements.txt            # Python dependencies
└── README.md
```

---

## 🚀 Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/paras-tripathi/Email-Spam-Classifier.git
cd Email-Spam-Classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download `emails.csv` from [Kaggle](https://www.kaggle.com/code/zabihullah18/email-spam-detection) and place it in the `data/` folder.

### 4. Run the notebook
Open `notebooks/spam_classifier.ipynb` in VS Code or Jupyter and run all cells to train and save the model.

### 5. Launch the web app
```bash
streamlit run src/app.py
```

---

## 📦 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.13 | Core language |
| Pandas | Data loading & manipulation |
| NumPy | Numerical operations |
| Scikit-learn | ML model (Multinomial Naive Bayes) |
| NLTK | Text preprocessing concepts |
| Matplotlib & Seaborn | Data visualization |
| Streamlit | Web app deployment |
| Pickle | Model serialization |

---

## 📂 Dataset

- **Source**: [Email Spam Classification Dataset — Kaggle](https://www.kaggle.com/code/zabihullah18/email-spam-detection)
- **Total emails**: 5,172
- **Format**: Pre-vectorized Bag of Words (3,000 word frequency columns)
- **Labels**: `0` = Ham (not spam), `1` = Spam
- **Distribution**: 3,672 Ham (71%) · 1,500 Spam (29%)

---

## 👨‍💻 Author

**Paras Tripathi**
- 🔗 [LinkedIn](https://www.linkedin.com/in/paras-tripathi-aaab44316/)
- 🐙 [GitHub](https://github.com/paras-tripathi)

---

## 📄 License

This project is licensed under the MIT License.
