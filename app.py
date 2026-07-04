from flask import Flask, render_template, request
import pandas as pd
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# =========================
# LOAD DATA
# =========================

true = pd.read_csv(r"C:\Users\dell\Desktop\fake news detection\archive\News _dataset\True.csv")

fake = pd.read_csv(r"C:\Users\dell\Desktop\fake news detection\archive\News _dataset\Fake.csv")

fake["label"] = 0
true["label"] = 1

df = pd.concat([fake, true])

# Keep only text and label
df = df[["text", "label"]]

# =========================
# CLEAN TEXT
# =========================

def clean_text(text):

    text = text.lower()

    text = re.sub(r'https?://\S+', '', text)

    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)

    return text

df["text"] = df["text"].apply(clean_text)

# =========================
# FEATURES & LABELS
# =========================

x = df["text"]
y = df["label"]

# Convert text to numbers
vectorizer = TfidfVectorizer()

x = vectorizer.fit_transform(x)

# =========================
# TRAIN TEST SPLIT
# =========================

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.25,
    random_state=42
)

# =========================
# TRAIN MODEL
# =========================

model = LogisticRegression()

model.fit(x_train, y_train)

# =========================
# CHECK ACCURACY
# =========================

pred = model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, pred))

# =========================
# FLASK ROUTES
# =========================

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    news = request.form['news']

    news = clean_text(news)

    news_vector = vectorizer.transform([news])

    prediction = model.predict(news_vector)

    if prediction[0] == 0:
        result = "Fake News"
    else:
        result = "True News"

    return render_template('index.html', prediction=result)


# =========================
# RUN APP
# =========================

if __name__ == '__main__':
    app.run(debug=True)