from flask import Flask, render_template, request
from textblob import TextBlob

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        text = request.form['text']

        analysis = TextBlob(text)
        polarity = analysis.sentiment.polarity

        if polarity > 0:
            result = "Positive"
        elif polarity < 0:
            result = "Negative"
        else:
            result = "Neutral"

        confidence = round(abs(polarity) * 100, 2)

        return render_template('index.html', result=result, confidence=confidence)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)