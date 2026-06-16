from flask import Flask, render_template, request
from transformers import pipeline

app = Flask(__name__)

classifier = pipeline("sentiment-analysis")

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    score = None

    if request.method == "POST":
        text = request.form["text"]
        prediction = classifier(text)[0]

        result = prediction["label"]
        score = prediction["score"]

    return render_template(
        "index.html",
        result=result,
        score=score
    )

if __name__ == "__main__":
    app.run(debug=False)
    