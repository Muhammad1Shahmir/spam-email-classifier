from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

prediction_history = []

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    confidence = ""
    result_class = ""

    if request.method == "POST":
        message = request.form["message"]

        message_vectorized = vectorizer.transform([message])
        result = model.predict(message_vectorized)[0]

        probabilities = model.predict_proba(message_vectorized)[0]
        confidence_score = max(probabilities) * 100

        if result == "spam":
            prediction = "SPAM MESSAGE"
            result_class = "spam"
        else:
            prediction = "SAFE MESSAGE"
            result_class = "ham"

        confidence = f"{confidence_score:.2f}%"

        prediction_history.insert(0, {
            "message": message,
            "prediction": prediction,
            "confidence": confidence,
            "class": result_class
        })

        if len(prediction_history) > 5:
            prediction_history.pop()

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        result_class=result_class,
        history=prediction_history
    )

if __name__ == "__main__":
    app.run(debug=True)