from flask import Flask, request, render_template
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application


# ---------------- Home Page ----------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------- Predict Page ----------------
@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")

    else:
        try:
            # Collect form data
            data = CustomData(
                gender=request.form.get("gender"),
                race_ethnicity=request.form.get("race"),
                parental_level_of_education=request.form.get("parent_edu"),
                lunch=request.form.get("lunch"),
                test_preparation_course=request.form.get("test_prep"),
                reading_score=float(request.form.get("reading_score")),
                writing_score=float(request.form.get("writing_score")),
                math_score=float(request.form.get("math_score"))
            )

            # Convert input into DataFrame
            pred_df = data.get_data_as_dataframe()

            # Run ML pipeline
            pipeline = PredictPipeline()
            results = pipeline.predict(pred_df)

            return render_template("home.html", results=results[0])

        except Exception as e:
            return render_template("home.html", error=str(e))


# ---------------- Run App ----------------

if __name__ == "__main__":
    print("Open http://127.0.0.1:5000/ in your browser")
    app.run(host="127.0.0.1", port=5000, debug=True)

