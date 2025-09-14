from flask import Flask, render_template, request
from transformers import pipeline, PegasusTokenizer, PegasusForConditionalGeneration

app = Flask(__name__)

# Load PEGASUS model and tokenizer once
model_name = "google/pegasus-xsum"
tokenizer = PegasusTokenizer.from_pretrained(model_name)
model = PegasusForConditionalGeneration.from_pretrained(model_name)

# Create summarizer pipeline
summarizer = pipeline("summarization", model=model, tokenizer=tokenizer, framework="pt")

@app.route('/', methods=["GET", "POST"])
def index():
    summary_text = ""
    input_text = ""
    if request.method == "POST":
        input_text = request.form['text']
        if input_text.strip():
            summary = summarizer(input_text, min_length=30, max_length=150)
            summary_text = summary[0]['summary_text']
    return render_template("index.html", input_text=input_text, summary_text=summary_text)

if __name__ == '__main__':
    app.run(debug=True)
