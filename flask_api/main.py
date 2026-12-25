import matplotlib
matplotlib.use('Agg')

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import io
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.dates as mdates
import pickle
from pathlib import Path


app = Flask(__name__)
CORS(app)

# Project root directory
ROOT_DIR = Path(__file__).resolve().parent.parent


def preprocess_comment(comment):
    """Apply preprocessing transformations to a comment."""

    try:
        # Convert to lowercase
        comment = comment.lower()

        # Remove leading and trailing whitespace
        comment = comment.strip()

        # Remove newline characters
        comment = re.sub(r'\n', ' ', comment)

        # Remove non-alphanumeric characters except punctuation
        comment = re.sub(r'[^A-Za-z0-9\s!?.,]', '', comment)

        # Remove stopwords but retain sentiment-related words
        stop_words = set(stopwords.words('english')) - {
            'not', 'but', 'however', 'no', 'yet'
        }

        comment = ' '.join([
            word for word in comment.split()
            if word not in stop_words
        ])

        # Lemmatize words
        lemmatizer = WordNetLemmatizer()

        comment = ' '.join([
            lemmatizer.lemmatize(word)
            for word in comment.split()
        ])

        return comment

    except Exception as e:
        print(f"Error in preprocessing comment: {e}")
        return comment


# Load locally trained model and vectorizer
def load_model(model_path, vectorizer_path):

    print("Loading local LightGBM model...")

    with open(model_path, 'rb') as file:
        model = pickle.load(file)

    print("Loading TF-IDF vectorizer...")

    with open(vectorizer_path, 'rb') as file:
        vectorizer = pickle.load(file)

    print("Model and vectorizer loaded successfully!")

    return model, vectorizer


# Initialize model and vectorizer
model, vectorizer = load_model(
    ROOT_DIR / "lgbm_model.pkl",
    ROOT_DIR / "tfidf_vectorizer.pkl"
)


@app.route('/')
def home():
    return "Welcome to our Flask API"


@app.route('/predict', methods=['POST'])
def predict():

    data = request.json
    comments = data.get('comments')

    if not comments:
        return jsonify({
            "error": "No comments provided"
        }), 400

    try:
        # Preprocess comments
        preprocessed_comments = [
            preprocess_comment(comment)
            for comment in comments
        ]

        # Transform using TF-IDF
        transformed_comments = vectorizer.transform(
            preprocessed_comments
        )

        # Convert sparse matrix to dense matrix
        dense_comments = transformed_comments.toarray()

        # Make predictions
        predictions = model.predict(dense_comments).tolist()

    except Exception as e:

        return jsonify({
            "error": f"Prediction failed: {str(e)}"
        }), 500

    # Return original comments and predicted sentiments
    response = [
        {
            "comment": comment,
            "sentiment": sentiment
        }
        for comment, sentiment in zip(
            comments,
            predictions
        )
    ]

    return jsonify(response)


@app.route('/predict_with_timestamps', methods=['POST'])
def predict_with_timestamps():

    data = request.json
    comments_data = data.get('comments')

    if not comments_data:
        return jsonify({
            "error": "No comments provided"
        }), 400

    try:
        comments = [
            item['text'] for item in comments_data
        ]

        timestamps = [
            item['timestamp'] for item in comments_data
        ]

        # Preprocess comments
        preprocessed_comments = [
            preprocess_comment(comment)
            for comment in comments
        ]

        # Transform comments using TF-IDF
        transformed_comments = vectorizer.transform(
            preprocessed_comments
        )

        # Convert sparse matrix to dense matrix
        dense_comments = transformed_comments.toarray()

        # Make predictions
        predictions = model.predict(dense_comments).tolist()

        # Convert predictions to strings
        predictions = [
            str(pred) for pred in predictions
        ]

    except Exception as e:

        return jsonify({
            "error": f"Prediction failed: {str(e)}"
        }), 500

    # Return comments, sentiments and timestamps
    response = [
        {
            "comment": comment,
            "sentiment": sentiment,
            "timestamp": timestamp
        }
        for comment, sentiment, timestamp in zip(
            comments,
            predictions,
            timestamps
        )
    ]

    return jsonify(response)


@app.route('/generate_chart', methods=['POST'])
def generate_chart():

    try:
        data = request.get_json()

        sentiment_counts = data.get('sentiment_counts')

        if not sentiment_counts:
            return jsonify({
                "error": "No sentiment counts provided"
            }), 400

        # Prepare data for pie chart
        labels = [
            'Positive',
            'Neutral',
            'Negative'
        ]

        sizes = [
            int(sentiment_counts.get('1', 0)),
            int(sentiment_counts.get('0', 0)),
            int(sentiment_counts.get('-1', 0))
        ]

        if sum(sizes) == 0:
            raise ValueError("Sentiment counts sum to zero")

        colors = [
            '#36A2EB',
            '#C9CBCF',
            '#FF6384'
        ]

        # Generate pie chart
        plt.figure(figsize=(6, 6))

        plt.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=140,
            textprops={'color': 'w'}
        )

        plt.axis('equal')

        # Save chart to BytesIO
        img_io = io.BytesIO()

        plt.savefig(
            img_io,
            format='PNG',
            transparent=True
        )

        img_io.seek(0)
        plt.close()

        return send_file(
            img_io,
            mimetype='image/png'
        )

    except Exception as e:

        app.logger.error(
            f"Error in /generate_chart: {e}"
        )

        return jsonify({
            "error": f"Chart generation failed: {str(e)}"
        }), 500


@app.route('/generate_wordcloud', methods=['POST'])
def generate_wordcloud():

    try:
        data = request.get_json()

        comments = data.get('comments')

        if not comments:
            return jsonify({
                "error": "No comments provided"
            }), 400

        # Preprocess comments
        preprocessed_comments = [
            preprocess_comment(comment)
            for comment in comments
        ]

        # Combine all comments
        text = ' '.join(preprocessed_comments)

        # Generate word cloud
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='black',
            colormap='Blues',
            stopwords=set(stopwords.words('english')),
            collocations=False
        ).generate(text)

        # Save word cloud to BytesIO
        img_io = io.BytesIO()

        wordcloud.to_image().save(
            img_io,
            format='PNG'
        )

        img_io.seek(0)

        return send_file(
            img_io,
            mimetype='image/png'
        )

    except Exception as e:

        app.logger.error(
            f"Error in /generate_wordcloud: {e}"
        )

        return jsonify({
            "error": f"Word cloud generation failed: {str(e)}"
        }), 500


@app.route('/generate_trend_graph', methods=['POST'])
def generate_trend_graph():

    try:
        data = request.get_json()

        sentiment_data = data.get('sentiment_data')

        if not sentiment_data:
            return jsonify({
                "error": "No sentiment data provided"
            }), 400

        # Convert sentiment data into DataFrame
        df = pd.DataFrame(sentiment_data)

        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Set timestamp as index
        df.set_index('timestamp', inplace=True)

        # Convert sentiments to integers
        df['sentiment'] = df['sentiment'].astype(int)

        # Map sentiment labels
        sentiment_labels = {
            -1: 'Negative',
            0: 'Neutral',
            1: 'Positive'
        }

        # Calculate monthly sentiment counts
        monthly_counts = (
            df.resample('MS')['sentiment']
            .value_counts()
            .unstack(fill_value=0)
        )

        # Calculate monthly totals
        monthly_totals = monthly_counts.sum(axis=1)

        # Calculate monthly percentages
        monthly_percentages = (
            monthly_counts.T / monthly_totals
        ).T * 100

        # Ensure all three sentiment columns exist
        for sentiment_value in [-1, 0, 1]:

            if sentiment_value not in monthly_percentages.columns:
                monthly_percentages[sentiment_value] = 0

        # Sort sentiment columns
        monthly_percentages = monthly_percentages[
            [-1, 0, 1]
        ]

        # Generate graph
        plt.figure(figsize=(12, 6))

        colors = {
            -1: 'red',
            0: 'gray',
            1: 'green'
        }

        for sentiment_value in [-1, 0, 1]:

            plt.plot(
                monthly_percentages.index,
                monthly_percentages[sentiment_value],
                marker='o',
                linestyle='-',
                label=sentiment_labels[sentiment_value],
                color=colors[sentiment_value]
            )

        plt.title('Monthly Sentiment Percentage Over Time')
        plt.xlabel('Month')
        plt.ylabel('Percentage of Comments (%)')
        plt.grid(True)
        plt.xticks(rotation=45)

        # Format dates on x-axis
        plt.gca().xaxis.set_major_formatter(
            mdates.DateFormatter('%Y-%m')
        )

        plt.gca().xaxis.set_major_locator(
            mdates.AutoDateLocator(maxticks=12)
        )

        plt.legend()
        plt.tight_layout()

        # Save graph to BytesIO
        img_io = io.BytesIO()

        plt.savefig(
            img_io,
            format='PNG'
        )

        img_io.seek(0)
        plt.close()

        return send_file(
            img_io,
            mimetype='image/png'
        )

    except Exception as e:

        app.logger.error(
            f"Error in /generate_trend_graph: {e}"
        )

        return jsonify({
            "error": f"Trend graph generation failed: {str(e)}"
        }), 500


if __name__ == '__main__':

    app.run(
        host='127.0.0.1',
        port=5000,
        debug=False
    )