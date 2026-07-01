# Netflix-Style Recommendation System

A content-based movie recommendation engine built with Python and scikit-learn.

## How It Works
- Analyzes movie genres using TF-IDF vectorization
- Calculates similarity between movies using cosine similarity
- **NEW**: Ranks recommendations by similarity × rating score
- Recommends movies similar to ones you like AND highly-rated

## Files
- `movie_recommender.py` - Main recommendation system (interactive)
- `load_model.py` - Load and use the saved model
- `recommendation_model.pkl` - Trained model

## Usage
```bash
py movie_recommender.py
```
Enter a movie title and get 3 recommendations!

## Tech Stack
- Python 3.14
- pandas, numpy, scikit-learn

## What I Learned
- Content-based filtering
- TF-IDF vectorization
- Cosine similarity for recommendations
- Model persistence with pickle