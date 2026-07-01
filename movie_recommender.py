import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Create a simple movie dataset
movies = {
    'movie_id': [1, 2, 3, 4, 5, 6, 7, 8],
    'title': ['The Dark Knight', 'Inception', 'Interstellar', 'The Matrix', 
              'Dune', 'Gladiator', 'Titanic', 'Avatar'],
    'genres': ['Action Crime', 'Action Sci-Fi', 'Sci-Fi Drama', 'Action Sci-Fi',
               'Sci-Fi Drama', 'Action Drama', 'Romance Drama', 'Sci-Fi Action'],
    'rating': [9.0, 8.8, 8.6, 8.7, 8.0, 8.5, 7.8, 7.8]
}

df = pd.DataFrame(movies)
print("Our Movie Dataset:")
print(df)  
# Create a similarity matrix based on genres
vectorizer = TfidfVectorizer()
genre_vectors = vectorizer.fit_transform(df['genres'])
similarity_matrix = cosine_similarity(genre_vectors)

print("\nSimilarity Matrix (how similar movies are to each other):")
print(similarity_matrix)
# Function to recommend movies
def recommend_movies(movie_title, num_recommendations=3):
    movie_index = df[df['title'] == movie_title].index[0]
    similarity_scores = similarity_matrix[movie_index]
    
    # Get similar movies (excluding the input movie)
    similar_movies = []
    for idx, score in enumerate(similarity_scores):
        if idx != movie_index and score > 0:  # Only movies with some similarity
            similar_movies.append((idx, score, df.iloc[idx]['rating']))
    
    # Sort by similarity * rating (best of both worlds)
    similar_movies.sort(key=lambda x: x[1] * (x[2] / 10), reverse=True)
    
    top_indices = [movie[0] for movie in similar_movies[:num_recommendations]]
    return df.iloc[top_indices][['title', 'genres', 'rating']]
# Interactive recommendation system
print("\n" + "="*50)
print("🎬 NETFLIX-STYLE RECOMMENDATION SYSTEM")
print("="*50)

user_movie = input("\nWhich movie did you like? Enter title: ").strip()

try:
    recommendations = recommend_movies(user_movie, 3)
    print(f"\n✨ Because you liked '{user_movie}', you should watch:")
    print(recommendations)
except IndexError:
    print(f"❌ Movie '{user_movie}' not found in our database!")

# Save the model
import pickle

model_data = {
    'df': df,
    'similarity_matrix': similarity_matrix,
    'vectorizer': vectorizer
}

with open('recommendation_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("\n✅ Model saved as 'recommendation_model.pkl'")

