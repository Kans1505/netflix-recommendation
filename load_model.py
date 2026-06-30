import pickle
import pandas as pd

# Load the saved model
with open('recommendation_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

df = model_data['df']
similarity_matrix = model_data['similarity_matrix']

def recommend_from_saved_model(movie_title, num_recommendations=3):
    movie_index = df[df['title'] == movie_title].index[0]
    similarity_scores = similarity_matrix[movie_index]
    import numpy as np
    top_indices = np.argsort(similarity_scores)[::-1][1:num_recommendations+1]
    return df.iloc[top_indices][['title', 'genres', 'rating']]

# Test it
print("Testing saved model...")
print("\nIf you liked 'Avatar':")
print(recommend_from_saved_model('Avatar', 3))