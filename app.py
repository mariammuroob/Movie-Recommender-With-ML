import streamlit as st
import pandas as pd
import numpy as np
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load data
df = pd.read_csv("movies.csv")

# Display dataset size
st.sidebar.subheader("📊 Dataset Info")
st.sidebar.write(f"**Dataset Shape:** {df.shape[0]} movies × {df.shape[1]} features")

# Features
features = ['genres', "keywords", "title", "tagline", 'cast', 'director']
for feature in features:
    df[feature] = df[feature].fillna('')

# Combine features
combined_features = df['genres'] + ' ' + df['keywords'] + ' ' + df['title'] + ' ' + df['tagline'] + ' ' + df['cast'] + ' ' + df['director']

# Vectorize
vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(combined_features)
similarity = cosine_similarity(feature_vectors)

# Streamlit UI
st.title("🎬 Movie Recommender System")
st.write("**Built a movie recommendation system using TF-IDF & cosine similarity on {:,} movies dataset; deployed using Streamlit for real-time suggestions.**".format(df.shape[0]))

# Multi-movie search
st.subheader("🔍 Search by Movie(s)")
movie_input = st.text_area("Enter movie names (one per line for multiple movies):", 
                          placeholder="The Dark Knight\nInception\nPulp Fiction")

# Filters
st.sidebar.subheader("🎭 Filters")

# Genre filter (extract unique genres)
all_genres = []
for genre_str in df['genres']:
    if isinstance(genre_str, str):
        # Handle different genre formats (comma-separated, pipe-separated, etc.)
        if '|' in genre_str:
            all_genres.extend([g.strip() for g in genre_str.split('|')])
        elif ',' in genre_str:
            all_genres.extend([g.strip() for g in genre_str.split(',')])
        else:
            all_genres.append(genre_str.strip())

unique_genres = sorted(set([g for g in all_genres if g and g != '']))
selected_genres = st.sidebar.multiselect("Filter by Genre", options=unique_genres)

# Year filter (if release_year column exists)
if 'release_year' in df.columns:
    min_year = int(df['release_year'].min())
    max_year = int(df['release_year'].max())
    year_range = st.sidebar.slider("Release Year Range", min_year, max_year, (min_year, max_year))
else:
    year_range = None

if movie_input.strip():
    search_movies = [movie.strip() for movie in movie_input.split('\n') if movie.strip()]
    
    movie_indices = []
    found_movies = []
    
    for movie_name in search_movies:
        list_movies = df['title'].tolist()
        find_close_match = difflib.get_close_matches(movie_name, list_movies, n=1, cutoff=0.6)
        
        if find_close_match:
            close_match = find_close_match[0]
            index_of_movie = df[df.title == close_match].index[0]
            movie_indices.append(index_of_movie)
            found_movies.append(close_match)
    
    if movie_indices:
        st.success(f"Found {len(found_movies)} movie(s): {', '.join(found_movies)}")
        
        # Average similarity vectors for multiple movies
        if len(movie_indices) > 1:
            avg_similarity = np.mean([similarity[idx] for idx in movie_indices], axis=0)
        else:
            avg_similarity = similarity[movie_indices[0]]
        
        # Get similarity scores
        similarity_scores = list(enumerate(avg_similarity))
        sorted_similar_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        # Filter and display results
        st.subheader("Movies Suggested for You 🍿:")
        
        displayed_count = 0
        for i, movie in enumerate(sorted_similar_movies):
            if displayed_count >= 10:
                break
                
            index = movie[0]
            title_from_index = df.iloc[index]['title']
            similarity_score = movie[1]
            
            # Skip the input movies themselves
            if index in movie_indices:
                continue
            
            # Apply genre filter
            if selected_genres:
                movie_genres = str(df.iloc[index]['genres'])
                genre_match = any(genre in movie_genres for genre in selected_genres)
                if not genre_match:
                    continue
            
            # Apply year filter
            if year_range and 'release_year' in df.columns:
                movie_year = df.iloc[index]['release_year']
                if not (year_range[0] <= movie_year <= year_range[1]):
                    continue
            
            displayed_count += 1
            st.write(f"{displayed_count}. **{title_from_index}** (Similarity: {similarity_score:.3f})")
            
            # Show additional info on expander
            with st.expander("See details"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Genres:** {df.iloc[index]['genres']}")
                    if 'director' in df.columns:
                        st.write(f"**Director:** {df.iloc[index]['director']}")
                with col2:
                    if 'release_year' in df.columns:
                        st.write(f"**Year:** {int(df.iloc[index]['release_year'])}")
                    if 'vote_average' in df.columns:
                        st.write(f"**Rating:** {df.iloc[index]['vote_average']}")
        
        if displayed_count == 0:
            st.warning("No movies match your filters. Try adjusting them.")
    
    else:
        st.error("No movies found. Please check your input.")

# Single movie search (fallback)
st.subheader("🎯 Or search by single movie")
single_movie = st.text_input("Enter a single movie name:")

if single_movie and not movie_input.strip():
    list_movies = df['title'].tolist()
    find_close_match = difflib.get_close_matches(single_movie, list_movies, n=1, cutoff=0.6)
    
    if find_close_match:
        close_match = find_close_match[0]
        index_of_movie = df[df.title == close_match].index[0]
        similarity_scores = list(enumerate(similarity[index_of_movie]))
        sorted_similar_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        st.subheader("Movies Suggested for You 🍿:")
        
        displayed_count = 0
        for i, movie in enumerate(sorted_similar_movies):
            if displayed_count >= 10:
                break
                
            index = movie[0]
            title_from_index = df.iloc[index]['title']
            similarity_score = movie[1]
            
            # Skip the input movie itself
            if index == index_of_movie:
                continue
            
            # Apply genre filter
            if selected_genres:
                movie_genres = str(df.iloc[index]['genres'])
                genre_match = any(genre in movie_genres for genre in selected_genres)
                if not genre_match:
                    continue
            
            # Apply year filter
            if year_range and 'release_year' in df.columns:
                movie_year = df.iloc[index]['release_year']
                if not (year_range[0] <= movie_year <= year_range[1]):
                    continue
            
            displayed_count += 1
            st.write(f"{displayed_count}. **{title_from_index}** (Similarity: {similarity_score:.3f})")
        
        if displayed_count == 0:
            st.warning("No movies match your filters. Try adjusting them.")
    else:
        st.error("Movie not found. Try another one!")

# Footer
st.markdown("---")
st.caption("Built with Streamlit · Movie Recommendation System")