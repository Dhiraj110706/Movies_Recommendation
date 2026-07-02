# Movie Recommendation System

A movie recommender app that combines a FastAPI backend with a Streamlit frontend. The project uses TMDb data for movie search, details, posters, and genre-based recommendations, while also loading a local TF-IDF model from pickled files for content-based movie recommendations.

## Project Overview

This project has two main parts:

- Backend API: built with FastAPI in [main.py](main.py)
- Frontend UI: built with Streamlit in [app.py](app.py)

The app allows users to:

- Search movies by title
- View movie details and posters
- Browse home feed categories from TMDb
- See TF-IDF-based similar movie suggestions
- See genre-based recommendations

## Tech Stack

- Python
- FastAPI
- Streamlit
- pandas, numpy, scipy, scikit-learn
- httpx
- python-dotenv

## Project Files

- [main.py](main.py) — FastAPI backend and recommendation logic
- [app.py](app.py) — Streamlit web interface
- [requirements.txt](requirements.txt) — Python dependencies
- [movies_metadata .csv](movies_metadata%20.csv) — source metadata used for the recommendation model
- [df.pkl](df.pkl), [indices.pkl](indices.pkl), [tfidf.pkl](tfidf.pkl), [tfidf_matrix.pkl](tfidf_matrix.pkl) — precomputed model artifacts

## Setup

1. Create and activate a virtual environment

   On Windows:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

3. Create a .env file in the project root with your TMDb API key

   ```env
   TMDB_API_KEY=your_tmdb_api_key_here
   ```

   You can get a free API key from the TMDb website.

## Run the Application

### Start the backend API

```bash
uvicorn main:app --reload
```

The API will be available at:

- http://127.0.0.1:8000/docs

### Start the Streamlit UI

In a separate terminal:

```bash
streamlit run app.py
```

Then open the URL shown by Streamlit in your browser.

## API Endpoints

The backend exposes endpoints such as:

- GET /health
- GET /home
- GET /tmdb/search
- GET /movie/id/{tmdb_id}
- GET /recommend/genre
- GET /movie/search

## Notes

- The app depends on the prebuilt pickle files for the local TF-IDF recommendation engine.
- If the pickle files are missing or corrupted, the recommendation feature may not work properly.
- The TMDb API key must be configured correctly for movie search and metadata fetching.

## License

This project is for educational and personal use.
