import os
import pickle
from typing import List,Dict,Any,Tuple,Optional

import numpy as np
import pandas as pd
import httpx
from fastapi import FastAPI , HTTPException , Query
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware  
from dotenv import load_dotenv 

# .env , cors configuration
load_dotenv()  # Load environment variables from .env file
TMDB_API_KEY = os.getenv("TMDB_API_KEY")  # Get the TMDb API key from environment variables

TMDB_DATABASE = 'https://api.themoviedb.org/3'
TMDB_IMG_500 = 'https://image.tmdb.org/t/p/w500'

if not TMDB_API_KEY:
    raise RuntimeError("TMDB_API_KEY is not set in the environment variables. Please set it in the .env file.")

app = FastAPI(title = 'Movie Recommendation System', description = 'A movie recommendation API', version = '1.0.0')

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)


# PATH and Global Variable configurations for data files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DF_PATH = os.path.join(BASE_DIR, 'df.pkl')
INDICES_PATH = os.path.join(BASE_DIR,  'indices.pkl')
TFIDF_PATH = os.path.join(BASE_DIR,  'tfidf.pkl')
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR,  'tfidf_matrix.pkl')


df: Optional[pd.DataFrame] = None
indices_obj :Any = None
tfidf_obj: Any = None
tfidf_matrix: Any = None

TITLE_TO_INDEX: Dict[str, int] = None

# MODELS

class TMDBMovieCard(BaseModel):
    tmdb_id : int
    title : str
    poster_url : Optional[str] = None
    release_date : Optional[str] = None
    vote_average : Optional[float] = None

class TMDBMovieDetails(BaseModel):
    tmdb_id : int
    title : str
    overview : Optional[str] = None
    release_date : Optional[str] = None
    poster_url : Optional[str] = None
    backdrop_url : Optional[str] = None
    genres : List[dict] = []

class TFIDFRecItem(BaseModel):
    title : str
    score : float
    tmdb : Optional[TMDBMovieCard] = None
    
class SearchBundleResponse(BaseModel):
    query : str
    movie_details : TMDBMovieDetails
    tfidf_recommendations : List[TFIDFRecItem] = []
    genre_recommendations : List[TMDBMovieCard] = []


# UTILITY FUNCTIONS
def _norm_title(title: str) -> str:
    """Normalize the title by converting to lowercase and stripping whitespace."""
    return title.lower().strip()


def make_img_url(path: Optional[str]) -> Optional[str]:
    """Construct the full image URL from the given path."""
    if path:
        return f"{TMDB_IMG_500}{path}"
    return None

async def tmdb_get(path:str , params:Dict[str,Any] = {}) -> Dict[str,Any]:
    """Make a GET request to the TMDb API."""
    """Safe TMDB GET 
    - Network Error -> 502
    - TMDB API Error -> 502 with details
    """
    q = dict(params)
    q['api_key'] = TMDB_API_KEY
    try:
        async with httpx.AsyncClient(timeout = 20) as client:
            r = await client.get(f"{TMDB_DATABASE}{path}", params = q)
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"TMDB request error: {type(e).__name__} |{str(e)}")
    
    return r.json()

async def tmdb_cards_from_results(results: List[dict],limit: int = 20) -> List[TMDBMovieCard]:
    """Convert TMDb API results to a list of TMDBMovieCard objects."""
    cards :List[TMDBMovieCard] =[]
    for result in (results or [])[:limit]:
        card = TMDBMovieCard(
            tmdb_id=int(result['id']),
            title=result.get('title'),
            poster_url=make_img_url(result.get('poster_path')),
            release_date=result.get('release_date'),
            vote_average=result.get('vote_average')
        )
        cards.append(card)
    return cards

async def tmdb_movie_details(movie_id: int) -> TMDBMovieDetails:
    """Fetch detailed information about a movie from TMDb."""
    data = await tmdb_get(f"/movie/{movie_id}", {"language": "en-US"})
    return TMDBMovieDetails(
        tmdb_id=data['id'],
        title=data.get('title') or "",
        overview=data.get('overview'),
        release_date=data.get('release_date'),
        poster_url=make_img_url(data.get('poster_path')),
        backdrop_url=make_img_url(data.get('backdrop_path')),
        genres=data.get('genres', []) or []
    )

async def tmdb_search_movies(query: str, page: int = 20) -> Dict[str, Any]:
    """Search for movies on TMDb by title."""
    return await tmdb_get("/search/movie", {"query": query, "language": "en-US", "page": 1, "include_adult": False})

async def tmdb_search_first(query: str) -> Optional[dict]:
    """Search for the first movie matching the query on TMDb and return its details."""
    data = await tmdb_search_movies(query)
    results = data.get('results', [])
    
    return results[0]  if results else None  # Return the first result if available

#HELPER FUNCTIONS

def build_title_to_index_map(indices: Any) -> Dict[str, int]:
    """
    indices.pkl can be :
    - dict(title -> index)
    - pandas Series (index = title , value = index)
    We normalize into TITLE_TO_INDEX dict(title -> index)
    """

    title_to_idx : Dict[str, int] ={}

    if isinstance(indices, dict):
        for title, idx in indices.items():
            title_to_idx[_norm_title(title)] = int(idx)
        return title_to_idx
    
    try:
        for title, idx in indices.items():
            title_to_idx[_norm_title(title)] = int(idx)
        return title_to_idx
    except Exception:
        raise RuntimeError('indices.pkl must be a dict or pandas Series with title as index and index as value')
    
def get_local_idx_by_title(title: str) -> int:
    """Get the local index of a movie by its title."""
    global TITLE_TO_INDEX
    if TITLE_TO_INDEX is None:
        raise HTTPException(status_code=500, detail="TF-IDF index map not initialized.")
    key = _norm_title(title)
    if key in TITLE_TO_INDEX:
        return  int(TITLE_TO_INDEX[key])
    raise HTTPException(status_code=404, detail=f"Movie title '{title}' not found in local dataset.")

def tfidf_recommend_titles(query_title: str, top_n: int = 10) -> List[Tuple[str, float]]:
    """Get TF-IDF recommendations based on the query title."""
    global df, tfidf_matrix
    if df is None or tfidf_matrix is None:
        raise HTTPException(status_code=500, detail="TF-IDF model not initialized.")
    
    try:
        idx = get_local_idx_by_title(query_title)
    except HTTPException as e:
        raise e

    qv = tfidf_matrix[idx]
    scores = (tfidf_matrix @ qv.T).toarray().flatten()

    order = np.argsort(-scores)

    out : List[Tuple[str, float]] = []
    for i in order:
        if int(i) == int(idx):
            continue  # Skip the query movie itself
        try :
            title_i = str(df.iloc[int(i)]['title'])
        except Exception:
            continue
        out.append((title_i, float(scores[int(i)])))
        if len(out) >= top_n:
            break
    return out


async def attach_tmdb_card_by_title(title: str) -> Optional[TMDBMovieCard]:
    """Attach TMDb movie card information to a given title."""
    try:
        m = await tmdb_search_first(title)
        if not m:
            return None
        return TMDBMovieCard(
            tmdb_id=int(m['id']),
            title=m.get('title') or title,
            poster_url=make_img_url(m.get('poster_path')),
            release_date=m.get('release_date'),
            vote_average=m.get('vote_average')
        )
    except Exception:
        return None

#STARTUP EVENT TO LOAD PICKLES
@app.on_event("startup")
def load_pickles():
    """Load the pickled data files into memory on startup."""
    global df, indices_obj, tfidf_obj, tfidf_matrix, TITLE_TO_INDEX

    try:
        with open(DF_PATH, 'rb') as f:
            df = pickle.load(f)
        with open(INDICES_PATH, 'rb') as f:
            indices_obj = pickle.load(f)
        with open(TFIDF_PATH, 'rb') as f:
            tfidf_obj = pickle.load(f)
        with open(TFIDF_MATRIX_PATH, 'rb') as f:
            tfidf_matrix = pickle.load(f)

        TITLE_TO_INDEX = build_title_to_index_map(indices_obj)

        if df is None or indices_obj is None or tfidf_obj is None or tfidf_matrix is None:
            raise RuntimeError("One or more pickled data files failed to load properly.")
    except Exception as e:
        raise RuntimeError(f"Failed to load pickled data: {e}")


#Routes
@app.get("/health", tags=["Health Check"])
async def health_check():
    """Health check endpoint to verify that the API is running."""
    return {"status": "ok", "message": "Movie Recommendation API is running."}


# ---------- HOME FEED (TMDB) ----------
@app.get("/home", response_model=List[TMDBMovieCard])
async def home(
    category: str = Query("popular"),
    limit: int = Query(24, ge=1, le=50),
):
    """
    Home feed for Streamlit (posters).
    category:
      - trending (trending/movie/day)
      - popular, top_rated, upcoming, now_playing  (movie/{category})
    """
    try:
        if category == "trending":
            data = await tmdb_get("/trending/movie/day", {"language": "en-US"})
            return await tmdb_cards_from_results(data.get("results", []), limit=limit)

        if category not in {"popular", "top_rated", "upcoming", "now_playing"}:
            raise HTTPException(status_code=400, detail="Invalid category")

        data = await tmdb_get(f"/movie/{category}", {"language": "en-US", "page": 1})
        return await tmdb_cards_from_results(data.get("results", []), limit=limit)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Home route failed: {e}")


# ---------- TMDB KEYWORD SEARCH (MULTIPLE RESULTS) ----------
@app.get("/tmdb/search")
async def tmdb_search(
    query: str = Query(..., min_length=1),
    page: int = Query(1, ge=1, le=10),
):
    """
    Returns RAW TMDB shape with 'results' list.
    Streamlit will use it for:
      - dropdown suggestions
      - grid results
    """
    return await tmdb_search_movies(query=query, page=page)


# ---------- MOVIE DETAILS (SAFE ROUTE) ----------
@app.get("/movie/id/{tmdb_id}", response_model=TMDBMovieDetails)
async def movie_details_route(tmdb_id: int):
    return await tmdb_movie_details(tmdb_id)


# ---------- GENRE RECOMMENDATIONS ----------
@app.get("/recommend/genre", response_model=List[TMDBMovieCard])
async def recommend_genre(
    tmdb_id: int = Query(...),
    limit: int = Query(18, ge=1, le=50),
):
    """
    Given a TMDB movie ID:
    - fetch details
    - pick first genre
    - discover movies in that genre (popular)
    """
    details = await tmdb_movie_details(tmdb_id)
    if not details.genres:
        return []

    genre_id = details.genres[0]["id"]
    discover = await tmdb_get(
        "/discover/movie",
        {
            "with_genres": genre_id,
            "language": "en-US",
            "sort_by": "popularity.desc",
            "page": 1,
        },
    )
    cards = await tmdb_cards_from_results(discover.get("results", []), limit=limit)
    return [c for c in cards if c.tmdb_id != tmdb_id]


# ---------- TF-IDF ONLY (debug/useful) ----------
@app.get("/recommend/tfidf")
async def recommend_tfidf(
    title: str = Query(..., min_length=1),
    top_n: int = Query(10, ge=1, le=50),
):
    recs = tfidf_recommend_titles(title, top_n=top_n)
    return [{"title": t, "score": s} for t, s in recs]


# ---------- BUNDLE: Details + TF-IDF recs + Genre recs ----------
@app.get("/movie/search", response_model=SearchBundleResponse)
async def search_bundle(
    query: str = Query(..., min_length=1),
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    """
    This endpoint is for when you have a selected movie and want:
      - movie details
      - TF-IDF recommendations (local) + posters
      - Genre recommendations (TMDB) + posters

    NOTE:
    - It selects the BEST match from TMDB for the given query.
    - If you want MULTIPLE matches, use /tmdb/search
    """
    best = await tmdb_search_first(query)
    if not best:
        raise HTTPException(
            status_code=404, detail=f"No TMDB movie found for query: {query}"
        )

    tmdb_id = int(best["id"])
    details = await tmdb_movie_details(tmdb_id)

    # 1) TF-IDF recommendations (never crash endpoint)
    tfidf_items: List[TFIDFRecItem] = []

    recs: List[Tuple[str, float]] = []
    try:
        # try local dataset by TMDB title
        recs = tfidf_recommend_titles(details.title, top_n=tfidf_top_n)
    except Exception:
        # fallback to user query
        try:
            recs = tfidf_recommend_titles(query, top_n=tfidf_top_n)
        except Exception:
            recs = []

    for title, score in recs:
        card = await attach_tmdb_card_by_title(title)
        tfidf_items.append(TFIDFRecItem(title=title, score=score, tmdb=card))

    # 2) Genre recommendations (TMDB discover by first genre)
    genre_recs: List[TMDBMovieCard] = []
    if details.genres:
        genre_id = details.genres[0]["id"]
        discover = await tmdb_get(
            "/discover/movie",
            {
                "with_genres": genre_id,
                "language": "en-US",
                "sort_by": "popularity.desc",
                "page": 1,
            },
        )
        cards = await tmdb_cards_from_results(
            discover.get("results", []), limit=genre_limit
        )
        genre_recs = [c for c in cards if c.tmdb_id != details.tmdb_id]

    return SearchBundleResponse(
        query=query,
        movie_details=details,
        tfidf_recommendations=tfidf_items,
        genre_recommendations=genre_recs,
    )