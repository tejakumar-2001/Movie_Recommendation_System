from django.http import Http404
from django.shortcuts import render

from . import services


def home(request):
    context = {
        "trending_movies": services.get_trending_movies(),
        "popular_movies": services.get_popular_movies(),
        "tmdb_connected": services.is_tmdb_configured(),
    }
    return render(request, "movies/home.html", context)


def search(request):
    query = request.GET.get("q", "").strip()
    results, nl_parsed = (
        services.smart_search_movies(query, include_providers=True)
        if query
        else ([], None)
    )
    context = {
        "query": query,
        "results": results,
        "nl_parsed": nl_parsed,
        "tmdb_connected": services.is_tmdb_configured(),
        "example_queries": [
            "Suggest action movies with comedy",
            "Best sci-fi movies after 2015",
            "Telugu action movies",
            "Movies like Interstellar",
            "Short horror movies rated above 6",
        ],
    }
    return render(request, "movies/search.html", context)


def movie_details(request, movie_id):
    movie = services.get_movie_details(movie_id)
    if not movie:
        raise Http404("Movie not found")
    context = {
        "movie": movie,
        "watch_providers": movie.get("watch_providers"),
        "tmdb_connected": services.is_tmdb_configured(),
    }
    return render(request, "movies/movie_details.html", context)


def recommendations(request):
    recs = services.get_ai_recommendations()
    return render(
        request,
        "movies/recommendations.html",
        {
            "recommendations": recs,
            "tmdb_connected": services.is_tmdb_configured(),
        },
    )


def mood_recommendations(request):
    selected_mood = request.GET.get("mood", "").strip()
    recs = services.get_mood_recommendations(selected_mood) if selected_mood else []
    context = {
        "moods": services.MOODS,
        "selected_mood": selected_mood,
        "recommendations": recs,
    }
    return render(request, "movies/mood_recommendations.html", context)


def chatbot(request):
    chat_history = list(request.session.get("chat_history", []))
    answer = None
    if request.method == "POST":
        message = request.POST.get("message", "").strip()
        if message:
            answer = services.get_chatbot_reply(message)
            chat_history.append({"role": "user", "message": message})
            chat_history.append({"role": "assistant", "message": answer})
            request.session["chat_history"] = chat_history[-20:]
    return render(
        request,
        "movies/chatbot.html",
        {"chat_history": chat_history, "answer": answer},
    )


def compare(request):
    movie1_query = request.GET.get("movie1", "").strip()
    movie2_query = request.GET.get("movie2", "").strip()
    compared_movies = []
    missing_movies = []

    for query in (movie1_query, movie2_query):
        if not query:
            continue
        matches = services.search_movies(query)
        if not matches:
            missing_movies.append(query)
            continue
        best = matches[0]
        details = services.get_movie_details(best["id"]) if best.get("id") else None
        compared_movies.append(details or best)

    higher_rated_id = None
    if len(compared_movies) == 2:
        r1 = compared_movies[0].get("vote_average") or 0
        r2 = compared_movies[1].get("vote_average") or 0
        if r1 > r2:
            higher_rated_id = compared_movies[0].get("id")
        elif r2 > r1:
            higher_rated_id = compared_movies[1].get("id")

    context = {
        "movie1": movie1_query,
        "movie2": movie2_query,
        "compared_movies": compared_movies,
        "missing_movies": missing_movies,
        "higher_rated_id": higher_rated_id,
        "tmdb_connected": services.is_tmdb_configured(),
    }
    return render(request, "movies/compare.html", context)
