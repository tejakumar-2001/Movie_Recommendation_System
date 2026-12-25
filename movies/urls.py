from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("search/", views.search, name="search"),
    path("movie/<int:movie_id>/", views.movie_details, name="movie_details"),
    path("recommendations/", views.recommendations, name="recommendations"),
    path("mood/", views.mood_recommendations, name="mood_recommendations"),
    path("chatbot/", views.chatbot, name="chatbot"),
    path("compare/", views.compare, name="compare"),
]
