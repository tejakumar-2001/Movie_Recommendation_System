from django.contrib import admin
from .models import Favourite, MovieRating, Watchlist


@admin.register(Favourite)
class FavouriteAdmin(admin.ModelAdmin):
    list_display = ("movie_title", "movie_id", "user", "created_at")
    search_fields = ("movie_title",)


@admin.register(Watchlist)
class WatchlistAdmin(admin.ModelAdmin):
    list_display = ("movie_title", "movie_id", "user", "created_at")
    search_fields = ("movie_title",)


@admin.register(MovieRating)
class MovieRatingAdmin(admin.ModelAdmin):
    list_display = ("movie_title", "rating", "user", "created_at")
    search_fields = ("movie_title",)
