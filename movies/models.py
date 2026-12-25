from django.conf import settings
from django.db import models


class Favourite(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="favourite_movies",
    )
    session_key = models.CharField(max_length=40, blank=True, default="", db_index=True)
    movie_id = models.IntegerField()
    movie_title = models.CharField(max_length=255)
    poster_path = models.CharField(max_length=255, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.movie_title


class Watchlist(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="watchlist_movies",
    )
    session_key = models.CharField(max_length=40, blank=True, default="", db_index=True)
    movie_id = models.IntegerField()
    movie_title = models.CharField(max_length=255)
    poster_path = models.CharField(max_length=255, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.movie_title


class MovieRating(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="movie_ratings",
    )
    session_key = models.CharField(max_length=40, blank=True, default="", db_index=True)
    movie_id = models.IntegerField()
    movie_title = models.CharField(max_length=255)
    rating = models.PositiveSmallIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.movie_title} ({self.rating}/10)"
