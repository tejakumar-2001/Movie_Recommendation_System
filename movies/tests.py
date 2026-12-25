from django.test import TestCase
from django.urls import reverse

from . import services


class MoviePagesTests(TestCase):
    def test_tmdb_base_url_and_key_configured(self):
        self.assertEqual(services.TMDB_BASE_URL, "https://api.tmdb.org/3")
        self.assertTrue(services.is_tmdb_configured())

    def test_removed_pages_return_404(self):
        for path in ("/quiz/", "/dashboard/", "/watchlist/", "/favourites/"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)
        home_res = self.client.get(reverse("home"))
        self.assertEqual(home_res.status_code, 200)
        for label in ("Movie Quiz", "Dashboard", "Watchlist", "Favourites"):
            self.assertNotContains(home_res, label)

    def test_all_active_pages_render_ok(self):
        pages = [
            reverse("home"),
            reverse("search"),
            reverse("search") + "?q=Avengers",
            reverse("movie_details", args=[24428]),
            reverse("recommendations"),
            reverse("mood_recommendations"),
            reverse("mood_recommendations") + "?mood=thoughtful",
            reverse("chatbot"),
            reverse("compare"),
        ]
        for url in pages:
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200)

    def test_movie_details_shows_only_available_websites(self):
        # The Avengers (24428) IS available on JioHotstar & YouTube in IN, NOT Netflix.
        res = self.client.get(reverse("movie_details", args=[24428]))
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, "Where to watch")
        self.assertContains(res, "JioHotstar")
        self.assertContains(res, "YouTube")
        self.assertNotContains(res, "Netflix")
        self.assertNotContains(res, "Amazon Prime Video")
        self.assertNotContains(res, "Add to favourites")
        self.assertNotContains(res, "Add to watchlist")

    def test_movie_details_hides_where_to_watch_when_unavailable(self):
        # Avengers: Doomsday (1003596) has no streaming/rent/buy providers in IN yet.
        res = self.client.get(reverse("movie_details", args=[1003596]))
        self.assertEqual(res.status_code, 200)
        self.assertNotContains(res, "Where to watch")
        self.assertNotContains(res, "Netflix")
        self.assertNotContains(res, "JioHotstar")
        self.assertNotContains(res, "Amazon Prime Video")

    def test_search_shows_only_available_badges_no_generic_panel(self):
        res = self.client.get(reverse("search") + "?q=The+Avengers")
        self.assertEqual(res.status_code, 200)
        self.assertNotContains(res, "Auto-search legal platforms")
        self.assertContains(res, "See streaming")
        self.assertContains(res, "streamModal-24428")
        self.assertContains(res, "JioHotstar")
        self.assertNotContains(res, "movierulz", html=False)

    def test_natural_language_parser(self):
        p1 = services.parse_natural_language_query("Suggest action movies with comedy")
        self.assertTrue(p1["is_natural_language"])
        self.assertEqual(p1["genre_ids"], [28, 35])
        self.assertIn("Genres: Action + Comedy", p1["chips"])

        p2 = services.parse_natural_language_query("best hindi thriller after 2020")
        self.assertTrue(p2["is_natural_language"])
        self.assertEqual(p2["language"], "hi")
        self.assertEqual(p2["genre_ids"], [53])
        self.assertEqual(p2["date_gte"], "2021-01-01")
        self.assertEqual(p2["sort_by"], "vote_average.desc")

        p3 = services.parse_natural_language_query("movies like Interstellar")
        self.assertTrue(p3["is_natural_language"])
        self.assertEqual(p3["similar_title"], "interstellar")

        p4 = services.parse_natural_language_query("short horror movies rated above 7")
        self.assertTrue(p4["is_natural_language"])
        self.assertEqual(p4["genre_ids"], [27])
        self.assertEqual(p4["runtime_lte"], 100)
        self.assertEqual(p4["min_rating"], 7.0)

        p5 = services.parse_natural_language_query("Avengers")
        self.assertFalse(p5["is_natural_language"])

    def test_natural_language_search_page(self):
        res = self.client.get(reverse("search") + "?q=Suggest+action+movies+with+comedy")
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, "Natural Language Search")
        self.assertContains(res, "Genres: Action + Comedy")
        self.assertContains(res, "movie-card")

    def test_compare_side_by_side_and_missing_movie(self):
        res = self.client.get(reverse("compare") + "?movie1=Avengers&movie2=Interstellar")
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, "Interstellar")
        self.assertContains(res, "Runtime")
        self.assertContains(res, "Genres")
        self.assertContains(res, "Where to watch & details")

        missing_res = self.client.get(
            reverse("compare") + "?movie1=zzznonexistentmoviexyz999999&movie2=Interstellar"
        )
        self.assertEqual(missing_res.status_code, 200)
        self.assertContains(missing_res, "Could not find results for:")
        self.assertContains(missing_res, "Interstellar")

    def test_movie_details_404_for_unknown_id(self):
        response = self.client.get(reverse("movie_details", args=[999999999]))
        self.assertEqual(response.status_code, 404)

    def test_chatbot_post(self):
        response = self.client.post(
            reverse("chatbot"),
            {"message": "Recommend a smart sci-fi movie with a twist"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Assistant:")
