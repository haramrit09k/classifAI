import unittest

from fastapi.testclient import TestClient

from api.main import app


class HomeRouteTests(unittest.TestCase):
    def test_home_page_renders(self):
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])


if __name__ == "__main__":
    unittest.main()
