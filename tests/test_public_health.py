import unittest

from api.public_health import build_public_health


class FakeModel:
    classes_ = [0, 1, 2, 3, 4]


class FakeVectorizer:
    vocabulary_ = {"helpful": 0, "crash": 1, "feature": 2}


class FakeLabelEncoder:
    classes_ = ["Bug", "Feature", "Negative", "Positive", "Spam"]


class PublicHealthTests(unittest.TestCase):
    def test_reports_artifact_shape_without_claiming_model_quality(self):
        payload = build_public_health(FakeModel(), FakeVectorizer(), FakeLabelEncoder())

        self.assertEqual(payload["status"], "healthy")
        self.assertIs(payload["model"]["ready"], True)
        self.assertEqual(payload["model"]["classCount"], 5)
        self.assertEqual(payload["model"]["featureCount"], 3)
        self.assertIs(payload["evaluation"]["humanValidated"], False)

    def test_degrades_when_serving_artifacts_are_missing(self):
        payload = build_public_health(None, None, None)

        self.assertEqual(payload["status"], "degraded")
        self.assertIs(payload["model"]["ready"], False)


if __name__ == "__main__":
    unittest.main()
