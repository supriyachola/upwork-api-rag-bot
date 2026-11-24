import unittest

from retrieval import BM25Index, hybrid_retrieve, reciprocal_rank_fusion, tokenize


class TokenizationTests(unittest.TestCase):
    def test_preserves_api_identifiers_and_indexes_parts(self):
        tokens = tokenize("The buyer_team__reference is a user_id")
        self.assertIn("buyer_team__reference", tokens)
        self.assertIn("buyer", tokens)
        self.assertIn("team", tokens)
        self.assertIn("reference", tokens)
        self.assertIn("user_id", tokens)
        self.assertIn("user", tokens)


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            "OAuth access token expires after 86400 seconds.",
            "The jobs endpoint accepts buyer_team__reference and freelancer_reference.",
            "HTTP 401 means the access token is invalid or expired.",
        ]
        self.index = BM25Index(self.docs)

    def test_exact_identifier_retrieves_parameter_document(self):
        ranked = self.index.ranked_indices("buyer_team__reference", top_k=2)
        self.assertEqual(ranked[0], 1)

    def test_semantically_related_keywords_retrieve_auth_documents(self):
        ranked = self.index.ranked_indices("expired access token", top_k=2)
        self.assertIn(ranked[0], (0, 2))

    def test_unknown_query_has_no_lexical_matches(self):
        self.assertEqual(self.index.ranked_indices("quantum banana", top_k=3), [])


class FusionTests(unittest.TestCase):
    def test_rrf_rewards_documents_present_in_both_lists(self):
        scores = reciprocal_rank_fusion([2, 0], [0, 2])
        self.assertGreater(scores[2], 0)
        self.assertEqual(scores[2], scores[0])

    def test_hybrid_fuses_lexical_and_dense_candidates(self):
        docs = [
            "OAuth token expiry is 86400 seconds.",
            "The jobs endpoint requires buyer_team__reference.",
            "HTTP 401 indicates invalid credentials.",
            "GraphQL response examples.",
        ]
        # Dense model ranks doc 0 first; BM25 should surface the exact identifier doc 1.
        results = hybrid_retrieve("buyer_team__reference parameter", docs, [0, 2], top_k=3)
        indices = [result.index for result in results]
        self.assertIn(1, indices)
        self.assertIn(0, indices)
        self.assertTrue(all(result.fused_score > 0 for result in results))

    def test_empty_and_invalid_dense_candidates_are_safe(self):
        docs = ["OAuth token expiry", "jobs endpoint parameters"]
        results = hybrid_retrieve("OAuth", docs, [-1, 100, 0, 0], top_k=5)
        self.assertEqual([r.index for r in results], [0])
        self.assertEqual(hybrid_retrieve("anything", [], [], top_k=3), [])


if __name__ == "__main__":
    unittest.main()
