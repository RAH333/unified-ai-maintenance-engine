"""AI Corrective Maintenance (CM) Assistant using NLP over historical repair logs."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class CorrectiveMaintenanceAssistant:
    """Matches live fault symptoms to historical RCA logs to reduce MTTR."""

    def __init__(self, logs_csv_path: str):
        self.logs_df = pd.read_csv(logs_csv_path)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        corpus = (
            self.logs_df["asset_type"].fillna("")
            + " "
            + self.logs_df["symptom_description"].fillna("")
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def recommend_repair(self, symptom_query: str) -> dict:
        query_vec = self.vectorizer.transform([symptom_query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx])

        matched_row = self.logs_df.iloc[best_idx]
        return {
            "matched_log_id": matched_row["log_id"],
            "similarity_score": round(best_score, 2),
            "probable_root_cause": matched_row["root_cause"],
            "recommended_action": matched_row["corrective_action"],
            "required_spare_part": matched_row["spare_part_used"],
            "expected_mttr_mins": int(matched_row["mttr_mins"]),
        }
      
