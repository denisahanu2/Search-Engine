from sentence_transformers import SentenceTransformer, util

class SimpleProcessor:
    MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    def __init__(self):
        self.model = self.MODEL
        self.weights = {
            "naics": 0.5,
            "offerings": 0.3,
            "desc": 0.2
        }

    def weighted_score(self, naics_score, offerings_score, desc_score, has_naics, has_offerings, has_desc):
        active_weights = {}
        if has_naics:
            active_weights["naics"] = self.weights["naics"]
        if has_offerings:
            active_weights["offerings"] = self.weights["offerings"]
        if has_desc:
            active_weights["desc"] = self.weights["desc"]

        if not active_weights:
            return 0.0

        total_weight = sum(active_weights.values())

        weighted_avg = 0.0
        if has_naics:
            weighted_avg += naics_score * active_weights["naics"]
        if has_offerings:
            weighted_avg += offerings_score * active_weights["offerings"]
        if has_desc:
            weighted_avg += desc_score * active_weights["desc"]

        weighted_avg /= total_weight
        best_match = max(naics_score, offerings_score, desc_score)

        return 0.8 * weighted_avg + 0.2 * best_match

    def simple_process(self, candidates, industry):
        if not candidates or not industry:
            return candidates

        naics_list = [str(c.get("primary_naics_label") or "") for c in candidates]
        desc_list = [str(c.get("description") or "") for c in candidates]
        offerings_list = [", ".join(c.get("core_offerings", [])) if isinstance(c.get("core_offerings"), list) else "" for c in candidates]

        query_emb = self.model.encode(industry, convert_to_tensor = True)
        naics_embs = self.model.encode(naics_list, convert_to_tensor = True)
        desc_embs = self.model.encode(desc_list, convert_to_tensor = True)
        offerings_embs = self.model.encode(offerings_list, convert_to_tensor = True)

        naics_scores = util.pytorch_cos_sim(query_emb, naics_embs)[0]
        desc_scores = util.pytorch_cos_sim(query_emb, desc_embs)[0]
        offerings_scores = util.pytorch_cos_sim(query_emb, offerings_embs)[0]

        for i, comp in enumerate(candidates):
            has_naics = bool(naics_list[i])
            has_offerings = bool(offerings_list[i])
            has_desc = bool(desc_list[i])

            sim_naics = naics_scores[i].item() if has_naics else 0.0
            sim_offerings = offerings_scores[i].item() if has_offerings else 0.0
            sim_desc = desc_scores[i].item() if has_desc else 0.0

            semantic_score = self.weighted_score(sim_naics, sim_offerings, sim_desc, has_naics, has_offerings, has_desc)

            comp["score_details"] = {
                "naics": round(sim_naics, 4),
                "offerings": round(sim_offerings, 4),
                "desc": round(sim_desc, 4)
            }
            comp["semantic_score"] = round(semantic_score, 4)

            penalty = comp.get("penalty_1", 0)
            comp["final_ranking_score"] = round(semantic_score - (penalty * 0.1), 4)

        candidates.sort(key = lambda x: x.get("final_ranking_score", 0), reverse = True)
        return candidates