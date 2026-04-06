from sentence_transformers import SentenceTransformer, util

class MediumProcessor:
    MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    def __init__(self):
        self.model = self.MODEL

        self.industry_weights = {
            "naics": 0.5,
            "offerings": 0.3,
            "desc": 0.2
        }

        self.niche_weights = {
            "offerings": 0.45,
            "desc": 0.35,
            "target_markets": 0.2
        }

        self.extra_weights = {
            "business_model": 0.4,
            "target_markets": 0.35,
            "desc": 0.25
        }

        self.final_weights = {
            "industry": 0.5,
            "niche": 0.3,
            "extra": 0.2
        }

    def weighted_score(self, scores: dict, weights: dict) -> float:
        active = {k: weights[k] for k, v in scores.items() if v is not None}
        if not active:
            return 0.0

        total_weight = sum(active.values())
        weighted_avg = sum(scores[k] * active[k] for k in active) / total_weight
        best_match = max(scores[k] for k in active)

        return 0.8 * weighted_avg + 0.2 * best_match

    def combine_final_scores(self, industry_score, niche_score = None, extra_score = None):
        parts = {
            "industry": industry_score,
            "niche": niche_score,
            "extra": extra_score
        }

        active_parts = {k: v for k, v in parts.items() if v is not None}
        if not active_parts:
            return 0.0

        active_weights = {k: self.final_weights[k] for k in active_parts}
        total_weight = sum(active_weights.values())

        return sum(active_parts[k] * active_weights[k] for k in active_parts) / total_weight

    def medium_process(self, candidates, industry, niche, extra):
        if not candidates or not industry:
            return candidates

        naics_list = [str(c.get("primary_naics_label") or "") for c in candidates]
        desc_list = [str(c.get("description") or "") for c in candidates]
        offerings_list = [", ".join(c.get("core_offerings", [])) if isinstance(c.get("core_offerings"), list) else "" for c in candidates]
        target_markets_list = [", ".join(c.get("target_markets", [])) if isinstance(c.get("target_markets"), list) else "" for c in candidates]
        business_model_list = [", ".join(c.get("business_model", [])) if isinstance(c.get("business_model"), list) else "" for c in candidates]

        naics_embs = self.model.encode(naics_list, convert_to_tensor = True)
        desc_embs = self.model.encode(desc_list, convert_to_tensor = True)
        offerings_embs = self.model.encode(offerings_list, convert_to_tensor = True)
        target_markets_embs = self.model.encode(target_markets_list, convert_to_tensor = True)
        business_model_embs = self.model.encode(business_model_list, convert_to_tensor = True)

        industry_emb = self.model.encode(industry, convert_to_tensor = True)
        industry_naics_scores = util.pytorch_cos_sim(industry_emb, naics_embs)[0]
        industry_desc_scores = util.pytorch_cos_sim(industry_emb, desc_embs)[0]
        industry_offerings_scores = util.pytorch_cos_sim(industry_emb, offerings_embs)[0]

        if niche:
            niche_emb = self.model.encode(niche, convert_to_tensor = True)
            niche_offerings_scores = util.pytorch_cos_sim(niche_emb, offerings_embs)[0]
            niche_desc_scores = util.pytorch_cos_sim(niche_emb, desc_embs)[0]
            niche_target_markets_scores = util.pytorch_cos_sim(niche_emb, target_markets_embs)[0]
        else:
            niche_offerings_scores = niche_desc_scores = niche_target_markets_scores = None

        if extra:
            extra_emb = self.model.encode(extra, convert_to_tensor=True)
            extra_business_model_scores = util.pytorch_cos_sim(extra_emb, business_model_embs)[0]
            extra_target_markets_scores = util.pytorch_cos_sim(extra_emb, target_markets_embs)[0]
            extra_desc_scores = util.pytorch_cos_sim(extra_emb, desc_embs)[0]
        else:
            extra_business_model_scores = extra_target_markets_scores = extra_desc_scores = None

        for i, comp in enumerate(candidates):
            industry_scores = {
                "naics": industry_naics_scores[i].item() if naics_list[i] else None,
                "offerings": industry_offerings_scores[i].item() if offerings_list[i] else None,
                "description": industry_desc_scores[i].item() if desc_list[i] else None
            }
            industry_score = self.weighted_score(industry_scores, self.industry_weights)

            niche_score = None
            if niche:
                niche_scores = {
                    "offerings": niche_offerings_scores[i].item() if offerings_list[i] else None,
                    "desc": niche_desc_scores[i].item() if desc_list[i] else None,
                    "target_markets": niche_target_markets_scores[i].item() if target_markets_list[i] else None
                }
                niche_score = self.weighted_score(niche_scores, self.niche_weights)

            extra_score = None
            if extra:
                extra_scores = {
                    "business_model": extra_business_model_scores[i].item() if business_model_list[i] else None,
                    "target_markets": extra_target_markets_scores[i].item() if target_markets_list[i] else None,
                    "desc": extra_desc_scores[i].item() if desc_list[i] else None
                }
                extra_score = self.weighted_score(extra_scores, self.extra_weights)

            semantic_score = self.combine_final_scores(industry_score, niche_score, extra_score)

            penalty = comp.get("penalty_1", 0)
            final_score = semantic_score - (penalty * 0.1)

            comp["score_details"] = {
                "industry_score": round(industry_score, 4),
                "niche_score": round(niche_score, 4) if niche_score is not None else None,
                "extra_score": round(extra_score, 4) if extra_score is not None else None
            }
            comp["semantic_score"] = round(semantic_score, 4)
            comp["final_ranking_score"] = round(final_score, 4)

        candidates.sort(key = lambda x: x.get("final_ranking_score", 0), reverse = True)
        return candidates