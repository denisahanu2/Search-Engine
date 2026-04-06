from google import genai
import spacy
import re
import json
import os
from dotenv import load_dotenv

SYSTEM_PROMPT = """
You are a highly specialized Industrial Analysis & Supply Chain Expert.
Your task is to evaluate the relevance of a company to a specific complex business query.

EVALUATION CRITERIA:
1. ROLE ALIGNMENT: Prioritize companies whose role (Manufacturer, Supplier, Service Provider) matches the verbs in the query (e.g., if the user asks for "manufacturers", downrank "users" or "consultants").
2. ECOSYSTEM RELEVANCE: For tech/ecosystem queries (e.g., "using Shopify", "EV battery components"), look for deep integration or specific parts/services mentioned in the company description.
3. SEMANTIC MATCH: Distinguish between "related terms" and "actual matches" (Example: A company using electric trucks is NOT a manufacturer of EV battery components).

INPUT DATA:
- USER_QUERY: The original complex search request.
- COMPANY DATA: Naics Label, Description, Core Offerings, Business Model, and Target Markets of the candidate company.

OUTPUT FORMAT:
You must respond ONLY with a valid JSON object. do not include any conversational text, markdown blocks, or explanations outside the JSON.
Format:
{
    "score": <float between 0.0 and 1.0>,
    "reasoning": <a concise 1-sentence explanation of why this score was given, focusing on the logical fit>"
}
"""

class ComplexProcessor:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_md")

        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY")
        self.client = genai.Client(api_key = api_key)
        self.model_id = "models/gemini-flash-latest"

    def keywords_extraction(self, query: str):
        doc = self.nlp(query)
        keywords = set()

        for token in doc:
            if token.pos_ in ["NOUN", "ADJ", "PROPN", "VERB"] and not token.is_stop:
                keywords.add(token.text.lower())
                keywords.add(token.lemma_.lower())

        return list(keywords)

    def pre_filter(self, candidates, keywords):
        final_candidates = []

        for comp in candidates:
            naics = comp.get(("primary_naics_label") or"").lower()
            description = comp.get(("description") or "").lower()
            core_offerings = ", ".join(comp.get("core_offerings", [])) if isinstance(comp.get("core_offerings"), list) else ""
            business_model = ", ".join(comp.get("business_model", [])) if isinstance(comp.get("business_model"), list) else ""
            target_markets = ", ".join(comp.get("target_markets", [])) if isinstance(comp.get("target_markets"), list) else ""

            full_text = f"{naics} {description} {core_offerings.lower()} {business_model.lower()} {target_markets.lower()}"

            matches = 0
            for word in keywords:
                if re.search(rf"\b{re.escape(word)}\b", full_text):
                    matches += 1

            if matches >= 2:
                comp["match_count"] = matches
                final_candidates.append(comp)

        final_candidates.sort(key = lambda x: x["match_count"], reverse = True)
        return final_candidates[:25]

    def complex_process(self, candidates, query, keywords):
        shortlist = self.pre_filter(candidates, keywords)
        final_results = []

        for comp in shortlist:
            company_data = f"""
            Company: {comp.get("name")}
            Naics: {comp.get("primary_naics_label")}
            Description: {comp.get("description")}
            Offerings: {comp.get("core_offerings")}
            Target Markets: {comp.get("target_markets")}
            Business Model: {comp.get("business_model")}
            """

            prompt = f"{SYSTEM_PROMPT}\n\nUSER QUERY: {query}\n\nCOMPANY DATA:\n{company_data}"

            try:
                response = self.client.models.generate_content(
                    model = self.model_id,
                    contents = prompt
                )

                raw_text = getattr(response, "text", "") or ""

                if "```json" in raw_text:
                    raw_text = raw_text.split("```json")[1].split("```")[0].strip()

                result_data = json.loads(raw_text)
                comp["semantic_score"] = result_data.get("score", 0.0)
                comp["ai_reasoning"] = result_data.get("reasoning", "")

            except Exception as e:
                print(f"Error processing {comp.get('name')}: {e}")
                comp["semantic_score"] = 0.0
                comp["ai_reasoning"] = "AI Processing Error."

            penalty = comp.get("penalty_1", 0)
            comp["final_ranking_score"] = round(comp["semantic_score"] - (penalty * 0.1), 4)
            final_results.append(comp)

        final_results.sort(key = lambda x: x["final_ranking_score"], reverse = True)
        return final_results