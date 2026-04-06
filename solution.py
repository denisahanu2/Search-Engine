import json
import pandas as pd
from complex_processor import ComplexProcessor
from database_matcher import LocalSearchEngine
from medium_processor import MediumProcessor
from query_parser import QueryParser, QueryRouter
from simple_processor import SimpleProcessor
from preprocessing import primary_naics_normalization, secondary_naics_normalization, address_normalization, lists_normalization

def run_test(query_string, file_path, df):

    print(f"TEST QUERY: {query_string}\n")

    parser = QueryParser(query_string)
    parsed_data = parser.parse()

    router = QueryRouter(parsed_data)
    route = router.get_route()

    industry = parsed_data["filters"]["industry"]["value"]
    niche = None
    extra = None
    for signal in parsed_data.get("unparsed_signals", []):
        if signal.get("type") == "niche_details":
            niche = signal.get("value")
        elif signal.get("type") == "extra_info":
            extra = signal.get("value")

    print(f"ROUTE: {route.upper()} | DETECTED INDUSTRY: {industry}\n")

    engine = LocalSearchEngine(file_path)
    candidates = engine.search(parsed_data)

    filters = parsed_data.get("filters", {})
    has_filters = any(f.get("value") is not None and str(f.get("value")).strip() != ""
                      for f in filters.values() if isinstance(f, dict))

    if not candidates or len(candidates) == 0:
        if route == "SIMPLE":
            print("No matching results found.")
            return []
        elif has_filters:
            print("No candidates found for applied filters.")
            return []
        else:
            print("No filters detected. Using all companies from database.")
            candidates = df.to_dict(orient = "records")

    if route == "SIMPLE":
        processor = SimpleProcessor()
        results = processor.simple_process(candidates, industry)
    elif route == "MEDIUM":
        processor = MediumProcessor()
        results = processor.medium_process(candidates, industry, niche, extra)
    else:
        processor = ComplexProcessor()
        keywords = processor.keywords_extraction(query_string)
        results = processor.complex_process(candidates, query_string, keywords)

    print(f"FINAL RESULTS (Top {min(5, len(results))}):\n")
    header = f"{'Company name':<25} | {'Penalty':<7} | {'Semantic':<10} | {'Final score':<12} | {'Sursa match'}"
    print(header)
    print()

    for res in results[:5]:
        name = res.get("operational_name") or "Unknown"
        penalty = res.get("penalty_1", 0)
        sem_score = res.get("semantic_score", 0)
        final_score = res.get("final_ranking_score", 0)

        details = res.get("score_details", {})
        best_source = "N/A"
        if details:
            best_source = max(details, key = details.get)

        print(f"{name:<25} | {penalty:<7} | {sem_score:<10.4f} | {final_score:<12.4f} | {best_source}")

    with open("search_results.json", "w", encoding = "utf-8") as f:
        json.dump(results, f, indent = 4, ensure_ascii = False)

    return results

if __name__ == "__main__":
    df = pd.read_json("data/companies.jsonl", lines=True)

    df = address_normalization(df)
    df = primary_naics_normalization(df)
    df = secondary_naics_normalization(df)
    df = lists_normalization(df)

    normalized_path = "data/companies_normalized.jsonl"
    df.to_json(normalized_path, orient = "records", lines = True)

    all_queries_report = []

    queries = [
        "Logistic companies in Romania",
        "Food and beverage manufacturers in France",
        "B2B SaaS companies providing HR solutions in Europe",
        "Public software companies with more than 1,000 employees.",
        "Companies that manufacture or supply critical components for electric vehicle battery production"
    ]

    for q in queries:
        current_results = run_test(q, normalized_path, df)

        all_queries_report.append({
            "query": q,
            "results_count": len(current_results),
            "data":current_results
        })

    with open("final_report.json", "w", encoding = "utf-8") as f:
        json.dump(all_queries_report, f, indent = 4, ensure_ascii = False)