import json

class LocalSearchEngine:
    def __init__(self, file_path):
        self.file_path = file_path

    def match_filters(self, company, filters):
        penalty = 0

        if filters["location"]["value"]:
            target_loc = filters["location"]["value"].lower()

            loc_signals = [
                str(company.get("country_name") or "").lower(),
                str(company.get("region_name") or "").lower(),
                str(company.get("town") or "").lower(),
                str(company.get("country_code") or "").lower()
            ]

            regions = company.get("regions_from_country") or []
            loc_signals.extend([r.lower() for r in regions])

            if not any(target_loc in s for s in loc_signals):
                return False, 0

        if filters["revenue"]["value"]:
            target_revenue = filters["revenue"]["value"]
            comp_revenue = company.get("revenue")

            if comp_revenue:
                if not self.compare_op(comp_revenue, filters["revenue"]["operator"], target_revenue):
                    return False, 0
            else:
                penalty += 1

        if filters["employees"]["value"]:
            target_employees = filters["employees"]["value"]
            comp_employees = company.get("employee_count")

            if comp_employees:
                if not self.compare_op(comp_employees, filters["employees"]["operator"], target_employees):
                    return False, 0
            else:
                penalty += 1

        if filters["founded_year"]["value"]:
            target_year = filters["founded_year"]["value"]
            comp_year = company.get("year_founded")

            if comp_year:
                if not self.compare_op(comp_year, filters["founded_year"]["operator"], target_year):
                    return False, 0
            else:
                penalty += 1

        if filters["is_public"]["value"] is not None:
            target_is_public = filters["is_public"]["value"]
            comp_is_public = company.get("is_public")

            if comp_is_public is not None:
                if comp_is_public != target_is_public:
                    return False, 0
            else:
                penalty += 1

        return True, penalty

    def compare_op(self, val1, operator, val2):
        try:
            v1, v2 = float(val1), float(val2)
            if operator == ">": return v1 > v2
            if operator == ">=": return v1 >= v2
            if operator == "<": return v1 < v2
            if operator == "<=": return v1 <= v2
            if operator == "==": return v1 == v2
        except (TypeError, ValueError):
            return False
        return False

    def search(self, parsed_data):
        candidates = []
        filters = parsed_data["filters"]

        with open(self.file_path, "r", encoding = "utf-8") as f:
            for line in f:
                company = json.loads(line)
                is_match, penalty = self.match_filters(company, filters)


                if is_match:
                    company["penalty_1"] = penalty
                    candidates.append(company)

        candidates.sort(key = lambda x: x["penalty_1"])

        return candidates