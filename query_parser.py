import spacy
import re
from preprocessing import (
    build_known_locations_set,
    normalize_location_name,
    get_country_code_from_name
)

nlp = spacy.load("en_core_web_md")

class QueryParser:

    COMPARATIVE_PATTERNS = [
        (re.compile(r"\b(more than|over|above|greater than|larger than)\b", re.I), ">"),
        (re.compile(r"\b(at least|minimum of|no less than)\b", re.I), ">="),
        (re.compile(r"\b(less than|under|below|fewer than|smaller than)\b", re.I), "<"),
        (re.compile(r"\b(at most|no more than|up to)\b", re.I), "<="),
        (re.compile(r"\b(after)\b", re.I), ">"),
        (re.compile(r"\b(before)\b", re.I), "<")
    ]

    POSSIBLE_NOUNS = ["company", "firm", "startup", "manufacturer", "provider", "developer"]

    def __init__(self, query):
        self.doc = nlp(query)
        self.text_query = query.lower()

        self.known_locations = build_known_locations_set()

        self.filters = {
            "location": {"value": None, "country_code": None,"confidence": 0.00, "raw_text": None},
            "founded_year": {"value": None, "operator": "==", "confidence": 0.00, "raw_text": None},
            "revenue": {"value": None, "operator": "==", "confidence": 0.00, "raw_text": None},
            "employees": {"value": None, "operator": "==", "confidence": 0.00, "raw_text": None},
            "is_public": {"value": None, "confidence": 0.00},
            "industry": {"value": None, "confidence": 0.00}
        }

        self.extracted_fields = set()

        self.unparsed_signals = []

    def clean_numeric(self, text) -> int | None:
        nums = re.findall(r'\d+', text.replace(',', ''))
        return int("".join(nums)) if nums else None

    def extract_operator(self, span_text: str, default: str = "==") -> str:
        for pattern, operator in self.COMPARATIVE_PATTERNS:
            if pattern.search(span_text):
                return operator
        return default

    def extract_number_with_multiplier(self, text: str) -> int | None:
        text_l = text.lower().replace(",", "").strip()

        match = re.search(r"(\d+(?:\.\d+)?)", text_l)
        if not match:
            return None

        value = float(match.group(1))

        if re.search(r"\b(billion|bn|b)\b", text_l):
            value *= 1_000_000_000
        elif re.search(r"\b(million|mn|m)\b", text_l):
            value *= 1_000_000
        elif re.search(r"\b(thousand|k)\b", text_l):
            value *= 1_000

        return int(value)

    def token_window_text(self, start: int, end: int, left: int = 2, right: int = 2) -> str:
        s = max(0, start - left)
        e = min(len(self.doc), end + right)
        return self.doc[s:e].text.lower()

    def is_consumed(self, t):
        t_low = t.text.lower().strip()
        t_lemma = t.lemma_.lower().strip()

        if t_low in self.extracted_fields or t_lemma in self.extracted_fields:
            return True

        for phrase in self.extracted_fields:
            if t_low in phrase or t_lemma in phrase:
                return True

        return False

    def clean_connectors(self, text):
        text = re.sub(r"^(with|in|for|to|from|at|by|of)\b\s*", "", text, flags=re.I)
        text = re.sub(r"\s*\b(with|in|for|to|from|at|by|of)$", "", text, flags=re.I)
        return text.strip()

    def parse_location(self) -> None:
        candidates = []

        for loc in self.known_locations:
            match = re.search(rf"\b{re.escape(loc)}\b", self.text_query, re.I)
            if match:
                candidates.append({
                    "value": normalize_location_name(loc),
                    "country_code": get_country_code_from_name(normalize_location_name(loc)),
                    "confidence": 0.95,
                    "raw_text": match.group(0),
                })

        for ent in self.doc.ents:
            if ent.label_ in ["GPE", "LOC"]:
                candidates.append({
                    "value": normalize_location_name(ent.text),
                    "confidence": 0.75,
                    "raw_text": ent.text
                })

        if candidates:
            best_match = sorted(candidates, key=lambda x: x["confidence"], reverse=True)[0]
            self.filters["location"] = best_match

            raw_text = best_match.get("raw_text")
            if raw_text:
                self.extracted_fields.add(raw_text.lower())

    def parse_founded_year(self) -> None:
        candidates = []

        match = re.search(r"\b(founded|established|started)\s+(after|before|in|since)?\s*(\d{4})\b", self.text_query, re.I)

        if match:
            span = match.group(0)
            year = int(match.group(3))
            operator = self.extract_operator(span)

            if re.search(f"\bin\b", span, re.I):
                operator = "=="
            elif re.search(r"\bsince\b", span, re.I):
                operator = ">="

            candidates.append({
                "value": year,
                "operator": operator,
                "confidence": 0.95,
                "raw_text": span
            })

        for ent in self.doc.ents:
            if ent.label_ == "DATE":
                year_match = re.search(r"\b(\d{4})\b", ent.text)
                if year_match:
                    context = self.token_window_text(ent.start, ent.end, left = 5, right = 3)
                    context_lower = context.lower()
                    if any(term in context_lower for term in ["founded", "established", "started"]):
                        candidates.append({
                            "value": int(year_match.group()),
                            "operator": self.extract_operator(context),
                            "confidence": 0.75,
                            "raw_text": context.strip()
                        })

        if candidates:
            best_match = sorted(candidates, key=lambda x: x["confidence"], reverse=True)[0]
            self.filters["founded_year"] = best_match

            raw_text = best_match.get("raw_text")
            if raw_text:
                self.extracted_fields.add(raw_text.lower())

    def parse_revenue(self) -> None:
        candidates = []

        patterns = [
            r"(revenue|sales|turnover)\s+(over|above|more than|under|below|less than|at least|at most)?\s*\$?\s*[\d,.]+(?:\s*(?:million|billion|thousand|m|b|k))?",
            r"(over|above|more than|under|below|less than|at least|at most)\s*\$?\s*[\d,.]+(?:\s*(?:million|billion|thousand|m|b|k))?\s*(in\s*)?(revenue|sales|turnover)"
        ]

        for pattern in patterns:
            match = re.search(pattern, self.text_query, re.I)
            if match:
                span = match.group(0)
                value = self.extract_number_with_multiplier(span)
                if value is not None:
                    candidates.append({
                        "value": value,
                        "operator": self.extract_operator(span),
                        "confidence": 0.95,
                        "raw_text": span
                    })

        for ent in self.doc.ents:
            if ent.label_ == "MONEY":
                context = self.token_window_text(ent.start, ent.end)
                context_lower = context.lower()
                if any(term in context_lower for term in ["revenue", "sales", "turnover"]):
                    value = self.extract_number_with_multiplier(ent.text)
                    if value is not None:
                        candidates.append({
                            "value": value,
                            "operator": self.extract_operator(context),
                            "confidence": 0.75,
                            "raw_text": context.strip()
                        })

        if candidates:
            best_match = sorted(candidates, key=lambda x: x["confidence"], reverse=True)[0]
            self.filters["revenue"] = best_match

            raw_text = best_match.get("raw_text")
            if raw_text:
                self.extracted_fields.add(raw_text.lower())

    def parse_employees(self) -> None:
        candidates = []

        patterns = [
            r"(more than|over|above|under|below|less than|fewer than|at least|at most)?\s*[\d,]+(?:\s*(?:k|thousand))?\s*(employees|employee|people|staff|workers|headcount)",
            r"(employees|employee|people|staff|workers|headcount)\s+(more than|over|above|under|below|less than|fewer than|at least|at most)?\s*[\d,]+(?:\s*(?:k|thousand))?"
        ]

        for pattern in patterns:
            match = re.search(pattern, self.text_query, re.I)
            if match:
                span = match.group(0)
                value = self.extract_number_with_multiplier(span)
                if value is not None:
                    candidates.append({
                        "value": value,
                        "operator": self.extract_operator(span),
                        "confidence": 0.95,
                        "raw_text": span
                    })

        for ent in self.doc.ents:
            if ent.label_ in ["CARDINAL", "QUANTITY"]:
                context  = self.token_window_text(ent.start, ent.end, left = 3, right = 3)
                context_lower = context.lower()
                if any(term in context_lower for term in ["employee", "employees", "people", "staff", "workers", "headcount"]):
                    value = self.extract_number_with_multiplier(context)
                    if value is not None:
                        candidates.append({
                            "value": value,
                            "operator": self.extract_operator(context),
                            "confidence": 0.75,
                            "raw_text": context.strip()
                        })

        if candidates:
            best_match = sorted(candidates, key=lambda x: x["confidence"], reverse=True)[0]
            self.filters["employees"] = best_match

            raw_text = best_match.get("raw_text")
            if raw_text:
                self.extracted_fields.add(raw_text.lower())

    def parse_public_status(self) -> None:
        public_keywords = {"public", "listed", "traded"}
        private_keywords = {"private", "privately"}

        for token in self.doc:
            t_low = token.lower_
            if t_low in public_keywords or t_low in private_keywords:
                window = self.doc[max(0, token.i - 2):token.i]
                is_negated = any(t.dep_ == "neg" or t.lower_ in ["not", "non", "un"] for t in window)

                if t_low in public_keywords:
                    value = not is_negated
                elif t_low in private_keywords:
                    value = is_negated
                else:
                    value = None

                self.filters["is_public"] = {
                    "value": value,
                    "confidence": 0.95
                }
                return

    def parse_industry(self) -> None:
        for token in self.doc:
            if token.pos_ == "NOUN" and (token.dep_ == "ROOT" or token.lemma_ in self.POSSIBLE_NOUNS):
                modifiers = []

                for child in token.children:
                    if child.dep_ in ["compound", "amod", "nmod", "conj"] and child.pos_ in ["NOUN", "ADJ"]:
                        for sub_child in child.subtree:
                            if sub_child.pos_ in ["NOUN", "ADJ"] and sub_child != token and not self.is_consumed(sub_child):
                                modifiers.append(sub_child)

                if modifiers:
                    industry_tokens = sorted(set(modifiers), key = lambda x: x.i)
                    value = " ".join(t.text for t in industry_tokens if t.lower_ not in ["public", "private", "listed"]).strip()

                    if value:
                        self.filters["industry"] = {
                            "value": value,
                            "confidence": 0.85
                        }

                        self.extracted_fields.add(value.lower())
                        self.extracted_fields.add(token.text.lower())
                        self.extracted_fields.add(token.lemma_.lower())

        for token in self.doc:
            if token.dep_ in ["prep", "acl", "advcl", "relcl"] or token.pos_ == "VERB":
                if self.is_consumed(token):
                    continue

                niche_tokens = []
                for t in token.subtree:
                    if t.i >= token.i and t.pos_ != "NUM" and not self.is_consumed(t) and not t.is_punct:
                        niche_tokens.append(t.text)

                if niche_tokens and len(niche_tokens) > 2:
                    niche_text = " ".join(niche_tokens).strip()
                    niche_text = self.clean_connectors(niche_text)
                    if not any(s["value"] == niche_text for s in self.unparsed_signals):
                        self.unparsed_signals.append({
                            "type": "niche_details",
                            "value": niche_text
                        })
                        self.extracted_fields.add(niche_text.lower())
        return

    def parse_remaining_signals(self) -> None:
        remaining_tokens = []
        for token in self.doc:
            if not self.is_consumed(token) and not token.is_stop and not token.is_punct\
                    and token.lemma_ not in self.POSSIBLE_NOUNS and token.text.lower() not in ["public", "private", "listed"]:
                remaining_tokens.append(token.text)

        if remaining_tokens:
            extra_info = " ".join(remaining_tokens).strip()
            extra_info = self.clean_connectors(extra_info)

            if extra_info:
                self.unparsed_signals.append({
                    "type": "extra_info",
                    "value": extra_info
                })


    def parse(self) -> dict:
        self.parse_location()
        self.parse_revenue()
        self.parse_employees()
        self.parse_founded_year()
        self.parse_public_status()
        self.parse_industry()
        self.parse_remaining_signals()

        return {
            "filters": self.filters,
            "unparsed_signals": self.unparsed_signals
        }


class QueryRouter:
    def __init__(self, parsed_data: dict):
        self.filters = parsed_data.get("filters", {})
        self.unparsed_signals = parsed_data.get("unparsed_signals", [])

    def has_verbs(self, text: str) -> bool:
        doc = nlp(text)
        return any(token.pos_ == "VERB" for token in doc)

    def get_route(self) -> str:
        has_niche = any(s["type"] == "niche_details" for s in self.unparsed_signals)
        has_extra = any(s["type"] == "extra_info" for s in self.unparsed_signals)
        has_industry = (self.filters.get("industry", {}).get("value") is not None)
        has_niche_verbs = False
        has_extra_verbs = False
        for s in self.unparsed_signals:
            if s["type"] == "niche_details":
                niche_value = s.get("value", "")
                if self.has_verbs(niche_value):
                    has_niche_verbs = True
                    break
            elif s["type"] == "extra_info":
                extra_value = s.get("value", "")
                if self.has_verbs(extra_value):
                    has_extra_verbs = True
                    break

        if not has_industry or has_niche_verbs or has_extra_verbs:
            return "COMPLEX"

        if has_niche or has_extra:
            return "MEDIUM"

        return "SIMPLE"