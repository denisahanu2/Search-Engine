## Approach

### Overview

I implemented a hybrid multi-stage retrieval and ranking pipeline designed to handle company search queries with varying levels of complexity. The goal of the system is to combine structured filtering, semantic similarity scoring, and selective LLM-based reasoning in a modular architecture that balances efficiency, interpretability, and accuracy.

The system consists of five main components:

1. Preprocessing
2. Query Parsing
3. Query Routing
4. Candidate Retrieval
5. Route-Specific Ranking

Each component progressively refines the search space and increases semantic reasoning only when necessary.

---

### Preprocessing

Before running queries, the company dataset is normalized to improve downstream matching quality.

The preprocessing pipeline:

- extracts structured address fields (country_code, country_name, regions_from_country)
- splits primary and secondary NAICS fields into structured components
- converts list-based attributes into text representations:
  - core_offerings
  - target_markets
  - business_model

This allows semantic similarity scoring to operate on consistent textual representations and enables location-based matching at both country and region levels.

---

### Query Parsing

The QueryParser extracts two types of signals from the input query.

Structured filters:

- location
- revenue
- employees
- founded_year
- is_public
- industry

Unparsed semantic signals:

- niche details
- extra info

Structured filters are applied deterministically during candidate retrieval. Remaining signals are preserved for semantic ranking stages.

Parsing combines:

- regex-based numeric extraction
- dependency-aware token grouping
- location normalization using a known-location mapping
- lightweight linguistic signals from spaCy

This design keeps the parser interpretable and efficient while still capturing meaningful structure from queries.

---

### Query Routing

After parsing, the QueryRouter assigns the query to one of three processing routes:

SIMPLE  
MEDIUM  
COMPLEX

Routing logic is based on whether the parser successfully extracted industry information and whether additional semantic constraints exist in niche or extra signals.

SIMPLE queries rely mostly on industry matching.  
MEDIUM queries include additional semantic qualifiers.  
COMPLEX queries include relational intent or lack explicit industry anchors.

The router avoids unnecessary LLM usage by escalating complexity only when needed.

---

### Candidate Retrieval

Candidate retrieval is handled by the LocalSearchEngine using structured filters extracted by the parser.

Supported filters:

- location
- revenue
- employees
- founded_year
- is_public

Companies missing requested structured attributes receive a small penalty instead of being removed entirely. This improves robustness when metadata coverage is incomplete.

Filtering reduces the search space before semantic ranking begins.

---

### Route-Specific Ranking

Different ranking strategies are applied depending on query complexity.

#### SIMPLE route

The SimpleProcessor compares the detected industry embedding with:

- primary NAICS label
- description
- core_offerings

A weighted similarity score is computed where NAICS alignment contributes the strongest signal.

This route performs well for industry-centered searches with clear structured intent.

---

#### MEDIUM route

The MediumProcessor separates semantic scoring into three channels:

industry  
niche  
extra

Each channel is matched against different company attributes:

Industry signals:

- primary NAICS
- offerings
- description

Niche signals:

- offerings
- description
- target_markets

Extra signals:

- business_model
- target_markets
- description

Scores from each channel are combined using weighted fusion. Treating signals separately improves ranking stability compared to using a single embedding representation for the entire query.

---

#### COMPLEX route

The ComplexProcessor handles queries requiring relational or ecosystem reasoning.

Processing steps:

1. keyword-based shortlist filtering
2. LLM-based semantic evaluation
3. structured penalty adjustment

The LLM evaluates:

- role alignment
- ecosystem relevance
- semantic correctness

LLM usage is restricted to difficult queries to reduce latency and cost while improving precision where embeddings alone are insufficient.

---

## Tradeoffs

The system prioritizes:

- simplicity
- interpretability
- cost efficiency
- modular extensibility
- reasonable semantic accuracy

Several intentional tradeoffs were made.

A rule-based router was chosen instead of a learned routing model. This keeps the system transparent and avoids the need for training data.

Embeddings are applied only after structured filtering. This reduces computational cost and improves explainability.

LLM usage is restricted to complex queries. Using an LLM for all ranking would increase latency, cost, and unpredictability.

Missing structured attributes generate penalties instead of removing companies completely. This improves recall but may allow weaker candidates into ranking stages.

The parser is rule-based rather than fully semantic. This simplifies debugging and keeps the system predictable.

---

## Error Analysis

The system performs best on queries aligned with structured metadata such as industry, location, and numeric constraints. In these cases the parser extracts strong signals and ranking relies on reliable database attributes.

Performance decreases on relation-heavy or ecosystem-level queries where relevance depends on indirect compatibility rather than explicit attributes. Examples include supplier relationships, competitor positioning, or platform usage assumptions.

The system may over-rank companies with overlapping vocabulary but incorrect functional roles. For example, companies operating near a technology ecosystem may be ranked as participants in that ecosystem even if they do not produce the requested components.

Sparse company metadata also reduces ranking quality. Companies with short descriptions or missing offerings fields may be ranked lower than less relevant but more verbose profiles.

Another common issue appears when customer-domain references are confused with company-domain identity. A company serving a sector may be interpreted as operating inside that sector.

---

## Scaling

If the system needed to support queries across 100,000 companies instead of several hundred, several architectural improvements would be introduced.

Company-side embeddings would be precomputed and stored instead of generated at query time.

Structured filtering would be handled by an indexed storage layer such as PostgreSQL or Elasticsearch instead of scanning JSONL files.

Semantic retrieval would be performed using a vector search system such as FAISS, Qdrant, Milvus, or Weaviate.

The retrieval pipeline would become staged:

structured filtering  
→ vector similarity shortlist  
→ reranking

Query embeddings and parsed outputs would be cached to reduce repeated computation.

LLM-based reranking would be limited further or replaced by a smaller distilled reranking model.

---

## Failure Modes

The system may produce confident but incorrect results in several situations.

Semantic overlap without role alignment can lead to incorrect matches when companies share vocabulary but not functional relevance.

Missing metadata may cause weak companies to rank higher than stronger but sparsely described companies.

Customer-domain signals may be mistaken for company-domain identity when descriptions emphasize clients rather than products.

Parser errors can propagate through the pipeline and influence routing and ranking decisions.

In complex queries, LLM-based evaluation may assign plausible but incorrect scores when evidence inside company descriptions is weak or ambiguous.

To detect failures in production, useful monitoring signals include:

- distribution of routing decisions
- frequency of zero-result queries
- structured-field availability among top-ranked companies
- disagreement between filter-based ranking and semantic ranking
- LLM response errors or malformed outputs