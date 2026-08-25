# ============================================================
# OpenResearcher - config.py
# ============================================================

# ============================================================
# PAPER DATA
# ============================================================

base_paper_path = "/path/to/your/html/base/dir/"


# ============================================================
# EMBEDDING AND RERANKING MODELS
# ============================================================

embed_model_path = "Alibaba-NLP/gte-large-en-v1.5"

rerank_model_path = "BAAI/bge-reranker-v2-m3"


# ============================================================
# ELASTICSEARCH
# ============================================================

elastic_search_url = "http://localhost:9200"

elastic_search_index_name = "elastic_search_bm25"


# ============================================================
# QDRANT
# ============================================================

qdrant_host = "localhost"

qdrant_port = 6333

qdrant_collection_prefix = "openresearcher"


# ============================================================
# SPARSE EMBEDDING MODELS
# ============================================================

sparse_doc_embed_model_path = (
    "naver/efficient-splade-VI-BT-large-doc"
)

sparse_query_embed_model_path = (
    "naver/efficient-splade-VI-BT-large-query"
)


# ============================================================
# LOCAL OLLAMA
# ============================================================

# Kept for components that still use local Ollama.

openai_api_base_url = "http://localhost:11434/v1"

openai_api_key = "ollama"


# ============================================================
# AGENT MODEL
# ============================================================

# Separate local Ollama agent configuration.
#
# Actual local Ollama model:
# qwen2.5:1.5b
#
# OpenAI-compatible endpoint:
# http://localhost:11434/v1

agent_model_base_url = "http://localhost:11434/v1"

agent_model = "gpt-3.5-turbo"


# ============================================================
# INTERNET SEARCH
# ============================================================

bing_search_key = "api key here"

bing_search_end_point = "api end point here"


# ============================================================
# OPENRESEARCHER INTERNAL MODELS
# ============================================================
#
# IMPORTANT:
#
# These models are passed through llm/chat_llm.py.
#
# chat_llm.py uses the Groq OpenAI-compatible endpoint:
#
# https://api.groq.com/openai/v1
#
# Therefore these MUST be valid Groq model IDs.
#
# Previous value:
# qwen2.5:1.5b
#
# That is a local Ollama model and caused:
#
# 404 model_not_found
#
# Current working Groq model:
# openai/gpt-oss-120b
#

OPENRESEARCHER_MODEL = "openai/gpt-oss-120b"


date_selector_model = OPENRESEARCHER_MODEL

extractor_model = OPENRESEARCHER_MODEL

field_selector_model = OPENRESEARCHER_MODEL

query_decomposition_model = OPENRESEARCHER_MODEL

query_router_model = OPENRESEARCHER_MODEL

query_understanding_model = OPENRESEARCHER_MODEL

self_critic_model = OPENRESEARCHER_MODEL

sub_query_response_model = OPENRESEARCHER_MODEL

summerize_model = OPENRESEARCHER_MODEL


# ============================================================
# CHAT AND TOOLS
# ============================================================

llm_chat_model = OPENRESEARCHER_MODEL

chat_pdf_tool_model = OPENRESEARCHER_MODEL

code_tool_model = OPENRESEARCHER_MODEL

math_tool_model = OPENRESEARCHER_MODEL


# ============================================================
# RESEARCH CATEGORIES
# ============================================================

category_list = [

    "Computer Science",

    "Economics",

    "Electrical Engineering and Systems Science",

    "Mathematics",

    "Physics",

    "Quantitative Biology",

    "Quantitative Finance",

    "Statistics",
]


# ============================================================
# ELASTICSEARCH MONTH LIST
# ============================================================

elastic_seach_month_list = [

    "2201",
    "2202",
    "2203",
    "2204",
    "2205",
    "2206",
    "2207",
    "2208",
    "2209",
    "2210",
    "2211",
    "2212",

    "2301",
    "2302",
    "2303",
    "2304",
    "2305",
    "2306",
    "2307",
    "2308",
    "2309",
    "2310",
    "2311",
    "2312",

    "2401",
    "2402",
    "2403",
    "2404",
    "2405",
    "2406",
    "2407",
]


# ============================================================
# QDRANT MONTH LIST
# ============================================================

# TEST MODE
# Only January 2024 dataset is enabled.

qdrant_month_list = [
    "2401"
]


# ============================================================
# ARXIV CATEGORY MAPPING
# ============================================================

category_dict = {

    # ========================================================
    # COMPUTER SCIENCE
    # ========================================================

    "cs.AI": "Computer Science",
    "cs.AR": "Computer Science",
    "cs.CC": "Computer Science",
    "cs.CE": "Computer Science",
    "cs.CG": "Computer Science",
    "cs.CL": "Computer Science",
    "cs.CR": "Computer Science",
    "cs.CV": "Computer Science",
    "cs.CY": "Computer Science",
    "cs.DB": "Computer Science",
    "cs.DC": "Computer Science",
    "cs.DL": "Computer Science",
    "cs.DM": "Computer Science",
    "cs.DS": "Computer Science",
    "cs.ET": "Computer Science",
    "cs.FL": "Computer Science",
    "cs.GL": "Computer Science",
    "cs.GR": "Computer Science",
    "cs.GT": "Computer Science",
    "cs.HC": "Computer Science",
    "cs.IR": "Computer Science",
    "cs.IT": "Computer Science",
    "cs.LG": "Computer Science",
    "cs.LO": "Computer Science",
    "cs.MA": "Computer Science",
    "cs.MM": "Computer Science",
    "cs.MS": "Computer Science",
    "cs.NA": "Computer Science",
    "cs.NE": "Computer Science",
    "cs.NI": "Computer Science",
    "cs.OH": "Computer Science",
    "cs.OS": "Computer Science",
    "cs.PF": "Computer Science",
    "cs.PL": "Computer Science",
    "cs.RO": "Computer Science",
    "cs.SC": "Computer Science",
    "cs.SD": "Computer Science",
    "cs.SE": "Computer Science",
    "cs.SI": "Computer Science",
    "cs.SY": "Computer Science",

    # ========================================================
    # ECONOMICS
    # ========================================================

    "econ.EM": "Economics",
    "econ.GN": "Economics",
    "econ.TH": "Economics",

    # ========================================================
    # ELECTRICAL ENGINEERING AND SYSTEMS SCIENCE
    # ========================================================

    "eess.AS": "Electrical Engineering and Systems Science",
    "eess.IV": "Electrical Engineering and Systems Science",
    "eess.SP": "Electrical Engineering and Systems Science",
    "eess.SY": "Electrical Engineering and Systems Science",

    # ========================================================
    # MATHEMATICS
    # ========================================================

    "math.AC": "Mathematics",
    "math.AG": "Mathematics",
    "math.AP": "Mathematics",
    "math.AT": "Mathematics",
    "math.CA": "Mathematics",
    "math.CO": "Mathematics",
    "math.CT": "Mathematics",
    "math.CV": "Mathematics",
    "math.DG": "Mathematics",
    "math.DS": "Mathematics",
    "math.FA": "Mathematics",
    "math.GM": "Mathematics",
    "math.GN": "Mathematics",
    "math.GR": "Mathematics",
    "math.GT": "Mathematics",
    "math.HO": "Mathematics",
    "math.IT": "Mathematics",
    "math.KT": "Mathematics",
    "math.LO": "Mathematics",
    "math.MG": "Mathematics",
    "math.MP": "Mathematics",
    "math.NA": "Mathematics",
    "math.NT": "Mathematics",
    "math.OA": "Mathematics",
    "math.OC": "Mathematics",
    "math.PR": "Mathematics",
    "math.QA": "Mathematics",
    "math.RA": "Mathematics",
    "math.RT": "Mathematics",
    "math.SG": "Mathematics",
    "math.SP": "Mathematics",
    "math.ST": "Mathematics",

    # ========================================================
    # PHYSICS
    # ========================================================

    "astro-ph.CO": "Physics",
    "astro-ph.EP": "Physics",
    "astro-ph.GA": "Physics",
    "astro-ph.HE": "Physics",
    "astro-ph.IM": "Physics",
    "astro-ph.SR": "Physics",

    "cond-mat.dis-nn": "Physics",
    "cond-mat.mes-hall": "Physics",
    "cond-mat.mtrl-sci": "Physics",
    "cond-mat.other": "Physics",
    "cond-mat.quant-gas": "Physics",
    "cond-mat.soft": "Physics",
    "cond-mat.stat-mech": "Physics",
    "cond-mat.str-el": "Physics",
    "cond-mat.supr-con": "Physics",

    "gr-qc": "Physics",
    "hep-ex": "Physics",
    "hep-lat": "Physics",
    "hep-ph": "Physics",
    "hep-th": "Physics",
    "math-ph": "Physics",

    "nlin.AO": "Physics",
    "nlin.CD": "Physics",
    "nlin.CG": "Physics",
    "nlin.PS": "Physics",
    "nlin.SI": "Physics",

    "nucl-ex": "Physics",
    "nucl-th": "Physics",

    "physics.acc-ph": "Physics",
    "physics.ao-ph": "Physics",
    "physics.app-ph": "Physics",
    "physics.atm-clus": "Physics",
    "physics.atom-ph": "Physics",
    "physics.bio-ph": "Physics",
    "physics.chem-ph": "Physics",
    "physics.class-ph": "Physics",
    "physics.comp-ph": "Physics",
    "physics.data-an": "Physics",
    "physics.ed-ph": "Physics",
    "physics.flu-dyn": "Physics",
    "physics.gen-ph": "Physics",
    "physics.geo-ph": "Physics",
    "physics.hist-ph": "Physics",
    "physics.ins-det": "Physics",
    "physics.med-ph": "Physics",
    "physics.optics": "Physics",
    "physics.plasm-ph": "Physics",
    "physics.pop-ph": "Physics",
    "physics.soc-ph": "Physics",
    "physics.space-ph": "Physics",

    "quant-ph": "Physics",

    # ========================================================
    # QUANTITATIVE BIOLOGY
    # ========================================================

    "q-bio.BM": "Quantitative Biology",
    "q-bio.CB": "Quantitative Biology",
    "q-bio.GN": "Quantitative Biology",
    "q-bio.MN": "Quantitative Biology",
    "q-bio.NC": "Quantitative Biology",
    "q-bio.OT": "Quantitative Biology",
    "q-bio.PE": "Quantitative Biology",
    "q-bio.QM": "Quantitative Biology",
    "q-bio.SC": "Quantitative Biology",
    "q-bio.TO": "Quantitative Biology",

    # ========================================================
    # QUANTITATIVE FINANCE
    # ========================================================

    "q-fin.CP": "Quantitative Finance",
    "q-fin.EC": "Quantitative Finance",
    "q-fin.GN": "Quantitative Finance",
    "q-fin.MF": "Quantitative Finance",
    "q-fin.PM": "Quantitative Finance",
    "q-fin.PR": "Quantitative Finance",
    "q-fin.RM": "Quantitative Finance",
    "q-fin.ST": "Quantitative Finance",
    "q-fin.TR": "Quantitative Finance",

    # ========================================================
    # STATISTICS
    # ========================================================

    "stat.AP": "Statistics",
    "stat.CO": "Statistics",
    "stat.ME": "Statistics",
    "stat.ML": "Statistics",
    "stat.OT": "Statistics",
    "stat.TH": "Statistics",
}