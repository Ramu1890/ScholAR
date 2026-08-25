from llama_index.core.retrievers import BaseRetriever
from config import category_list, elastic_seach_month_list, category_dict
from service.field_selector import field_selector
from service.date_selector import date_selector

from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core import Document

import requests
import pickle


class ElasticSearchRetriever(BaseRetriever):

    def __init__(
        self,
        elastic_search_api_url,
    ):
        super().__init__()

        self.elastic_search_api_url = elastic_search_api_url

    # ============================================================
    # PAPER MONTH NORMALIZATION
    # ============================================================

    def _get_paper_month(self, paper_time):

        if paper_time is None:
            return None

        paper_time_str = str(paper_time).strip()

        # --------------------------------------------------------
        # Case 1:
        # Already in YYMM format
        #
        # Example:
        # 2311 -> 2311
        # 2401 -> 2401
        # --------------------------------------------------------

        if len(paper_time_str) == 4 and paper_time_str.isdigit():
            return paper_time_str

        # --------------------------------------------------------
        # Case 2:
        # YYYYMMDD format
        #
        # Example:
        # 20240101 -> 2401
        # --------------------------------------------------------

        if len(paper_time_str) >= 8 and paper_time_str.isdigit():
            return paper_time_str[2:6]

        # --------------------------------------------------------
        # Case 3:
        # YYYY-MM-DD format
        #
        # Example:
        # 2024-01-01 -> 2401
        # --------------------------------------------------------

        if len(paper_time_str) >= 10 and paper_time_str[4] == "-":
            try:
                year = paper_time_str[2:4]
                month = paper_time_str[5:7]

                if year.isdigit() and month.isdigit():
                    return year + month

            except Exception:
                pass

        return None

    # ============================================================
    # CATEGORY MATCHING
    # ============================================================

    def _category_matches(
        self,
        paper_categories,
        need_categories,
    ):

        # No category information
        # Allow the document.
        if paper_categories is None:
            return True

        # --------------------------------------------------------
        # Categories may be stored as:
        #
        # ["cs.AI", "cs.LG"]
        #
        # OR
        #
        # "cs.AI cs.LG"
        # --------------------------------------------------------

        if isinstance(paper_categories, str):
            paper_categories = paper_categories.split()

        if not isinstance(
            paper_categories,
            (list, tuple, set)
        ):
            return False

        for category in paper_categories:

            if category not in category_dict:
                continue

            mapped_category = category_dict[category]

            if mapped_category in need_categories:
                return True

        return False

    # ============================================================
    # NORMAL RETRIEVAL
    # ============================================================

    def _retrieve(
        self,
        query,
        **kwargs
    ):

        query_str = query.query_str

        print(
            "ES normal retrieval:",
            query_str,
            flush=True
        )

        # --------------------------------------------------------
        # Get raw Elasticsearch results
        # --------------------------------------------------------

        nodes = self.api_retrieve(query_str)

        # --------------------------------------------------------
        # Determine categories
        # --------------------------------------------------------

        need_categories = field_selector(query_str)

        if len(need_categories) == 0:
            need_categories = category_list

        # --------------------------------------------------------
        # Determine months
        # --------------------------------------------------------

        need_months = date_selector(
            query_str,
            range_type="elastic search"
        )

        if need_months is None:
            need_months = elastic_seach_month_list

        filtered_nodes = []

        # --------------------------------------------------------
        # Filter results
        # --------------------------------------------------------

        for node_with_score in nodes:

            cur_node = node_with_score.node

            cur_text = cur_node.text

            # ----------------------------------------------------
            # Month filter
            # ----------------------------------------------------

            paper_time = cur_node.metadata.get(
                "paper_time"
            )

            paper_month = self._get_paper_month(
                paper_time
            )

            if paper_month is None:
                continue

            if paper_month not in need_months:
                continue

            # ----------------------------------------------------
            # Category filter
            # ----------------------------------------------------

            paper_categories = cur_node.metadata.get(
                "categories"
            )

            if not self._category_matches(
                paper_categories,
                need_categories
            ):
                continue

            # ----------------------------------------------------
            # Paper ID
            # ----------------------------------------------------

            paper_id = cur_node.metadata.get("id")

            if paper_id is None:
                continue

            # ----------------------------------------------------
            # Create LlamaIndex document
            # ----------------------------------------------------

            cur_doc = Document(
                text=cur_text,
                metadata=cur_node.metadata,

                excluded_llm_metadata_keys=[
                    "authors",
                    "journal-ref",
                    "categories",
                    "paper_time",
                ],

                excluded_embed_metadata_keys=[
                    "id",
                    "authors",
                ],
            )

            # ----------------------------------------------------
            # Document ID
            # ----------------------------------------------------

            cur_doc.__setattr__(
                name="doc_id",
                value=paper_id.replace(".", "") + "0000"
            )

            filtered_nodes.append(
                NodeWithScore(
                    node=cur_doc,
                    score=node_with_score.score,
                )
            )

        print(
            "es nodes len: {}".format(
                len(filtered_nodes)
            ),
            flush=True
        )

        return filtered_nodes

    # ============================================================
    # ELASTICSEARCH API
    # ============================================================

    def api_retrieve(
        self,
        query: str
    ):

        print(
            "Calling Elasticsearch API:",
            self.elastic_search_api_url,
            flush=True
        )

        response = requests.post(
            self.elastic_search_api_url,
            json={
                "query": query
            },
            timeout=120,
        )

        response.raise_for_status()

        nodes = pickle.loads(
            response.content
        )

        print(
            "Raw ES nodes:",
            len(nodes),
            flush=True
        )

        return nodes

    # ============================================================
    # CUSTOM RETRIEVAL
    # ============================================================

    def custom_retrieve(
        self,
        query,
        need_categories,
        need_months,
    ):

        # --------------------------------------------------------
        # QueryBundle or string
        # --------------------------------------------------------

        if isinstance(
            query,
            QueryBundle
        ):
            query_str = query.query_str

        else:
            query_str = query

        print(
            "ES custom retrieval:",
            query_str,
            flush=True
        )

        print(
            "Required categories:",
            need_categories,
            flush=True
        )

        print(
            "Required months:",
            need_months,
            flush=True
        )

        # --------------------------------------------------------
        # Get raw Elasticsearch results
        # --------------------------------------------------------

        nodes = self.api_retrieve(
            query_str
        )

        filtered_nodes = []

        # --------------------------------------------------------
        # Filter results
        # --------------------------------------------------------

        for node_with_score in nodes:

            cur_node = node_with_score.node

            cur_text = cur_node.text

            # ====================================================
            # DATE FILTER
            # ====================================================

            paper_time = cur_node.metadata.get(
                "paper_time"
            )

            paper_month = self._get_paper_month(
                paper_time
            )

            print(
                "Checking paper:",
                cur_node.metadata.get("id"),
                "paper_time=",
                repr(paper_time),
                "normalized_month=",
                repr(paper_month),
                flush=True
            )

            if paper_month is None:
                continue

            if paper_month not in need_months:
                continue

            # ====================================================
            # CATEGORY FILTER
            # ====================================================

            paper_categories = cur_node.metadata.get(
                "categories"
            )

            if not self._category_matches(
                paper_categories,
                need_categories
            ):
                continue

            # ====================================================
            # PAPER ID
            # ====================================================

            paper_id = cur_node.metadata.get(
                "id"
            )

            if paper_id is None:
                continue

            # ====================================================
            # CREATE DOCUMENT
            # ====================================================

            cur_doc = Document(
                text=cur_text,
                metadata=cur_node.metadata,

                excluded_llm_metadata_keys=[
                    "authors",
                    "journal-ref",
                    "categories",
                    "paper_time",
                ],

                excluded_embed_metadata_keys=[
                    "id",
                    "authors",
                ],
            )

            # ====================================================
            # SET DOCUMENT ID
            # ====================================================

            cur_doc.__setattr__(
                name="doc_id",
                value=paper_id.replace(".", "") + "0000"
            )

            # ====================================================
            # ADD RESULT
            # ====================================================

            filtered_nodes.append(
                NodeWithScore(
                    node=cur_doc,
                    score=node_with_score.score
                )
            )

        print(
            "es nodes len: {}".format(
                len(filtered_nodes)
            ),
            flush=True
        )

        return filtered_nodes