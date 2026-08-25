from typing import List
import pickle
import requests

from llama_index.core import QueryBundle
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.core.retrievers import BaseRetriever

from config import (
    category_list,
    qdrant_month_list,
    qdrant_collection_prefix,
)

from utils.qdrant_helper import *

from service.field_selector import field_selector
from service.date_selector import date_selector


# ============================================================
# HELPER
# ============================================================

def get_retrieve_nodes(retriever, query):
    return retriever.retrieve(query)


# ============================================================
# SINGLE QDRANT RETRIEVER
# ============================================================

class SingleQdrantRetriever(BaseRetriever):

    def __init__(
        self,
        embed_model,
        vector_store,
        similarity_top_k,
        hybrid_top_k,
    ):
        """Initialize single Qdrant retriever."""

        super().__init__()

        self.embed_model = embed_model
        self.vector_store = vector_store
        self.similarity_top_k = similarity_top_k
        self.hybrid_top_k = hybrid_top_k

    def _retrieve(
        self,
        query_bundle: QueryBundle,
    ) -> List[NodeWithScore]:

        emb = self.embed_model.get_text_embedding_batch(
            [query_bundle.query_str]
        )

        q = VectorStoreQuery(
            query_embedding=emb[0],
            similarity_top_k=self.similarity_top_k,
            query_str=query_bundle.query_str,
            hybrid_top_k=self.hybrid_top_k,
            mode="hybrid",
        )

        result = self.vector_store.query(q)

        nodes = []

        for i in range(len(result.nodes)):

            nodes.append(
                NodeWithScore(
                    node=result.nodes[i],
                    score=result.similarities[i],
                )
            )

        return nodes


# ============================================================
# QDRANT RETRIEVER
# ============================================================

class QdrantRetriever(BaseRetriever):

    def __init__(
        self,
        qdrant_api_url,
    ):
        """Initialize Qdrant API retriever."""

        super().__init__()

        self.qdrant_api_url = qdrant_api_url

    # ========================================================
    # STANDARD RETRIEVAL
    # ========================================================

    def _retrieve(
        self,
        query,
        **kwargs,
    ):

        query_str = query.query_str

        # ----------------------------------------------------
        # Determine categories using Groq
        # ----------------------------------------------------

        need_categories = field_selector(
            query_str
        )

        if len(need_categories) == 0:

            need_categories = category_list

        # ----------------------------------------------------
        # Determine months
        # ----------------------------------------------------

        need_months = date_selector(
            query_str,
            range_type="qdrant",
        )

        if need_months is None:

            need_months = qdrant_month_list

        # ----------------------------------------------------
        # Retrieve
        # ----------------------------------------------------

        return self.custom_retrieve(
            query,
            need_categories,
            need_months,
        )

    # ========================================================
    # API RETRIEVE
    # ========================================================

    def api_retrieve(
        self,
        query: str,
        collection_name: str,
    ):

        payload = {
            "query": query,
            "collection_name": collection_name,
        }

        # ----------------------------------------------------
        # First request
        # ----------------------------------------------------

        try:

            response = requests.post(
                self.qdrant_api_url,
                json=payload,
                timeout=120,
            )

        except requests.RequestException as e:

            print(
                f"QDRANT CONNECTION ERROR: "
                f"{collection_name}: {repr(e)}",
                flush=True,
            )

            raise

        print(
            f"QDRANT API: {collection_name} "
            f"STATUS={response.status_code} "
            f"BYTES={len(response.content)}",
            flush=True,
        )

        # ----------------------------------------------------
        # HTTP error
        # ----------------------------------------------------

        if response.status_code != 200:

            print(
                f"QDRANT HTTP ERROR: "
                f"{collection_name}: "
                f"STATUS={response.status_code}",
                flush=True,
            )

            print(
                f"QDRANT RESPONSE BODY: "
                f"{response.text[:500]}",
                flush=True,
            )

            # Return empty result instead of crashing the
            # entire hybrid retrieval pipeline.
            return []

        # ----------------------------------------------------
        # Empty response
        # ----------------------------------------------------

        if not response.content:

            print(
                f"QDRANT EMPTY RESPONSE: "
                f"{collection_name}",
                flush=True,
            )

            return []

        # ----------------------------------------------------
        # Unpickle
        # ----------------------------------------------------

        try:

            nodes = pickle.loads(
                response.content
            )

            print(
                f"QDRANT SUCCESS: "
                f"{collection_name} -> "
                f"{len(nodes)} nodes",
                flush=True,
            )

            return nodes

        except (
            pickle.UnpicklingError,
            EOFError,
            ValueError,
        ) as first_error:

            print(
                f"QDRANT PICKLE ERROR: "
                f"{collection_name} "
                f"BYTES={len(response.content)} "
                f"ERROR={repr(first_error)}",
                flush=True,
            )

        # ----------------------------------------------------
        # Retry once
        # ----------------------------------------------------

        print(
            f"QDRANT RETRY: {collection_name}",
            flush=True,
        )

        try:

            retry_response = requests.post(
                self.qdrant_api_url,
                json=payload,
                timeout=120,
            )

        except requests.RequestException as e:

            print(
                f"QDRANT RETRY CONNECTION ERROR: "
                f"{collection_name}: {repr(e)}",
                flush=True,
            )

            return []

        print(
            f"QDRANT RETRY RESPONSE: "
            f"{collection_name} "
            f"STATUS={retry_response.status_code} "
            f"BYTES={len(retry_response.content)}",
            flush=True,
        )

        if retry_response.status_code != 200:

            print(
                f"QDRANT RETRY HTTP ERROR: "
                f"{collection_name}",
                flush=True,
            )

            return []

        if not retry_response.content:

            print(
                f"QDRANT RETRY EMPTY RESPONSE: "
                f"{collection_name}",
                flush=True,
            )

            return []

        # ----------------------------------------------------
        # Retry unpickle
        # ----------------------------------------------------

        try:

            nodes = pickle.loads(
                retry_response.content
            )

            print(
                f"QDRANT RETRY SUCCESS: "
                f"{collection_name} -> "
                f"{len(nodes)} nodes",
                flush=True,
            )

            return nodes

        except (
            pickle.UnpicklingError,
            EOFError,
            ValueError,
        ) as retry_error:

            print(
                f"QDRANT RETRY PICKLE ERROR: "
                f"{collection_name} "
                f"BYTES={len(retry_response.content)} "
                f"ERROR={repr(retry_error)}",
                flush=True,
            )

            return []

    # ========================================================
    # API WRAPPER
    # ========================================================

    def api_retrieve_wrapper(
        self,
        args,
    ):

        query_str, collection_name = args

        return self.api_retrieve(
            query=query_str,
            collection_name=collection_name,
        )

    # ========================================================
    # CUSTOM RETRIEVAL
    # ========================================================

    def custom_retrieve(
        self,
        query,
        need_categories,
        need_months,
    ):

        nodes = []

        query_str = query.query_str

        print(
            "QDRANT CUSTOM RETRIEVAL",
            flush=True,
        )

        print(
            "Query:",
            query_str,
            flush=True,
        )

        print(
            "Categories:",
            need_categories,
            flush=True,
        )

        print(
            "Months:",
            need_months,
            flush=True,
        )

        # ====================================================
        # CURRENT EXPERIMENTAL DATASET
        # ====================================================
        #
        # We currently have only:
        #
        #   Computer Science       -> 2401
        #   Quantitative Finance   -> 2401
        #
        # Other category/month collections have NOT been built.
        #
        # Therefore they must be skipped rather than sent to
        # the API and causing HTTP 500 errors.
        #
        # ====================================================

        available_collections = {
            "openresearcher_computer_science_2401",
            "openresearcher_quantitative_finance_2401",
        }

        # ----------------------------------------------------
        # Sequential retrieval
        # ----------------------------------------------------
        #
        # We intentionally do NOT use ThreadPoolExecutor here.
        #
        # The previous concurrent implementation caused
        # intermittent truncated pickle responses.
        #
        # Stability is more important for the experiment.
        # ----------------------------------------------------

        for category in need_categories:

            for month in need_months:

                collection_name = (
                    "{}_{}_{}".format(
                        qdrant_collection_prefix,
                        category,
                        month,
                    )
                    .replace(" ", "_")
                    .lower()
                )

                # ------------------------------------------------
                # Skip collections that do not exist
                # ------------------------------------------------

                if collection_name not in available_collections:

                    print(
                        f"QDRANT SKIP: "
                        f"{collection_name} "
                        f"(collection not available)",
                        flush=True,
                    )

                    continue

                print(
                    f"QDRANT COLLECTION: "
                    f"{collection_name}",
                    flush=True,
                )

                # ------------------------------------------------
                # Retrieve
                # ------------------------------------------------

                try:

                    result = self.api_retrieve(
                        query=query_str,
                        collection_name=collection_name,
                    )

                    print(
                        f"QDRANT COLLECTION RESULT: "
                        f"{collection_name} -> "
                        f"{len(result)} nodes",
                        flush=True,
                    )

                    nodes.extend(result)

                except Exception as e:

                    print(
                        f"QDRANT SKIP ERROR: "
                        f"{collection_name}: "
                        f"{type(e).__name__}: {e}",
                        flush=True,
                    )

                    continue

        print(
            f"QDRANT TOTAL NODES: "
            f"{len(nodes)}",
            flush=True,
        )

        return nodes