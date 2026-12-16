"""Hybrid search: match the brand name first, then fill in with vector (meaning) search."""
import re
from typing import Any, List

import pandas as pd
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

SKIP = {
    "what", "whats", "about", "tell", "used", "uses", "usage", "medicine", "medicines",
    "tablet", "tablets", "syrup", "capsule", "injection", "give", "info", "information",
    "with", "this", "that", "from", "have", "side", "effect", "effects", "does", "should",
    "take", "much", "many", "price", "salt", "name", "for", "the", "use", "fever", "cold",
    "cough", "pain", "headache",
}

df = pd.read_csv("Medicine_database.csv", encoding="utf-8").fillna("")
names = df["product_name"].str.lower()


def name_search(query: str, limit: int = 5) -> List[Document]:
    words = re.findall(r"[a-z0-9]+", query.lower())
    brands = [w for w in words if len(w) >= 4 and not w.isdigit() and w not in SKIP]
    numbers = [w for w in words if w.isdigit()]
    scores = None
    for b in brands:
        hit = names.str.match(re.escape(b))
        if hit.any():
            s = hit.astype(int) * 10
            for n in numbers:
                s += (hit & names.str.contains(rf"\b{n}")).astype(int)
            scores = s if scores is None else scores + s
    if scores is None:
        return []
    top = scores[scores > 0].sort_values(ascending=False, kind="stable").head(limit)
    docs = []
    for i in top.index:
        r = df.loc[i]
        docs.append(Document(page_content=(
            f"Product Name: {r['product_name']}\n"
            f"Salt composition: {r['salt_composition']}\n"
            f"Description: {r['medicine_desc']}\n"
            f"Price: {r['product_price']}\n"
            f"Manufacturer: {r['product_manufactured']}\n"
            f"Category: {r['sub_category']}"
        )))
    return docs


class HybridRetriever(BaseRetriever):
    vector: Any

    def _get_relevant_documents(self, query: str, *, run_manager) -> List[Document]:
        found = name_search(query)
        return found if found else self.vector.invoke(query)
