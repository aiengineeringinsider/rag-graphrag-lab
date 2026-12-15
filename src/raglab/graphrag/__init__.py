"""GraphRAG at scale (Chapters 21 and 22).

Indexing: extraction with gleaning, entity resolution, graph construction, Louvain and
Leiden community detection, the community hierarchy, community reports, the cost
model, and incremental updates. Retrieval: local, global, dynamic, and DRIFT search,
the vector-or-graph router, report access control, and pairwise evaluation.

Everything here is pure Python so the unit tests run anywhere. For graphs beyond a
few hundred thousand edges, use graspologic, igraph with leidenalg, or Neo4j Graph
Data Science for the clustering step.
"""
