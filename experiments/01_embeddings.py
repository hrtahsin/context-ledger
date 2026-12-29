from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

documents = ["Purchases exceeding $10,000 require director approval.",
    "Employees receive fifteen days of paid annual leave.",
    "All new vendors must undergo compliance verification.",
    "Employees must change their passwords every 90 days.",
    "Travel expenses require receipts for reimbursement."
    ]

embeddings = model.encode(
    documents,
    normalize_embeddings = True
)

print("Embedding shape:", embeddings.shape)

query = "Who authorizes an expensive equipment purchase?"

query_embedding = model.encode(
    "Represent this sentence for searching relevant passages: "
    + query,
    normalize_embeddings = True
)

scores = embeddings @ query_embedding

results = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True
)

for document, score in results:
    print(f"{score:.4f} | {document}")