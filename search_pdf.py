from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the PDF (one document per page)
loader = PyPDFLoader("test2.pdf")
pages = loader.load()
print("pages:", len(pages))

# Split pages into small overlapping chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(pages)
print("chunks:", len(chunks))

# Show the first chunk
print("\nFirst chunk:\n", chunks[0].page_content)


from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)

question = "What is this documents about?"
results = vectorstore.similarity_search(question, k=3)

print("\nTop matching chunks:")
for i, doc in enumerate(results, 1):
    print(f"\n---match{i} (page {doc.metadata.get('page','?')})---")
    print(doc.page_content)