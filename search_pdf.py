from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the PDF (one document per page)
loader = PyPDFLoader("test.pdf")
pages = loader.load()
print("pages:", len(pages))

# Split pages into small overlapping chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(pages)
print("chunks:", len(chunks))

# Show the first chunk
print("\nFirst chunk:\n", chunks[0].page_content)