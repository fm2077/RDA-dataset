import os
import shutil
import chromadb
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore                           # needed for raw text chunk storage for bm25 retrieval
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.readers.file import PyMuPDFReader                                          # needed for page meta data and cross validation


load_dotenv(override=True)

########## Config #############
RAW_DIR = "data/raw"
VECTORSTORE_DIR = "vectorstore"
COLLECTION_NAME = "turbomachinery"
CHUNK_SIZE = 512                                                                            # for a few pdf of highly specialized domain 256-512 gives suitable signal
CHUNK_OVERLAP = 64                                                                          # same as above

########## Build Index #########
def build_index():
    if os.path.exists(VECTORSTORE_DIR):                                                     # clean up old index memory
        shutil.rmtree(VECTORSTORE_DIR)
        print(f"Removed existing index directory: {VECTORSTORE_DIR}")

    chroma_client = chromadb.PersistentClient(path=VECTORSTORE_DIR)                         # set up persistent vector db

    docs = SimpleDirectoryReader(                                                           # load pdf files
        RAW_DIR,
        file_extractor={".pdf": PyMuPDFReader()},                                           # use PyMuPDFReader for page metadata
        filename_as_id=True,                                                                # keep filename id
        ).load_data()
    print(f"Successfuly loaded {len(docs)} documents from {RAW_DIR}")

    collection = chroma_client.get_or_create_collection(
        COLLECTION_NAME,                                                                    # create collection label
        metadata={"hnsw:space": "cosine"})                                                  # for score function use cosine similarity instead of L2 distance to normalize to 1                    
    vector_store = ChromaVectorStore(chroma_collection=collection)                          # create the vector db
    docstore = SimpleDocumentStore()                                                        # create raw text db
    storage_context = StorageContext.from_defaults(                                         # create storage config/settings, use chroma for vector storage and llama docstore for raw storage
        vector_store=vector_store,
        docstore=docstore,
        )               
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)         # split into chunks
    nodes = splitter.get_nodes_from_documents(docs, show_progress=True)                     # get explicit nodes
    print(f"Generated {len(nodes)} nodes")
    docstore.add_documents(nodes)                                                           # explicitly append nodes to docstore
    print(f"Docstore now has {len(docstore.docs)} nodes")

    vector_index = VectorStoreIndex(
        nodes=nodes,                                                                        # store nodes (chunks of embedding and raw text) directly
        storage_context=storage_context,
        show_progress=True,
    )

    storage_context.persist(persist_dir=VECTORSTORE_DIR)                                    # persist the storage on disk. chroma is persistent but not docstore
    chroma_client.close()                                                                   # close client for pipeline mode

    print('completed index building and storing inside ./vectorstore/')
    print(f"Final docstore count: {len(storage_context.docstore.docs)}")
    return vector_index


if __name__ == "__main__":
    build_index()