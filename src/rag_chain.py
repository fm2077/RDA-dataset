import os
import chromadb
import json
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.postprocessor import SimilarityPostprocessor, LLMRerank               # reject low cosine similarity scores, give it a second reranker pass
from llama_index.core.retrievers import QueryFusionRetriever                                # to fuse semantics vector match to bm25 keyword match
from llama_index.core.query_engine import RetrieverQueryEngine                              # to build engine for custom retriever
from llama_index.retrievers.bm25 import BM25Retriever                                       # for keyword query match rather than semantics match
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

load_dotenv(override=True)


########## Config #############
QUESTION_PATH = "data/questions.txt"
VECTORSTORE_DIR = "vectorstore"
RAW_DIR = 'data/raw'
OUTPUT_DIR = 'data/processed'
KV_SAMPLE_PATH = "data/kv_sample.json"
COLLECTION_NAME = "turbomachinery"
LLM_MODEL = "gpt-4o"
RERANKER_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
TOP_K = 10                                                                                  # top k chunks retrieved based on cosine similarity score. if more docs, increase this value
TOP_N = 3                                                                                   # top n chunks retained based on LLM reranker. if more docs, increase this value
FUSION_TOP_K = 10                                                                           # top k chunks retrieved for fusion case before sending to reranker

########## Load Index #########
def load_index():
    Settings.llm = OpenAI(model=LLM_MODEL, temperature=0.1)                                 # set LLM model
    Settings.embed_model = OpenAIEmbedding(model=EMBED_MODEL)                               # set embedding model
    
    chroma_client = chromadb.PersistentClient(path=VECTORSTORE_DIR)                         # set up persistent vector db
    collection = chroma_client.get_or_create_collection(COLLECTION_NAME)                    # create collection label

    vector_store = ChromaVectorStore(chroma_collection=collection)                          # load the vector db
    storage_context = StorageContext.from_defaults(                                         # load persistent storage config/settings
        vector_store=vector_store,
        persist_dir=VECTORSTORE_DIR)               

    loaded_index = VectorStoreIndex.from_vector_store(                                      # load the saved vector index
        vector_store=vector_store,
        storage_context=storage_context,
    )

    return loaded_index, storage_context.docstore                                           # explicitly pass the docstore

########## Response #########
def answer(question: str) -> str:
    index, docstore = load_index()                                                          # load the vector index and the docstore

    ####### HYBRID RETRIEVAL #########
    vector_retriever = index.as_retriever(similarity_top_k=TOP_K)                           # define pure semantics retriever
    bm25_retriever = BM25Retriever.from_defaults(                                           # define pure keyword retriever
        nodes=list(docstore.docs.values()),                                                 # for keyword match the actual doc/text is needed not the vector store. Load nodes directly, buggy docstore commands
        similarity_top_k=TOP_K,
    )
    hybrid_retriever = QueryFusionRetriever(                                                # define their fusion
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=FUSION_TOP_K,
        num_queries=1,                                                                      # can be increased for diverse query generation, costly
        mode="reciprocal_rerank",                                                           # the algorithm to mix scores by summing inverse of scores with some damping constant
        use_async=False,                                                                    # suppress parallel processing
    )
    ##################################

    query_engine = RetrieverQueryEngine.from_args(                                          # create a query engine from hybrid retriever
        retriever=hybrid_retriever,
        response_mode="compact",                                                            # "compact" gives real chunk scores but "tree_summarize" gives more cohesion among returned chunks
        node_postprocessors=[
            # SimilarityPostprocessor(similarity_cutoff=0.25),                              # reject low cosine scores, DO NOT USE with Reranker or Hybrid fused mode (different scales than cosine)
            LLMRerank(top_n=TOP_N, llm=OpenAI(model=RERANKER_MODEL, temperature=0.1)),      # faster and cheaper reranker, quality drop is minimal for factual ranking. distill to top n best ones by reranker  
            ],                                          
        system_prompt=(                                                                     # some grounding CoT instructions
            "Answer only based on the provided source documents. "
            "If couldn't find answer in source documents, explicitly say so."
        )
    )

    response = query_engine.query(question)                                                 # generate response using RAG
    response_text = str(response).strip() if str(response).strip() else "Not found in source documents." # fall back for empty response
    print('Answer:')
    print(response_text)
    print('Sources:')
    for node in response.source_nodes:
        meta = node.metadata
        print(f"[{meta.get('file_name', '?')} p.{meta.get('source', '?')}] score: {node.score:.2f}")
    return response

if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(KV_SAMPLE_PATH, "r") as f:
        keys = list(json.load(f).keys())                                                    # load simplified keys for output instead of bulky questions

    with open(QUESTION_PATH, "r") as f:
        questions = [line.strip() for line in f if line.strip()]                            # skips blank lines

    pdf_files = [f for f in os.listdir(RAW_DIR) if f.endswith(".pdf")]
    doc_name = os.path.splitext(pdf_files[0])[0]                                            # give output json file same name as pdf file name
    record = {k: "" for k in keys}                                                          # prepopulate all key-value pairs, values initialized as empty, some questions don't have answer

    for i, q in enumerate(questions):
        print(f"Question:  {q}")
        response = answer(q)
        record[keys[i]] = str(response).strip()                                             # also record in json file

    out_path = os.path.join(OUTPUT_DIR, f"{doc_name}.json")                                 # define output path
    with open(out_path, "w") as f:                                                          # save as json
        json.dump(record, f, indent=4)
    print(f"response saved to {out_path}")

    chroma_client = chromadb.PersistentClient(path=VECTORSTORE_DIR)                         # get client reference to close it for pipeline mode
    chroma_client.close()