from openai import OpenAI
import os
import numpy
from dotenv import load_dotenv

load_dotenv()

client=OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

KB_FOLDER=os.getenv("KB_FOLDER")

#get the embedding of a text from embedding model
def get_embedding(text):
    response=client.embeddings.create(
        model=os.getenv("EMBED_MODEL"),
        input=text
    )
    return response.data[0].embedding

#get the cosine similarity between two vectors
def cosine_similarity(A,B):
    dot_prod=numpy.dot(A,B)
    norm_a=numpy.linalg.norm(A)
    norm_b=numpy.linalg.norm(B)
    return dot_prod/(norm_a*norm_b)


#step-1 load the documents
def load_documents(folder=KB_FOLDER):
    documents=[]
    for filename in sorted(os.listdir(KB_FOLDER)):
        if not filename.endswith(".txt"):
            continue
        path=os.path.join(folder,filename)
        with open(path,"r",encoding="UTF-8") as f:
            documents.append(
                {
                    "source":filename,
                    "text":f.read()
                }
            )
    return documents

#step-2 create embeddings of knowledge base
def add_embedding(documents):
    for doc in documents:
        vector=get_embedding(doc["text"])
        doc["vector"]=vector
    return documents

#step-3 search
def search(query,documents,top_k=3):
    query_vector=get_embedding(query)
    results=[]
    for doc in documents:
        score=cosine_similarity(query_vector,doc["vector"])
        results.append(
            {
                "score":float(score),
                "source":doc["source"],
                "size":len(doc["text"])
            }
        )
    results.sort(key=lambda x:x["score"],reverse=True)
    return results[:top_k]

#step-4 test
def test(user_query,documents,top_k=3):
    print(f"Query:{user_query}")
    results=search(user_query,documents,top_k)
    for r in results:
        print(f" {r['score']:.2f} - {r['source']} - {r['size']}")


documents=load_documents()
print(documents[0])
'''documents=add_embedding(documents)
print(f"WE HAVE EMBEDDED {len(documents)} DOCUMENTS")

user_query="How much money can an employee claim for meals during official business trips?"

test(user_query,documents,3)'''




