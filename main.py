import ollama

language_model = "gemma:2b"
embedding_model = "nomic-embed-text:latest"

with open(r"C:\Users\kanak\Downloads\RAG\ollama_app\ollama\cat_facts.txt",
          "r", encoding="latin-1") as file:

    dataset = file.readlines()

VECTOR_DB=[]

def add_chunk_to_vector_db(chunk):
    embedding = ollama.embed(embedding_model,input=chunk)['embeddings'][0]
    VECTOR_DB.append((chunk,embedding))

for i, chunk in enumerate(dataset):
    add_chunk_to_vector_db(chunk)

def cosine_similarity(vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0
    return dot_product / (norm1 * norm2)

def retriever(query, top_k=3):
    query_embedding = ollama.embed(embedding_model, input=query)['embeddings'][0]
    similarities = []
    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return [chunk for chunk, _ in similarities[:top_k]]

instruction_prompt = "You are a helpful assistant that answers questions based on the provided context. Use the retrieved chunks to formulate your answer."

user_query = input()

stream = ollama.chat(
  model=language_model,
  messages=[
    {'role': 'system', 'content': instruction_prompt},
    {'role': 'user', 'content': user_query},
  ],
  stream=True,
)


stream = ollama.chat(
  model=language_model,
  messages=[
    {'role': 'system', 'content': user_query},
    {'role': 'user', 'content': user_query},
  ],
  stream=True,
)

print('Chatbot response:')
for chunk in stream:
  print(chunk['message']['content'], end='', flush=True)