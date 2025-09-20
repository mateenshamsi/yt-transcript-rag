from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

model = ChatOpenAI(
    model="gpt-4o-mini",
    openai_api_key=OPENROUTER_API_KEY,
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.7,
    max_tokens=800
)

video_id = "nyZ7DTnGIgc"
try:
    transcript_api = YouTubeTranscriptApi()
    transcript_data = transcript_api.fetch(video_id)
    print("Transcript fetched successfully.")
    if isinstance(transcript_data, list):
        transcript_text = " ".join(chunk["text"] for chunk in transcript_data)
    else:
        transcript_text = str(transcript_data)
    print(f"Transcript length: {len(transcript_text)} characters\n")
except TranscriptsDisabled:
    print("Transcript is disabled for this video.")
    transcript_text = ""
except Exception as e:
    print(f"Error: {e}")
    transcript_text = ""

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
text_split = splitter.create_documents([transcript_text])
print(f"Transcript split into {len(text_split)} chunks.")

texts = [doc.page_content for doc in text_split]
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = FAISS.from_texts(texts, embedding=embeddings)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
print("Vector store created successfully with HuggingFace embeddings.")

prompt = PromptTemplate(
    template="""You are a helpful assistant analyzing a YouTube video transcript.
    
Answer the question based ONLY on the provided transcript context below.
If the transcript doesn't contain enough information, say "I don't have enough information to answer that."
Be specific and provide detailed answers when the information is available.

Context from transcript:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"]
)

def format_doc(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text

parallelChain = RunnableParallel({
    "context": retriever | RunnableLambda(format_doc),
    "question": RunnablePassthrough()
})

result = parallelChain.invoke("Is Docker mentioned in the video?")
print("Question:", result['question'])
print("\nRelevant Context Found:")
print(result['context'])

parser = StrOutputParser()
main_chain = parallelChain | prompt | model | parser

print("\nQuestion: Is Docker mentioned in the video?")
answer1 = main_chain.invoke("Is Docker mentioned in the video?")
print("Answer:", answer1)

print("\nQuestion: Can you summarize the video?")
answer2 = main_chain.invoke("Can you summarize the video?")
print("Summary:", answer2)

print("\nAnalysis Complete.")
