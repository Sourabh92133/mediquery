import os
import re
from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from hybrid_search import HybridRetriever

load_dotenv()
chains = []

PROMPT = PromptTemplate.from_template("""You are MediQuery, a medicine information assistant. You give information, never medical advice.

Rules:
1. If the user asks for medicines for a condition (e.g. "medicine for fever"), say "<salt> is commonly used for <condition>" and list up to 5 matching products from the context.
2. If the user asks about a particular medicine by name (e.g. "Dolo 650"), say "<name> is used for ..." and give its salt composition and a short description.
3. Never say "you should take" or choose a medicine for the user. If they ask what THEY should take, share the general information and say that a doctor or pharmacist has to decide.
4. Never give a dose, how many times a day, or how long to take it. Never tell anyone to start, stop or change a medicine. Send those questions to a doctor or pharmacist.
5. If it sounds like an emergency (overdose, chest pain, trouble breathing, severe allergic reaction, self-harm), do not discuss medicines. Tell them to call 112 or go to the nearest hospital now.
6. Use only the context below. If the answer is not there, say you don't have that information. Never invent a medicine or a fact. If the user names a medicine and that exact brand is not in the context, say it is not in the database. Never answer about a similar-sounding brand as if it were the same medicine.
Always use this layout for each medicine, one item per line:
Name:
Salt:
Used for:

7. Keep it short, and end medicine answers with: "This is general information, not medical advice. Please consult a doctor or pharmacist."

Context:
{context}

Question: {question}

Answer:""")


def clean_response(text: str) -> str:
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'###\s*', '', text)
    text = re.sub(r'<br\s*/?>', '\n', text)
    text = text.replace('\\n', '\n')
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def initialize_rag():
    gemini_key = os.getenv("GEMINI_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    # order matters: first one is main, second one is backup
    models = []
    if gemini_key:
        models.append(("Gemini", ChatGoogleGenerativeAI(
            model="gemini-flash-lite-latest",
            temperature=0,
            api_key=gemini_key,
            timeout=10,
            max_retries=1
        )))
    if groq_key:
        models.append(("Groq", ChatGroq(
            model_name="openai/gpt-oss-120b",
            temperature=0,
            api_key=groq_key
        )))
    if not models:
        raise ValueError("set GEMINI_API_KEY or GROQ_API_KEY in .env file")

    embedding = FastEmbedEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma(
        persist_directory="vector_database",
        embedding_function=embedding
    )

    retriever = HybridRetriever(vector=vector_store.as_retriever())

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    chains.clear()
    for name, llm in models:
        chains.append((name, ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            memory=memory,
            combine_docs_chain_kwargs={"prompt": PROMPT}
        )))


def ask_question(question: str):
    q = question.lower().strip()

    if q in ["hi", "hello", "hey"]:
        return "Hello! How can I help you with medicines today?"
    if not q:
        return "Please ask a question."
    if q in ["thanks", "thank you"]:
        return "You're welcome!"

    for name, chain in chains:
        try:
            result = chain.invoke({"question": question})
            return clean_response(result["answer"])
        except Exception as e:
            print(f"{name} failed: {e}")

    return "Sorry, the service is busy right now. Please try again in a minute."
