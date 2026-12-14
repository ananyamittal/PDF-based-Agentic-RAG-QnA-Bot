from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

def process_documents(path):

    loader = PyPDFDirectoryLoader(path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splitted_docs = splitter.split_documents(documents=documents)

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

    vector_stores = InMemoryVectorStore.from_documents(
        documents=splitted_docs,
        embedding=embeddings
    )

    llm = ChatGroq(model="openai/gpt-oss-20b")

    @tool
    def retrieve_context(query:str):
        """ You have to retrieve data from the PDFs and answer query"""
        context = ""

        docs = vector_stores.similarity_search(query=query, k=3)
        for doc in docs:
            context += doc.page_content + "\n\n"

        return context

    system_prompt = """
                        You are a helpful assistant that answers questions using retrieved context. 
                        My knowledge base consists of the details from the uploaded document. 
                        ALWAYS use the `retrieve_context` tool for questions requiring external knowledge.
                    """
    
    agent = create_agent(
        model=llm,
        tools=[retrieve_context],
        checkpointer=InMemorySaver(),
        system_prompt=system_prompt
    )

    st.session_state.agent = agent
    st.session_state.document_uploaded = True

st.subheader("PDF-based Agentic RAG QnA Bot")

# Upload UI

if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(label="Select PDF Files", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        with st.spinner("Processing.."):
            path = "./docs_uploaded/"
            for file in uploaded:
                with open(path + file.name, "wb") as f:
                    f.write(file.getvalue())

            process_documents(path)
            st.rerun()

# Chat UI

if st.session_state.document_uploaded and st.session_state.agent:

    for message in st.session_state.messages    :
            role = message["role"]
            content = message["content"]
    
            st.chat_message(role).markdown(content)

    query = st.chat_input("Ask anything related to the PDF ?")
    
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        st.chat_message("user").markdown(query)
        response = st.session_state.agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            {"configurable": {"thread_id": 1}}
        )

        answer = response["messages"][-1].content
        st.session_state.messages.append({"role": "ai", "content": answer})
        st.chat_message("ai").markdown(answer)  


