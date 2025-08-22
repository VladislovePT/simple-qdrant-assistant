from langchain_openai import ChatOpenAI
from langchain.vectorstores import Qdrant
from langchain.embeddings.openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

from .config import settings

# Initialize Qdrant + embeddings
client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

qdrant = Qdrant(
    client=client,
    collection_name="house_docs",
    embeddings=embeddings
)

def retrieve(query:str) -> str:
    """Retrieve documents from Qdrant based on the query.
    Args:
        query (str): The query string to search for.
    """
    response = qdrant.similarity_search(query=query, k=1)

    return response[0].page_content

# Configure LLM
llm = ChatOpenAI(model=settings.MODEL)
llm_with_tools = llm.bind_tools([retrieve])

def run_chain(user_message: str) -> str:
    """Run the tool-enabled LLM pipeline with user input."""
    messages = [
        SystemMessage(content="You are a helpful assistant tasked with responding to questions from given sources."),
        HumanMessage(content=user_message),
    ]

    ai_msg = llm_with_tools.invoke(messages)
    messages.append(ai_msg)

    # Handle tool calls
    if ai_msg.tool_calls:
        for tool_call in ai_msg.tool_calls:
            if tool_call["name"] == "retrieve":
                result = retrieve(**tool_call["args"])
                tool_msg = ToolMessage(
                    content=result,
                    tool_call_id=tool_call["id"]
                )
                messages.append(tool_msg)
        ai_msg = llm_with_tools.invoke(messages)

    return ai_msg.content
