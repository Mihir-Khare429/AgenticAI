import os
from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, END
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_core.runnables.graph import MermaidDrawMethod

# Desiging the memory of agent

class State(TypedDict):
    """State of the agent."""
    text: str
    classification: str
    entities: List[str]
    summary: str

llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=0)

def classification_node(state: State):
    prompt = PromptTemplate(
        input_variables=["text"],
        template="Classify the following text into one of the following categories: News, Blog, Research, or other. Text: {text}"
    )

    message = HumanMessage(content=prompt.format(text=state["text"]))
    classification = llm(message).content.strip()

    return {"classification": classification}