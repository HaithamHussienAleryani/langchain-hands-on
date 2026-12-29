from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2:1b",temperature=0.7)
prompt = ChatPromptTemplate.from_messages([
    ("system","You are a very efficient assistant.. Answer in {style}"),
    ("user","{question}"),
    ])

chain = prompt | llm | StrOutputParser()



for chunk in chain.stream({"style": "two sentences", "question": "What is AI?"}):
    print(chunk, end="", flush=True)