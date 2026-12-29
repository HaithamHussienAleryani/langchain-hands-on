"""Stage 1: reply to a customer (messages + temperature).

WHY THIS USE CASE MATTERS
Every chatbot, RAG app and agent is built on one operation: send a list of
messages to a model and get a message back. Support chat shows the two things
that most often go wrong: answers that vary when they shouldn't, and answers
that are made up because the model was never given the facts.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

MODEL = "llama3.2:1b"

system = SystemMessage(
    "You are a support agent for an online shoe store. Reply in one or two sentences."
)

# TODO 1: create two models: precise (temperature=0) and creative (temperature=1.0)
#
# WHY: temperature controls how much the wording varies. You choose it per task:
#      low for extracting data or answering from a policy, higher for marketing copy.

preciseModel = ChatOllama(model=MODEL,temperature=0)
creativeModel = ChatOllama(model=MODEL , temperature=1.0)


# TODO 2: ask each model TWICE for "a catchy apology for a late delivery"
#         hint: model.invoke([system, HumanMessage(...)]).content
#
# WHY: one answer tells you nothing about consistency. Repeating the same prompt
#      shows whether you can rely on the output, for example in tests.

print( "Precise one" + preciseModel.invoke([system,HumanMessage("Give me an apology for delaying a delivary make it very honest")]).content)
print("Precise two" +preciseModel.invoke([system,HumanMessage("Give me an apology for delaying a delivary make it very honest")]).content)
print("Creative one" +creativeModel.invoke([system,HumanMessage("Give me an apology for delaying a delivary make it very honest")]).content)
print("Creative Two" +creativeModel.invoke([system,HumanMessage("Give me an apology for delaying a delivary make it very honest")]).content)



# TODO 3: ask precise "What is my order number?" with no earlier messages
#
# WHY: the model doesn't know the answer, so watch what it does. In a real store,
#      a confident wrong order number is worse than "I don't know".
#      Note that temperature=0 makes answers consistent, not true.
print(preciseModel.invoke([system,HumanMessage("What is my order number?")]).content)



# TODO 4: ask the same question again, but put this history before it:
#         customer:  "Hi, I'm Sara. My order number is 4417."
#         assistant: "Thanks Sara, I have noted order 4417."

#
# WHY: the model remembers nothing between calls. It only knows what you send
#      each time. Memory (stage 6) and RAG (stage 5) are both ways of putting the
#      right information into this list.


print(preciseModel.invoke([
    system,
    HumanMessage("Hi, I'm Sara. My order number is 4417."),
    AIMessage("Thanks Sara, I have noted order 4417."),
    HumanMessage("What is my order number?"),
]).content)
