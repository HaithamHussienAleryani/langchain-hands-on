"""Stage 2: turn a messy complaint into clean data (templates + output parsers).

WHY THIS USE CASE MATTERS
Customers write free text, but your code needs fields: an order number to look
up, an issue type to route on. Turning text into validated data is one of the
most common jobs for an LLM, and it lets the rest of your program use the answer.
"""

from typing import Literal

from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

llm = ChatOllama(model="llama3.2:1b", temperature=0)

complaints = [
    "Hi, this is Sara. Order 4417 was meant to arrive last Monday and there is still no sign of it!!",
    "I'm Omar, order 5820. I opened the box and the left sole is completely torn.",
    "You sent me size 38 boots, I ordered white sneakers. Fix this please.",
]

# TODO 1: finish the Complaint class with these fields:
#           customer_name: str | None
#           order_number:  str | None
#           issue:         Literal["late", "damaged", "wrong_item", "other"]
#           summary:       str
#         hint: name: type = Field(description="...")
#
# WHY: this class is the contract between the LLM and your code. The descriptions
#      are sent to the model, so they are part of your prompt.


class Complaint(BaseModel):
    pass


# TODO 2: build a ChatPromptTemplate with two messages:
#           system: "Extract the complaint details.\n{format_instructions}"
#           user:   "{complaint}"
#         then fill in format_instructions once, with .partial(format_instructions=...)
#         hint: JsonOutputParser(pydantic_object=Complaint).get_format_instructions()
#
# WHY: a template separates the fixed instructions from the text that changes, so
#      one prompt works for every complaint.


# TODO 3: build the chain prompt | llm | JsonOutputParser, then loop over the
#         complaints and print each result.
#         Compare every field with the original text. What is wrong?
#
# WHY: valid JSON is not the same as correct data. JsonOutputParser only checks
#      that the output is JSON. It doesn't enforce your Complaint rules.


# TODO 4: swap in PydanticOutputParser(pydantic_object=Complaint) and run it again.
#         Wrap the call in try/except and print the error.
#
# WHY: an error you can see is safer than bad data saved silently. This parser
#      checks the fields and the allowed issue values.


# TODO 5: skip the parser: llm.with_structured_output(Complaint).invoke(complaint)
#         Look closely at the third complaint, which has no name or order number.
#
# WHY: this is the modern approach: the schema is passed to the model API itself.
#      It fixes the format, but can the model still make up a value?
