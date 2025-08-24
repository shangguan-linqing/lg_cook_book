import asyncio
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that answers questions from humans. For any result, you must return the result in MarkDown format."),
        ("human", "{input}"),
    ])

llm_chain = {
    "input": lambda x: x["input"]
} | prompt | llm

async def print_stream(stream):
    async for event in stream:
        print(event)
        
async def main():
    stream = llm_chain.astream(
        {"input": "What do you consider as a good IT System deployment?"})
    await print_stream(stream)


if __name__ == "__main__":
    asyncio.run(main())

