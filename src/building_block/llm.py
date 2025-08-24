from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that answers questions from humans."),
        ("human", "{input}"),
    ])

llm_chain = {
    "input": lambda x: x["input"]
} | prompt | llm

response = llm_chain.invoke(
    {"input": "What do you consider as a good IT System deployment?"})
print(response)
