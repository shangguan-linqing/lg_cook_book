# LLM is stateless, it'll need memory to keep track of the conversation history
# LLM is language model, it'll need a tool set to interact with environment
# Invoke LLM, doesn't need anything funcy, a list of messages will do the work


from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

load_dotenv()

llm = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

messages: list[BaseMessage] = [
    HumanMessage(content="My name is Bob."),
    AIMessage(content="Hello Bob! My name is Alice. How can I assist you today?"),
    HumanMessage(content="What's the common greeting in Chinese?"),
    AIMessage(content="The common greeting in Chinese is '你好' (Nǐ hǎo), which means 'Hello'."),
    HumanMessage(content="What's your name, and what's mine?"),
]

response = llm.invoke(messages)
print(response)
messages.append(AIMessage(content=response))

for msg in messages:
    print(msg.content)
