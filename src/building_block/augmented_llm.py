# LLM is stateless, it'll need memory to keep track of the conversation history
# LLM is language model, it'll need a tool set to interact with environment
# Invoke LLM, doesn't need anything funcy, a list of messages will do the work


from dotenv import load_dotenv
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from tool.tool_math import tools

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


#################### MEMORY ####################


messages: list[BaseMessage] = [
    SystemMessage(content="You are a helpful assistant that answers questions from humans. You have access to a set of tools, for those suitable questions, try to answer the question with provided tools. If no tool can be found to answer the question, return message - I don't know."),
    HumanMessage(content="My name is Bob."),
    AIMessage(content="Hello Bob! My name is Alice. How can I assist you today?"),
    HumanMessage(content="What's the common greeting in Chinese?"),
    AIMessage(content="The common greeting in Chinese is '你好' (Nǐ hǎo), which means 'Hello'."),
    HumanMessage(content="What's your name, and what's mine?"),
]


##################### TOOL ####################
llm_with_tools = llm.bind_tools(tools)

# The function below is bridging call name and call function.
# It's a dictionary with (str, function), where str is the name of the
# tool, and function is the tool function, which is a callable.
name2call = {tool.name: tool.func for tool in tools}


##################### INVOKE - with memory ####################
response = llm_with_tools.invoke(messages)
print(response)
messages.append(response)


##################### INVOKE - with tools ####################
messages.append(HumanMessage(content="What is 12**2.5?"))
tool_response = llm_with_tools.invoke(messages)
messages.append(tool_response)
if isinstance(tool_response, AIMessage) and tool_response.tool_calls:
    # tool_response.tool_calls is a list of dict, each dict contains "name" and "args"
    # tool_response.tool_calls[0]["name"] is the name of the tool, tool_response.tool_calls[0]["args"] is the arguments of the tool
    # name2call take the name from tool_calls and return the function, then we
    # call the function with the arguments from tool_calls
    result = name2call[tool_response.tool_calls[0]["name"]](
        **tool_response.tool_calls[0]["args"])
    messages.append(AIMessage(content=f"Result: {str(result)}"))

for msg in messages:
    print(msg.content)
