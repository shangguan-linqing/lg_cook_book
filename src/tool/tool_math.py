from langchain.tools import tool

@tool
def add(a:float, b:float) -> float:
    """Add two numbers."""
    return a + b

@tool
def subtract(a:float, b:float) -> float:
    """Subtract two numbers."""
    return a - b

@tool
def multiply(a:float, b:float) -> float:
    """Multiply two numbers."""
    return a * b

@tool
def divide(a:float, b:float) -> float:
    """Divide two numbers."""
    return a / b  

@tool
def power(a:float, b:float) ->float:
    """Exponentiate a number."""
    return (a ** b)


tools = [add, subtract, multiply, divide, power]