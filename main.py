from dotenv import load_dotenv
import os
from langchain_core.messages import HumanMessage, AIMessage

# from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_openai_tools_agent, AgentExecutor
from todoist_api_python.api import TodoistAPI


load_dotenv()

todoist_api_key = os.getenv("TODOIST_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY3")


todoist = TodoistAPI(todoist_api_key)


@tool
def add_task(task, desc=None):
    """Add a new task to the user's list. Use this when the user wants to create or add tasks."""

    todoist.add_task(content=task, description=desc)


@tool
def show_task():
    """Show all the tasks from Todoist. Use this tool when user wants to see their tasks"""

    results_paginator = todoist.get_tasks()
    tasks = []
    for task_list in results_paginator:
        for task in task_list:
            tasks.append(task.content)
    return tasks


tools = [add_task, show_task]
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=gemini_api_key,
    temperature=0.3,
)

system_prompt = """
You are a helpful assistant. You will help he user add tasks. 
You will also help the user show existing tasks. 
If the user asks to show or see the tasks: for example "show me the task" 
print out the tasks to the user, Print them in bullet list format. 
"""

prompt = ChatPromptTemplate(
    [
        ("system", system_prompt),
        MessagesPlaceholder("history"),
        ("user", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ]
)

# chain = prompt | llm | StrOutputParser()

agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

# response = chain.invoke({"input": user_input})

history = []
while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue

    response = agent_executor.invoke({"input": user_input, "history": history})

    print(response["output"])

    history.extend(
        [HumanMessage(content=user_input), AIMessage(content=response["output"])]
    )
