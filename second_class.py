from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ============================================================
# 1. GEMINI API KEY
# ============================================================

api_key = "YOUR_API_KEY"


# ============================================================
# 2. INITIALIZE GEMINI MODEL
# ============================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0.7,
    google_api_key=api_key
)


# ============================================================
# 3. PROMPT TEMPLATE
# ============================================================

template = """
You are a helpful AI assistant.

Current user question:
{topic}

Answer the user in a helpful and clear way.
"""


prompt = PromptTemplate.from_template(template)


# ============================================================
# 4. TEST PROMPT TEMPLATE
# ============================================================

# PromptTemplate sirf prompt ko format karta hai.
# Abhi hum LLM ko call nahi kar rahe.

formatted_prompt = prompt.invoke({
    "topic": "What is FastAPI?"
})

print("\nFormatted Prompt:")
print(formatted_prompt)


# ============================================================
# 5. OUTPUT PARSER
# ============================================================

parser = StrOutputParser()


# ============================================================
# 6. CREATE LANGCHAIN PIPELINE
# ============================================================

chain = prompt | llm | parser


# ============================================================
# 7. TEST CHAIN
# ============================================================

response = chain.invoke({
    "topic": "What is FastAPI?"
})

print("\nAI Response:")
print(response)


# ============================================================
# 8. MEMORY
# ============================================================

# Conversation history ko store karne ke liye
history = ""


# ============================================================
# 9. MEMORY PROMPT
# ============================================================

memory_template = """
You are a helpful AI assistant.

Here is the conversation history:
{history}

Current user question:
{topic}

Use the conversation history to understand the context.

If the user's name was mentioned in the conversation history,
remember the user's name.

Answer the current user question.
"""


memory_prompt = PromptTemplate.from_template(
    memory_template
)


# ============================================================
# 10. MEMORY CHAIN
# ============================================================

memory_chain = memory_prompt | llm | parser


# ============================================================
# 11. CHAT LOOP
# ============================================================

print("\n======================================")
print("AI Chatbot Started")
print("Type 'exit' to stop the chatbot.")
print("======================================")


while True:

    # Take user input
    topic = input("\nYou: ")


    # Exit condition
    if topic.lower() == "exit":
        print("\nChatbot stopped.")
        break


    # ========================================================
    # 12. RUN MEMORY CHAIN
    # ========================================================

    response = memory_chain.invoke({
        "history": history,
        "topic": topic
    })


    # ========================================================
    # 13. PRINT AI RESPONSE
    # ========================================================

    print("\nAI:", response)


    # ========================================================
    # 14. UPDATE CONVERSATION HISTORY
    # ========================================================

    history += f"""
    User: {topic}
    AI: {response}
    """


    # ========================================================
    # 15. VIEW CURRENT MEMORY
    # ========================================================

    print("\n--- Conversation History ---")
    print(history)



