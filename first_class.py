import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

def test_gemini_setup():
    print("🔄 Initializing environment...")
    
    # 1. Load .env file
    load_dotenv()
    
    # 2. Check API Key presence
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ Error: GOOGLE_API_KEY not found in your .env file or environment.")
        return

    print("✅ API Key located.")

  
    try:
        print("🤖 Connecting to Gemini-3.5-flash...")

        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", google_api_key=api_key)
        
        print("🛰️ Sending test invocation...")
        while True:
            
            response = llm.invoke([HumanMessage(content=input("YOU: "))])      
    
            print("Bot:",response.text)
        
    except Exception as e:
        print(f"\n❌ Execution Failed: {e}")
        print("💡 Debug Tip: Check your internet connection or verify if your API key is valid.")

if __name__ == "__main__":
    test_gemini_setup()