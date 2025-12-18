"""
Interactive Medical RAG Chatbot CLI
"""

import sys
from src.chatbot import MedicalRAGChatbot


def print_banner():
    """Print welcome banner."""
    print("\n" + "=" * 60)
    print("  🏥 Medical RAG Chatbot")
    print("  Powered by BioMistral-7B + PubMedBERT + Qdrant")
    print("=" * 60)
    print("\nCommands:")
    print("  /quit    - Exit the chatbot")
    print("  /clear   - Clear conversation history")
    print("  /sources - Show sources from last response")
    print("\n" + "=" * 60)


def print_sources(sources):
    """Print source documents."""
    print("\n" + "-" * 60)
    print("📚 Sources:")
    print("-" * 60)
    
    for i, doc in enumerate(sources, 1):
        source = doc['metadata'].get('source', 'Unknown')
        page = doc['metadata'].get('page', '')
        score = doc.get('score', 0)
        
        page_info = f" (Page {page})" if page else ""
        print(f"\n[{i}] {source}{page_info} - Score: {score:.3f}")
        print(f"    {doc['text'][:200]}...")
    
    print("-" * 60)


def main():
    """Main interactive loop."""
    try:
        # Initialize chatbot
        chatbot = MedicalRAGChatbot()
        print_banner()
        
        last_sources = []
        last_grounding = None
        
        while True:
            try:
                # Get user input
                user_input = input("\n💬 You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() == '/quit':
                    print("\n👋 Goodbye!")
                    break
                
                elif user_input.lower() == '/clear':
                    chatbot.clear_history()
                    continue
                
                elif user_input.lower() == '/sources':
                    if last_sources:
                        print_sources(last_sources)
                    else:
                        print("\n⚠️  No sources available. Ask a question first!")
                    continue
                
                # Process query
                result = chatbot.query(user_input)
                
                # Display response
                print(f"\n🤖 Assistant: {result['response']}")
                
                # Display metadata
                grounding = result['grounding_check']
                confidence_emoji = "🟢" if grounding['confidence'] == 'high' else "🟡" if grounding['confidence'] == 'medium' else "🔴"
                print(f"\n📊 Retrieved from {result['num_sources']} sources")
                print(f"{confidence_emoji} Confidence: {grounding['confidence'].upper()} (Grounding: {grounding['overlap_ratio']:.1%})")
                
                # Save sources for /sources command
                last_sources = result['sources']
                last_grounding = grounding
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("Please try again or type /quit to exit")
    
    except Exception as e:
        print(f"\n❌ Failed to initialize chatbot: {e}")
        print("\nPlease ensure:")
        print("1. You have run 'python ingest_data.py' to load documents")
        print("2. Your .env file is configured correctly")
        print("3. All dependencies are installed")
        print("4. The GGUF model file exists in the correct location")
        sys.exit(1)


if __name__ == "__main__":
    main()
