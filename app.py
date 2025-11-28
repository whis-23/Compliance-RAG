import streamlit as st
import pandas as pd
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm

from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader, Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

# Load environment variables
load_dotenv()

# Constants
RULES_FILE_PATH = "compliance_rules.json"
DATA_DIR = "datasets"
CHROMA_PATH = "chroma_db_compliance"

st.set_page_config(page_title="Policy Compliance Checker", page_icon="🛡️", layout="wide")

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #11998e 0%, #38ef7d 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
    }
    .stButton > button {
        border-radius: 10px;
        background-color: #11998e;
        color: white;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .compliant {
        color: #28a745;
        font-weight: bold;
    }
    .non-compliant {
        color: #dc3545;
        font-weight: bold;
    }
    .missing {
        color: #ffc107;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header"><h1>🛡️ Policy Compliance Checker & Assistant</h1><p>Automated policy auditing and intelligent Q&A system</p></div>', unsafe_allow_html=True)

@st.cache_resource
def initialize_system():
    """Initialize the compliance system with vector store and LLM"""
    # API Key setup
    if "GOOGLE_API_KEY" not in os.environ:
        os.environ["GOOGLE_API_KEY"] = st.secrets.get("GOOGLE_API_KEY") or ""
    
    # Load compliance rules
    with open(RULES_FILE_PATH, 'r') as f:
        rules = json.load(f)
    
    # Check if Chroma DB already exists
    if os.path.exists(CHROMA_PATH) and os.path.exists(os.path.join(CHROMA_PATH, "chroma.sqlite3")):
        print("Loading existing Chroma DB...")
        embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004")
        vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings
        )
    else:
        print("Creating new Chroma DB...")
        # Load all documents from data directory
        data_path = Path(DATA_DIR)
        all_docs = []
        
        # File type loaders mapping
        file_loaders = {
            '.pdf': PyPDFLoader,
            '.txt': TextLoader,
            '.csv': CSVLoader,
            '.xlsx': UnstructuredExcelLoader,
            '.docx': Docx2txtLoader,
            '.json': JSONLoader
        }
        
        for ext, loader_class in file_loaders.items():
            files = list(data_path.glob(f'**/*{ext}'))
            
            for file_path in files:
                try:
                    if ext == '.csv' and "Task1_data.csv" in file_path.name:
                        loader = loader_class(str(file_path), encoding="utf-8", source_column="transcription")
                    else:
                        loader = loader_class(str(file_path))
                    
                    loaded_docs = loader.load()
                    all_docs.extend(loaded_docs)
                    
                except Exception as e:
                    print(f"Failed to load {file_path}: {e}")
        
        # Filter for policy documents
        policy_docs = [d for d in all_docs if "Task2_data.pdf" in d.metadata.get("source", "")]
        if not policy_docs:
            policy_docs = all_docs
        
        # Process documents into LangChain format
        processed_docs = []
        for doc in policy_docs:
            new_doc = Document(
                page_content=doc.page_content, 
                metadata={"source": doc.metadata.get("source", "unknown")} 
            )
            processed_docs.append(new_doc)
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        documents = text_splitter.split_documents(processed_docs)
        
        # Create embeddings and vector store
        embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004")
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=CHROMA_PATH
        )
    
    # Initialize LLM and chains
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    system_prompt_template = (
        "You are a strict Compliance Officer. Your primary task is to evaluate compliance based on the provided policy context below. "
        "You must use **ONLY** the provided context to make your assessment. Do not use any external knowledge. "
        "If the context does not contain information about the rule, you must state clearly: 'Insufficient information to assess compliance.' "
        "For every assessment, you **MUST** provide evidence from the context and suggest remediation if needed."
        "\n\nContext:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt_template),
        ("human", "Rule Category: {category}\nRule: {rule}\n\nPlease assess compliance with this rule."),
    ])
    
    document_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, document_chain)
    
    return rules, vectorstore, rag_chain, llm

def run_compliance_audit(rules, rag_chain):
    """Run compliance audit on all rules"""
    audit_results = []
    
    for rule in rules:
        try:
            # Use the RAG chain to assess compliance
            response = rag_chain.invoke({
                "input": f"Rule Category: {rule['category']}\nRule: {rule['rule']}",
                "category": rule['category'],
                "rule": rule['rule']
            })
            
            # Parse the response
            answer = response.get("answer", "")
            
            # Simple parsing to extract status, evidence, and remediation
            status = "Unknown"
            evidence = ""
            remediation = ""
            
            if "Compliant" in answer:
                status = "Compliant"
            elif "Non-Compliant" in answer:
                status = "Non-Compliant"
            elif "Insufficient information" in answer:
                status = "Missing"
            
            # Extract evidence and remediation
            lines = answer.split('\n')
            for line in lines:
                if "evidence" in line.lower() or "Evidence:" in line:
                    evidence = line.replace("Evidence:", "").replace("evidence:", "").strip()
                elif "remediation" in line.lower() or "Remediation:" in line:
                    remediation = line.replace("Remediation:", "").replace("remediation:", "").strip()
            
            audit_results.append({
                "Rule ID": rule['id'],
                "Category": rule['category'],
                "Rule": rule['rule'],
                "Severity": rule['severity'],
                "Status": status,
                "Evidence": evidence,
                "Remediation": remediation
            })
            
        except Exception as e:
            audit_results.append({
                "Rule ID": rule['id'],
                "Category": rule['category'],
                "Rule": rule['rule'],
                "Severity": rule['severity'],
                "Status": "Error",
                "Evidence": str(e),
                "Remediation": "Check logs"
            })
    
    return pd.DataFrame(audit_results)

def answer_policy_question(query, vectorstore, llm):
    """Answer a policy question using RAG"""
    # Simple retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # Get relevant documents
    docs = retriever.get_relevant_documents(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    if context:
        prompt = f"""You are a Policy Expert. Answer the user's question based ONLY on the following policy context.
        
Context:
{context}

Question: {query}

Answer:"""
        
        try:
            response = llm.invoke(prompt)
            return response.content, context, docs
        except Exception as e:
            return f"Error: {e}", "", []
    else:
        return "No relevant policy information found.", "", []

# Initialize system
try:
    rules, vectorstore, rag_chain, llm = initialize_system()
    st.success("Compliance System Initialized")
except Exception as e:
    st.error(f"Failed to initialize: {e}")
    st.stop()

tab1, tab2 = st.tabs(["📊 Compliance Audit", "💬 Policy Chat Agent"])

with tab1:
    st.header("🔍 Automated Compliance Audit")
    st.markdown("Evaluate policy documents against predefined security and compliance rules.")
    
    if st.button("🚀 Run Compliance Check", use_container_width=True):
        with st.spinner("🔄 Analyzing policies against rules..."):
            df = run_compliance_audit(rules, rag_chain)
            
            # Metrics
            compliant_count = df[df['Status'] == 'Compliant'].shape[0]
            non_compliant_count = df[df['Status'] == 'Non-Compliant'].shape[0]
            missing_count = df[df['Status'] == 'Missing'].shape[0]
            total_rules = len(df)
            compliance_rate = (compliant_count / total_rules * 100) if total_rules > 0 else 0
            
            st.markdown("### 📊 Audit Summary")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("✅ Compliant", compliant_count, f"{compliant_count/total_rules*100:.1f}%")
            col2.metric("❌ Non-Compliant", non_compliant_count, f"{non_compliant_count/total_rules*100:.1f}%")
            col3.metric("⚠️ Missing", missing_count, f"{missing_count/total_rules*100:.1f}%")
            col4.metric("📈 Compliance Rate", f"{compliance_rate:.1f}%")
            
            st.markdown("### 📋 Detailed Results")
            st.dataframe(df, use_container_width=True, height=400)
            
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Report CSV", csv, "compliance_report.csv", "text/csv", use_container_width=True)

    st.subheader("Defined Rules")
    st.json(rules)

with tab2:
    st.header("💬 Policy Q&A Agent")
    st.markdown("Get instant answers from your policy documents using AI-powered search.")
    
    # Initialize session state for query
    if "query_input" not in st.session_state:
        st.session_state["query_input"] = ""

    sample_questions = [
        "What is the policy on remote work?",
        "How often should passwords be changed?",
        "Are we allowed to use personal devices for work?",
        "What is the procedure for reporting a security incident?",
        "Can I forward work emails to my personal account?"
    ]
    
    st.markdown("**💡 Sample Questions (Click to use):**")
    cols = st.columns(2)
    for i, q in enumerate(sample_questions):
        if cols[i % 2].button(f"🔹 {q}", key=f"btn_{i}", use_container_width=True):
            st.session_state["query_input"] = q
            st.rerun()

    query = st.text_input("Ask a question:", key="query_input")
    
    if query:
        with st.spinner("Searching policies..."):
            answer, context, docs = answer_policy_question(query, vectorstore, llm)
            
            if answer and "No relevant policy information found" not in answer:
                st.markdown("### 📝 Answer")
                st.info(answer)
                
                with st.expander("View Source Context"):
                    # Clean up context for display
                    cleaned_context = context.replace("\n", " ").strip()
                    st.markdown(cleaned_context)
                    
                    st.markdown("**Source Documents:**")
                    for i, doc in enumerate(docs):
                        st.markdown(f"- {doc.metadata.get('source', 'Unknown source')}")
            else:
                st.warning("No relevant policy information found.")
