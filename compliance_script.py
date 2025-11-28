import os
import json
import pandas as pd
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

# Load environment variables from .env file
load_dotenv()

# API Key setup
if "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] = getpass("Enter your Gemini API Key: ")

print("API Key set.")

# Constants
RULES_FILE_PATH = "compliance_rules.json"
DATA_DIR = "datasets"
CHROMA_PATH = "chroma_db_compliance"

print("Setup complete.")

# Load compliance rules
print(f"Loading compliance rules from {RULES_FILE_PATH}...")
with open(RULES_FILE_PATH, 'r') as f:
    rules = json.load(f)
print(f"Loaded {len(rules)} compliance rules")

# Check if Chroma DB already exists
if os.path.exists(CHROMA_PATH) and os.path.exists(os.path.join(CHROMA_PATH, "chroma.sqlite3")):
    print(f"Found existing Chroma DB at {CHROMA_PATH}. Loading...")
    print("\n1. Initializing Gemini Embedding Model (text-embedding-004)...")
    embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004")
    
    print("2. Loading existing vector store...")
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    print("Vector Store loaded successfully!")
else:
    print(f"No existing Chroma DB found. Creating new one at {CHROMA_PATH}...")
    
    # Load all documents from data directory
    print(f"1. Loading documents from {DATA_DIR}...")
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
        print(f"Found {len(files)} {ext} files")
        
        for file_path in files:
            try:
                if ext == '.csv' and "Task1_data.csv" in file_path.name:
                    loader = loader_class(str(file_path), encoding="utf-8", source_column="transcription")
                else:
                    loader = loader_class(str(file_path))
                
                loaded_docs = loader.load()
                print(f"Loaded {len(loaded_docs)} docs from {file_path}")
                all_docs.extend(loaded_docs)
                
            except Exception as e:
                print(f"Failed to load {file_path}: {e}")
    
    # Filter for policy documents (Task2_data.pdf if available, otherwise use all)
    policy_docs = [d for d in all_docs if "Task2_data.pdf" in d.metadata.get("source", "")]
    if not policy_docs:
        print("Task2_data.pdf not found, using all documents...")
        policy_docs = all_docs
    
    print(f"Using {len(policy_docs)} policy documents")
    
    # Process documents into LangChain format
    processed_docs = []
    print("2. Processing documents...")
    for doc in tqdm(policy_docs, desc="Processing documents"):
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
    
    print("3. Splitting documents into chunks...")
    documents = text_splitter.split_documents(processed_docs)
    print(f"Total documents loaded: {len(policy_docs)}")
    print(f"Total chunks created after splitting: {len(documents)}")
    
    print("\n4. Initializing Gemini Embedding Model (text-embedding-004)...")
    embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004")
    
    print("5. Creating Chroma vector store and running embeddings...")
    print("This may take a few minutes depending on your data size...")
    
    # Create vector store
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print("Vector Store creation complete! The compliance knowledge base is ready for RAG.")

print("1. Initializing Gemini LLM...")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

print("2. Setting up the Chroma Retriever...")
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

system_prompt_template = (
    "You are a strict Compliance Officer. Your primary task is to evaluate compliance based on the provided policy context below. "
    "You must use **ONLY** the provided context to make your assessment. Do not use any external knowledge. "
    "If the context does not contain information about the rule, you must state clearly: 'Insufficient information to assess compliance.' "
    "For every assessment, you **MUST** provide evidence from the context and suggest remediation if needed."
    "\n\nContext:\n{context}"
)

print("3. Defining the Compliance Assessment Prompt...")
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt_template),
    ("human", "Rule Category: {category}\nRule: {rule}\n\nPlease assess compliance with this rule."),
])

print("4. Creating the Document Combination Chain...")
document_chain = create_stuff_documents_chain(llm, prompt)

print("5. Creating the final Retrieval Chain...")
rag_chain = create_retrieval_chain(retriever, document_chain)

print("RAG Pipeline built successfully! Starting compliance audit...")

# Run compliance audit
audit_results = []
print(f"Starting audit on {len(rules)} rules...")

for rule in tqdm(rules, desc="Checking compliance"):
    print(f"Checking Rule {rule['id']}: {rule['category']}")
    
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
        
        # Extract evidence (look for quotes or specific references)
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
        print(f"Error processing rule {rule['id']}: {e}")
        audit_results.append({
            "Rule ID": rule['id'],
            "Category": rule['category'],
            "Rule": rule['rule'],
            "Severity": rule['severity'],
            "Status": "Error",
            "Evidence": str(e),
            "Remediation": "Check logs"
        })

# Convert to DataFrame and save results
df = pd.DataFrame(audit_results)
print("\n=== COMPLIANCE AUDIT RESULTS ===")
print(df)

# Save to CSV
output_file = "compliance_report.csv"
df.to_csv(output_file, index=False)
print(f"\nCompliance report saved to {output_file}")

# Summary statistics
print("\n=== SUMMARY ===")
status_counts = df['Status'].value_counts()
print(f"Total Rules: {len(rules)}")
for status, count in status_counts.items():
    percentage = (count / len(rules)) * 100
    print(f"{status}: {count} ({percentage:.1f}%)")
