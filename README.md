# 🛡️ Policy Compliance Checker & Assistant

An AI-powered compliance auditing and policy Q&A system that uses RAG (Retrieval-Augmented Generation) to analyze company policies against compliance rules and provide intelligent answers to policy questions.

## 🌟 Features

- **🔍 Automated Compliance Audit**: Evaluates policy documents against predefined security and compliance rules
- **💬 Policy Q&A Agent**: Get instant answers from policy documents using AI-powered search
- **📊 Compliance Dashboard**: Visual metrics and detailed compliance reports
- **📥 Export Reports**: Download compliance audit results as CSV files
- **🚀 Fast Performance**: Uses ChromaDB for efficient vector storage and retrieval

## 🏗️ Architecture

- **Vector Database**: ChromaDB for storing and retrieving document embeddings
- **LLM**: Google Gemini 2.5 Flash for intelligent analysis and question answering
- **Embeddings**: Google text-embedding-004 for document vectorization
- **UI**: Streamlit for interactive web interface

## 📋 Prerequisites

- Python 3.8+
- Google Gemini API Key
- Policy documents in `datasets/` folder (PDF, TXT, CSV, Excel, Word, JSON)

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Navigate to project directory
cd Gemini-RAG-Project-Gen-AI-main

# Install dependencies
pip install -r requirements.txt
```

### 2. Set Up Environment Variables

Create a `.env` file with your Google API key:

```env
GOOGLE_API_KEY="your_google_gemini_api_key_here"
```

### 3. Prepare Your Documents

Place your policy documents in the `datasets/` folder:

```
datasets/
├── Task2_data.pdf          # Main policy document
├── other_policies.pdf      # Additional documents
├── policies.txt           # Text format policies
└── ...                    # Other supported formats
```

### 4. Run the Application

#### Option A: Streamlit Web Interface (Recommended)

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

#### Option B: Command Line Script

```bash
python compliance_script.py
```

## 📖 Usage

### Web Interface

The Streamlit app provides two main tabs:

#### 📊 Compliance Audit Tab
1. Click "🚀 Run Compliance Check"
2. View compliance metrics and detailed results
3. Download the audit report as CSV
4. Review the defined compliance rules

#### 💬 Policy Q&A Agent Tab
1. Use sample questions or type your own query
2. Get AI-powered answers based on your policy documents
3. View source context and document references

### Supported File Formats

- **PDF**: `.pdf`
- **Text**: `.txt`
- **CSV**: `.csv` (with special handling for medical transcription data)
- **Excel**: `.xlsx`
- **Word**: `.docx`
- **JSON**: `.json`

## 📊 Compliance Rules

The system evaluates against 15 predefined compliance rules across categories:

- **Data Protection & Encryption**
- **Identity & Access Management**
- **Acceptable Use Policy**
- **Remote Work & Network Security**
- **Security Incident Management**
- **Software & Application Security**
- **Data Governance & Retention**
- **Physical & Facility Security**
- **Information Security & Confidentiality**
- **Email & Communication Security**
- **Third-Party Risk Management**
- **Security Awareness & Training**
- **Mobile Device Management**

## 🔧 Configuration

### Customizing Compliance Rules

Edit `compliance_rules.json` to modify or add new rules:

```json
{
    "id": "R016",
    "category": "Your Category",
    "rule": "Your compliance rule description",
    "severity": "High/Medium/Low/Critical"
}
```

### Adjusting Vector Store Settings

In the code, you can modify:
- `chunk_size`: Default 1000 characters
- `chunk_overlap`: Default 200 characters
- `top_k`: Number of retrieved documents (default 3)

## 🗂️ Project Structure

```
├── app.py                    # Streamlit web application
├── compliance_script.py      # Command line compliance checker
├── compliance_rules.json     # Compliance rules configuration
├── requirements.txt          # Python dependencies
├── .env                     # Environment variables
├── datasets/                # Policy documents
├── chroma_db_compliance/    # Vector database (auto-created)
└── README.md               # This file
```

## 🐛 Troubleshooting

### Common Issues

1. **API Key Error**: Ensure your Google API key is correctly set in `.env`
2. **No Documents Found**: Make sure policy documents are in the `datasets/` folder
3. **ChromaDB Issues**: Delete `chroma_db_compliance/` folder to rebuild the database
4. **Memory Issues**: Reduce `chunk_size` or use smaller documents

### Performance Tips

- First run takes longer as it processes documents and creates embeddings
- Subsequent runs are much faster (loads existing ChromaDB)
- For large document sets, consider increasing RAM or using cloud storage

## 📝 License

This project is for educational and demonstration purposes. Please ensure you have proper licenses for any commercial use of the underlying AI models and libraries.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📞 Support

For issues and questions:
- Check the troubleshooting section above
- Review the code comments for detailed explanations
- Ensure all dependencies are properly installed

---

**Note**: This system uses AI models to analyze compliance. Always verify critical compliance decisions with human experts and legal counsel.
