
# Medical QA System Setup

This project integrates a React frontend with a Python RAG (Retrieval-Augmented Generation) backend for medical question answering.

## Prerequisites

1. **Python 3.8+** installed
2. **Node.js** installed (for the React frontend)
3. **PubMed Dataset**: Download the required dataset file

## Setup Instructions

### 1. Download the Dataset

```bash
# Download and extract the PubMed dataset
wget ftp://ftp.ncbi.nlm.nih.gov/pubmed/baseline/pubmed25n0001.xml.gz
gunzip pubmed25n0001.xml.gz
```

Make sure the `pubmed25n0001.xml` file is in the root directory of your project.

### 2. Install Python Dependencies

```bash
# Install the required Python packages
pip install -r requirements.txt
```

### 3. Start the Backend API Server

```bash
# Start the Flask API server
python api/app.py
```

The API server will start on `http://localhost:5000`

### 4. Start the Frontend (if not already running)

In a separate terminal:
```bash
# The frontend should already be running in Lovable
# If you need to start it locally:
npm install
npm run dev
```

## Usage

1. Make sure both the backend API server and frontend are running
2. The frontend will show "API Online" when connected successfully
3. Enter your medical question in the text area
4. Select your preferred retrieval method:
   - **BM25**: Fast keyword-based search
   - **BioBERT**: AI-powered semantic search
   - **Hybrid**: Combined approach (recommended)
4. Click "Get Answer" to process your query

## API Endpoints

- `GET /api/health` - Check if the API is running
- `POST /api/query` - Process a medical query
- `GET /api/methods` - Get available retrieval methods

## Troubleshooting

- **"API Offline" message**: Make sure you've started the Python server with `python api/app.py`
- **Module import errors**: Check that all dependencies are installed with `pip install -r requirements.txt`
- **Dataset not found**: Ensure `pubmed25n0001.xml` is in the root directory
- **CORS errors**: The Flask server includes CORS headers, but make sure both servers are running on the expected ports

## Notes

- The system uses Azure OpenAI for answer generation
- BioBERT is used for semantic embeddings
- FAISS is used for efficient similarity search
- The first query may take longer as models are loaded
