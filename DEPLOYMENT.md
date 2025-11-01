# Amazon RAG System - Deployment Instructions

This document provides step-by-step instructions for deploying the RAG system using LlamaIndex with Amazon services.

## Prerequisites

- AWS Account with appropriate permissions
- Python 3.9+
- AWS CLI configured
- Git

## Architecture

- **PDF Processing**: Amazon Textract
- **Embeddings**: Amazon Bedrock (Titan Embeddings)
- **LLM**: Amazon Bedrock (Claude 3 Sonnet)
- **Vector Database**: Amazon OpenSearch Service
- **API Framework**: FastAPI

---

## Step 1: AWS Setup

### 1.1 Configure AWS Credentials

```bash
aws configure
```

Enter your:
- AWS Access Key ID
- AWS Secret Access Key
- Default region (e.g., us-east-1)
- Default output format (json)

### 1.2 Enable Amazon Bedrock Model Access

1. Go to AWS Console → Amazon Bedrock → Model access
2. Request access to the following models:
   - **Titan Embeddings G1 - Text** (`amazon.titan-embed-text-v1`)
   - **Claude 3 Sonnet** (`anthropic.claude-3-sonnet-20240229-v1:0`)
3. Wait for approval (usually instant for most models)

### 1.3 Create Amazon OpenSearch Domain

#### Option A: Using AWS Console

1. Go to AWS Console → Amazon OpenSearch Service
2. Click "Create domain"
3. Configure domain:
   - **Domain name**: `rag-opensearch-domain`
   - **Deployment type**: Development and testing (for dev) or Production (for prod)
   - **Version**: OpenSearch 2.11 or later
   - **Data nodes**: t3.small.search (for dev) or larger for production
   - **EBS storage**: 10 GB minimum
   - **Network**: VPC access (recommended) or Public access
   - **Fine-grained access control**: Enable
   - **Access policy**: Configure to allow your IAM user/role

4. Note the **OpenSearch endpoint** (e.g., `https://search-rag-opensearch-domain-xxxxx.us-east-1.es.amazonaws.com`)

#### Option B: Using AWS CLI

```bash
aws opensearch create-domain \
  --domain-name rag-opensearch-domain \
  --engine-version OpenSearch_2.11 \
  --cluster-config InstanceType=t3.small.search,InstanceCount=1 \
  --ebs-options EBSEnabled=true,VolumeType=gp3,VolumeSize=10 \
  --access-policies '{
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Principal": {"AWS": "*"},
      "Action": "es:*",
      "Resource": "arn:aws:es:us-east-1:ACCOUNT_ID:domain/rag-opensearch-domain/*"
    }]
  }'
```

**Note**: Replace `ACCOUNT_ID` with your AWS account ID.

Wait for domain creation (10-15 minutes). Get the endpoint:

```bash
aws opensearch describe-domain --domain-name rag-opensearch-domain --query 'DomainStatus.Endpoint' --output text
```

### 1.4 IAM Permissions

Ensure your IAM user/role has the following permissions:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "textract:DetectDocumentText",
        "textract:AnalyzeDocument"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream"
      ],
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/amazon.titan-embed-text-v1",
        "arn:aws:bedrock:*::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0"
      ]
    },
    {
      "Effect": "Allow",
      "Action": [
        "es:ESHttpGet",
        "es:ESHttpPost",
        "es:ESHttpPut",
        "es:ESHttpDelete",
        "es:ESHttpHead"
      ],
      "Resource": "arn:aws:es:*:*:domain/rag-opensearch-domain/*"
    }
  ]
}
```

---

## Step 2: Application Setup

### 2.1 Clone Repository

```bash
git clone <repository-url>
cd ChunkingStrategyEval_llamaindex
```

### 2.2 Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2.3 Install Dependencies

```bash
pip install -r requirements.txt
```

### 2.4 Configure Environment Variables

Create a `.env` file from the template:

```bash
cp .env.example .env
```

Edit `.env` with your AWS configuration:

```bash
# AWS Configuration
AWS_REGION=us-east-1
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here

# Amazon Bedrock Configuration
BEDROCK_EMBEDDING_MODEL_ID=amazon.titan-embed-text-v1
BEDROCK_LLM_MODEL_ID=anthropic.claude-3-sonnet-20240229-v1:0
BEDROCK_REGION=us-east-1

# Amazon Textract Configuration
TEXTRACT_REGION=us-east-1

# Amazon OpenSearch Configuration
OPENSEARCH_ENDPOINT=search-rag-opensearch-domain-xxxxx.us-east-1.es.amazonaws.com
OPENSEARCH_INDEX_NAME=rag-documents
OPENSEARCH_PORT=443
OPENSEARCH_USE_SSL=true

# Application Configuration
CHUNK_SIZE=512
CHUNK_OVERLAP=50
APP_HOST=0.0.0.0
APP_PORT=8000

# Data Directory
DATA_DIR=./data
```

**Important**: Replace `OPENSEARCH_ENDPOINT` with your actual OpenSearch endpoint (without `https://`).

---

## Step 3: Run the Application

### 3.1 Start the Server

```bash
python main.py
```

Or using uvicorn directly:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`

### 3.2 Access API Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## Step 4: Testing the API

### 4.1 Health Check

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:30:00",
  "services": {
    "textract": "initialized",
    "opensearch": "healthy",
    "bedrock_embeddings": "initialized",
    "bedrock_llm": "initialized",
    "rag_service": "initialized"
  }
}
```

### 4.2 Upload and Process PDF

```bash
curl -X POST "http://localhost:8000/load-pdf" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/your/document.pdf"
```

Response:
```json
{
  "success": true,
  "message": "PDF processed successfully",
  "filename": "document.pdf",
  "pages_processed": 5,
  "text_length": 12450,
  "document_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
}
```

**Save the `document_id` for the next steps.**

### 4.3 Index Document

```bash
curl -X POST "http://localhost:8000/index" \
  -H "accept: application/json" \
  -H "Content-Type: application/json" \
  -d '{
    "document_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "chunk_size": 512,
    "chunk_overlap": 50
  }'
```

Response:
```json
{
  "success": true,
  "message": "Document indexed successfully",
  "document_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "chunks_created": 25,
  "chunks_indexed": 25
}
```

### 4.4 Query the RAG System

```bash
curl -X POST "http://localhost:8000/query" \
  -H "accept: application/json" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the main topic of the document?",
    "top_k": 5,
    "similarity_threshold": 0.7
  }'
```

Response:
```json
{
  "success": true,
  "query": "What is the main topic of the document?",
  "answer": "Based on the document, the main topic is...",
  "sources": [
    {
      "content": "Relevant text chunk...",
      "score": 0.89,
      "metadata": {
        "filename": "document.pdf",
        "page_count": 5,
        "document_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
      }
    }
  ],
  "processing_time": 2.34
}
```

---

## Step 5: Production Deployment

### 5.1 Using Docker (Optional)

Create `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:

```bash
docker build -t rag-api .
docker run -p 8000:8000 --env-file .env rag-api
```

### 5.2 Deploy to AWS EC2

1. Launch EC2 instance (t3.medium or larger)
2. Install Python and dependencies
3. Clone repository and configure
4. Run with systemd or supervisor
5. Configure security groups for port 8000

### 5.3 Deploy to AWS ECS/Fargate

1. Build Docker image
2. Push to ECR
3. Create ECS task definition
4. Deploy to Fargate cluster

---

## Troubleshooting

### OpenSearch Connection Issues

- Verify the endpoint is correct (without `https://`)
- Check security groups/network ACLs
- Verify IAM permissions for OpenSearch access

### Bedrock Model Access

- Ensure models are enabled in Bedrock console
- Check region availability
- Verify IAM permissions

### Textract Errors

- Ensure PDF is valid and not corrupted
- Check file size limits (< 5MB for synchronous API)
- Verify IAM permissions

---

## Cost Considerations

- **Amazon Textract**: ~$1.50 per 1,000 pages
- **Amazon Bedrock**: Pay per token (varies by model)
- **Amazon OpenSearch**: Based on instance hours and storage
- **Data Transfer**: Standard AWS data transfer rates

---

## Monitoring and Logs

Application logs are written to stdout. For production:

1. Configure CloudWatch Logs
2. Set up CloudWatch alarms for errors
3. Monitor OpenSearch cluster health
4. Track Bedrock API usage

---

## Security Best Practices

1. Use IAM roles instead of access keys when possible
2. Enable VPC for OpenSearch
3. Use secrets manager for sensitive credentials
4. Enable encryption at rest and in transit
5. Implement API authentication (JWT, API keys)
6. Rate limiting for production APIs

---

## Support

For issues or questions:
- Check application logs
- Review AWS service quotas
- Verify IAM permissions
- Check AWS service health dashboard
