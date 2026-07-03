# IBM Granite Shopping Agent 🛒

An **Agentic AI Shopping Assistant** powered by **IBM Granite Models**, **Langflow**, and **IBM Orchestrate** that helps users make smart purchasing decisions.

---

## 🎯 Features

### Core Capabilities
✅ **Smart Product Search** — Aggregates products from multiple e-commerce sources  
✅ **Intelligent Comparison** — Compares products based on price, features, ratings, sustainability  
✅ **Review Analysis** — Summarises reviews and detects fake reviews using IBM Granite LLM  
✅ **Price Intelligence** — Predicts best time to buy based on 90-day price trends  
✅ **Shopping Alerts** — Proactive notifications for price drops and target prices  
✅ **Multimodal Input** — Supports text, voice (speech-to-text), and image (Granite Vision)  
✅ **Sustainability Scoring** — Prioritises eco-friendly products  
✅ **Wishlist Management** — Track products and get alerts when prices drop  
✅ **Personalised Dashboard** — Streamlit UI with price charts, comparisons, and trending products  

### Agent Architecture
- **LangChain ReAct Agent** with IBM Granite 13B Instruct
- **7 LangChain Tools**: search, compare, review analysis, price trends, alerts, wishlist, trending
- **Explainable AI**: Every recommendation includes reasoning and confidence scores
- **Langflow Integration**: Orchestrate complex multi-agent workflows
- **IBM Orchestrate**: Connect to SaaS apps and automation workflows

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env`:
```ini
WATSONX_API_KEY=your_ibm_watsonx_api_key
WATSONX_PROJECT_ID=your_project_id
WATSONX_URL=https://us-south.ml.cloud.ibm.com

GRANITE_LLM_MODEL=ibm/granite-13b-instruct-v2
GRANITE_EMBEDDING_MODEL=ibm/slate-125m-english-rtrvr
GRANITE_VISION_MODEL=ibm/granite-vision-3-2-2b

LANGFLOW_API_URL=http://localhost:7860
ORCHESTRATE_API_URL=https://api.ibm.com/orchestrate/v1
```

### 3. Run the Agent

#### CLI Mode (single query)
```bash
python shopping_agent/main.py query --query "Find noise-cancelling headphones under $300"
```

#### API Server Mode (REST API)
```bash
python shopping_agent/main.py api
```
Docs available at: `http://localhost:8000/docs`

#### Dashboard Mode (Streamlit UI)
```bash
python shopping_agent/main.py dashboard
```
Dashboard available at: `http://localhost:8501`

---

## 📁 Project Structure

```
shopping_agent/
├── config.py              # Centralised settings (env vars, constants)
├── granite_client.py      # IBM Granite / watsonx.ai wrapper
├── models.py              # Pydantic domain models
├── agent/
│   ├── shopping_agent.py  # Main LangChain agent orchestrator
│   ├── tools.py           # LangChain tools (search, compare, alerts, etc.)
│   └── prompts.py         # System & few-shot prompts
├── services/
│   ├── product_service.py # Product aggregation & normalisation
│   ├── review_service.py  # Review summarisation & fake detection
│   ├── price_service.py   # Price trends, prediction, alerts
│   └── multimodal.py      # Voice + image input processing
├── langflow_client.py     # Langflow pipeline trigger client
├── orchestrate_client.py  # IBM Orchestrate integration
├── dashboard.py           # Streamlit personalised dashboard
├── api.py                 # FastAPI REST surface
└── main.py                # Entry point (CLI / server / dashboard)
```

---

## 🔧 API Endpoints

| Method | Endpoint              | Description                          |
|--------|-----------------------|--------------------------------------|
| POST   | `/query`              | Main agent query (text/voice/image)  |
| POST   | `/preferences`        | Update user preferences              |
| GET    | `/preferences/{user}` | Retrieve user preferences            |
| GET    | `/wishlist/{user}`    | Get user wishlist                    |
| POST   | `/wishlist/add`       | Add product to wishlist              |
| POST   | `/wishlist/remove`    | Remove product from wishlist         |
| GET    | `/alerts/{user}`      | Get user alerts                      |
| POST   | `/alerts/create`      | Create shopping alert                |
| GET    | `/trending`           | Get trending products                |
| GET    | `/health`             | Health check                         |

---

## 🎨 Dashboard Features

### 1. Product Search
- Multi-source search with filters (category, budget, brand)
- Sort by relevance, price, or rating
- Sustainability scores

### 2. Product Comparison
- Side-by-side matrix with winner selection
- Granite-powered reasoning

### 3. Review Analysis
- Sentiment summary (pros/cons)
- Fake review detection with % and flags
- Confidence scores

### 4. Price Trends
- 90-day price history charts
- Buy-time prediction ("Now" / "Wait N days")
- Target price alerts

### 5. Wishlist & Alerts
- Track favourite products
- Get notified when prices drop

### 6. Trending Products
- Real-time popular items by category

---

## 🧠 How It Works

### Agent Flow

1. **Input Processing** (multimodal)
   - Text: Direct query
   - Voice: SpeechRecognition → text
   - Image: Granite Vision → product description

2. **LangChain ReAct Agent**
   - Receives query + user preferences
   - Plans tool execution (search → compare → review → trend)
   - Iterates until answer is complete

3. **Tool Execution**
   - `search_products`: Multi-source aggregation
   - `compare_products`: Granite-powered comparison
   - `analyse_reviews`: Summarisation + fake detection
   - `get_price_trend`: 90-day history + prediction
   - `create_shopping_alert`: Price-drop notifications
   - `manage_wishlist`: Add/remove/view
   - `get_trending_products`: Popular items

4. **Recommendation Synthesis**
   - Granite generates reasoning for each product
   - Assigns confidence scores
   - Suggests alternatives

5. **Output**
   - Structured `AgentOutput` with answer, recommendations, trends, alerts
   - Explains reasoning for transparency

---

## 🔌 Integration Points

### IBM Granite Models
- **LLM**: `ibm/granite-13b-instruct-v2` (reasoning, comparison, review analysis)
- **Embeddings**: `ibm/slate-125m-english-rtrvr` (semantic search)
- **Vision**: `ibm/granite-vision-3-2-2b` (product image analysis)

### Langflow
- Orchestrate complex multi-agent workflows
- Connect via REST API (`langflow_client.py`)

### IBM Orchestrate
- Trigger automation skills (e.g. send email alerts)
- Invoke workflows for cross-app coordination
- Example: `send_price_alert` skill

---

## 📊 Mock Data

The system includes realistic mock product data with:
- 10+ product catalogue items (headphones, TVs, shoes, appliances, etc.)
- Multi-retailer pricing (Amazon, Walmart, BestBuy, Target, eBay)
- 90-day price history with simulated sales events
- Mock reviews (positive, negative, fake)

**In production**: Replace `product_service.py` mock functions with real scrapers or retailer APIs (Amazon PA-API, Walmart Open API, BestBuy API).

---

## 🧪 Testing

Run tests (once implemented):
```bash
pytest tests/ -v
```

---

## 📦 Dependencies

Key libraries:
- **IBM watsonx.ai** — IBM Granite models
- **LangChain** — Agent orchestration
- **FastAPI** — REST API
- **Streamlit** — Dashboard UI
- **Plotly** — Price trend charts
- **SpeechRecognition** — Voice input
- **pytesseract** — OCR fallback

See [`requirements.txt`](requirements.txt) for full list.

---

## 🛡️ Security & Privacy

- API keys stored in `.env` (never commit!)
- User preferences isolated per `user_id`
- No personally identifiable information (PII) logged
- CORS enabled for dashboard frontend

---

## 🚧 Future Enhancements

- [ ] Real e-commerce API integrations (Amazon PA-API, Shopify, etc.)
- [ ] Redis caching for product & review data
- [ ] PostgreSQL / SQLite for persistent user data
- [ ] IBM Watson Speech-to-Text (replace Google STT)
- [ ] Push notifications (email, SMS, Slack) via IBM Orchestrate
- [ ] Multi-language support
- [ ] A/B testing for recommendation strategies
- [ ] User feedback loop for continuous learning

---

## 📄 License

MIT License — See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

Built with:
- **IBM Granite** — State-of-the-art LLM for enterprise AI
- **Langflow** — Visual workflow orchestration
- **IBM Orchestrate** — Automation-first integration platform
- **LangChain** — The agent framework
- **Streamlit** — Rapid UI prototyping

---

## 📞 Support

For questions or issues:
- Open a GitHub issue
- Contact: [your-email@example.com]

---

**Powered by IBM Granite 🤖 | Built with ❤️**
