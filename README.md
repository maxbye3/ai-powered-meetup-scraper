# Meetup Event Scraper with Together.ai

A Python application that scrapes Meetup events and extracts structured data using Together.ai's Llama 3 8B Instruct Lite model.

## Features

- 🔍 Search Meetup events by keywords and location
- 🤖 AI-powered data extraction using Together.ai's cost-effective Llama model
- 📊 Structured JSON output with event details
- 💰 Optimized for Together.ai's free trial ($5 credit = ~50M tokens)

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Get Together.ai API Key

1. Sign up at [api.together.ai](https://api.together.ai/)
2. Get your API key from the dashboard
3. You'll receive $5 in free trial credits!

### 3. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` and add your API key:
```
TOGETHER_API_KEY=your_actual_api_key_here
```

## Usage

### Run the Test App

```bash
python meetup_scraper.py
```

This will search for "react" events in "london" by default.

### Customize Search

```python
from meetup_scraper import scrape_meetup_events

# Search for Python events in New York
events = scrape_meetup_events("python", "new-york")

# Search for JavaScript events in San Francisco  
events = scrape_meetup_events("javascript", "san-francisco")
```

## Output Format

The app returns a JSON array of events:

```json
[
  {
    "name": "React Meetup: Building Modern UIs",
    "date": "2024-10-15",
    "time": "18:30",
    "location": "London Tech Hub, 123 Tech Street"
  },
  {
    "name": "Advanced React Patterns Workshop", 
    "date": "2024-10-20",
    "time": "14:00",
    "location": "WeWork London"
  }
]
```

## Cost Efficiency

- **Together.ai Llama 3 8B**: $0.10 per 1M tokens
- **$5 trial credit**: Process ~50M tokens
- **Much cheaper than OpenAI**: 300x cost savings vs GPT-4!

## Troubleshooting

### Common Issues

1. **Missing API Key**: Make sure your `.env` file has the correct `TOGETHER_API_KEY`
2. **Network Errors**: Check your internet connection and try again
3. **JSON Parse Errors**: The AI sometimes returns malformed JSON - the app will show the raw response for debugging

### Getting Help

- Check Together.ai documentation: [docs.together.ai](https://docs.together.ai/)
- Verify your API key works at [api.together.ai](https://api.together.ai/)

## License

MIT License - feel free to use and modify!
