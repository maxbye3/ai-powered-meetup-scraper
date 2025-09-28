import os
import requests
from langchain_together import Together
from dotenv import load_dotenv
import json
from datetime import datetime, date

# Load environment variables
load_dotenv()

# Configuration - Change city and keywords here
SEARCH_KEYWORDS = "irish"
SEARCH_LOCATION = "washington, dc" 
# chicago, il

def scrape_meetup_events(keywords=SEARCH_KEYWORDS, location=SEARCH_LOCATION, try_variations=True):
    """
    Scrape Meetup events and extract structured data using Together.ai's Llama model
    
    Args:
        keywords (str): Search keywords for events
        location (str): Location to search in
        try_variations (bool): Whether to try multiple keyword variations
    
    Returns:
        list: Extracted events as JSON list
    """
    
    # 1. Check if API key is set
    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        raise ValueError("TOGETHER_API_KEY not found in environment variables. Please set it in your .env file.")
    
    # Generate keyword variations for better results
    if try_variations:
        keyword_variations = generate_keyword_variations(keywords)
        print(f"🔍 Searching for '{keywords}' events in {location}...")
        print(f"📝 Will try variations: {', '.join(keyword_variations[:3])}...")
    else:
        keyword_variations = [keywords]
        print(f"🔍 Searching for '{keywords}' events in {location}...")
    
    all_events = []
    
    for search_keywords in keyword_variations[:3]:  # Limit to first 3 variations
        print(f"\n🔍 Trying: '{search_keywords}'...")
        events = scrape_single_search(search_keywords, location, api_key)
        all_events.extend(events)
        
        if len(all_events) >= 10:  # Stop if we have enough events
            break
    
    # Remove duplicates and return
    unique_events = remove_duplicates(all_events)
    print(f"\n✅ Found {len(unique_events)} unique events total!")
    return unique_events

def generate_keyword_variations(keywords):
    """Generate multiple keyword variations for Irish events"""
    variations = [keywords]  # Original keywords
    
    # Irish-specific variations
    if "irish" in keywords.lower():
        variations.extend([
            f"{keywords} dance",
            f"{keywords} pub",
            f"{keywords} music", 
            f"{keywords} culture",
            f"{keywords} heritage",
            "celtic",
            "st patrick",
            "irish traditional",
            "irish folk"
        ])
    else:
        # Generic variations for other topics
        variations.extend([
            f"{keywords} meetup",
            f"{keywords} group",
            f"{keywords} events"
        ])
    
    return variations

def scrape_single_search(keywords, location, api_key):
    """Scrape events for a single keyword search"""
    
    # 2. Fetch page HTML with future events filter
    try:
        # Use Meetup search URL with future events filter
        # eventType=upcoming filters to future events only
        url = f"https://www.meetup.com/find/events/?keywords={keywords}&location={location}&radius=100&source=EVENTS&eventType=upcoming"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        html = response.text
        print(f"✅ Successfully fetched HTML ({len(html)} characters)")
    except requests.RequestException as e:
        print(f"❌ Error fetching page: {e}")
        return []

    # 3. Create the prompt
    prompt = f"""Extract ONLY REAL events related to "{keywords}" from this Meetup HTML. Return ONLY a JSON array with no duplicates.

CRITICAL RULES:
- ONLY extract events that are clearly visible in the HTML content
- DO NOT create, invent, or hallucinate any events
- DO NOT use fake addresses like "123 Main St, Anytown, USA"
- DO NOT use generic placeholders like "TBD" for locations
- If you don't see any real Irish events in the HTML, return an empty array: []
- Only include events in or near "{location}"

Format: [{{"name": "Event Name", "date": "YYYY-MM-DD", "time": "HH:MM", "location": "Real Address or Venue Name", "neighborhood": "Real Neighborhood", "city": "Real City"}}]

Rules:
- Return ONLY events related to "{keywords}"
- CRITICAL: Prioritize FUTURE events (dates from today onwards) - put them FIRST
- Return MAXIMUM 3 events to keep response short but ideally 10 UNIQUE events
- NO duplicate events (same name and date)
- Extract REAL addresses and venue names from the HTML
- Use actual neighborhood names from the HTML
- If no relevant events found, return []
- Dates: YYYY-MM-DD format
- Times: HH:MM format
- Keep responses SHORT and CONCISE

HTML:
{html[:4000]}

JSON:"""

    # 4. Initialize Together.ai LLM with Llama 3 8B Instruct Lite
    print("🤖 Initializing Together.ai Llama model...")
    llm = Together(
        model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",  # Working model
        temperature=0,
        max_tokens=1024,  # Reduced to prevent truncation
        api_key=api_key
    )

    # 5. Process with AI
    try:
        print("🔄 Processing HTML with AI model...")
        result = llm.invoke(prompt)
        
        print("🎯 Raw AI response:")
        print(result)
        print("\n" + "="*50 + "\n")
        
        # 6. Parse JSON response
        try:
            # Clean up the response - extract first valid JSON array
            result_clean = result.strip()
            
            # Remove markdown code blocks
            if '```' in result_clean:
                result_clean = result_clean.split('```')[0]
            
            # Find first JSON array
            import re
            json_match = re.search(r'\[.*?\]', result_clean, re.DOTALL)
            if json_match:
                result_clean = json_match.group(0)
            else:
                # Fallback: take everything before first newline that contains extra text
                lines = result_clean.split('\n')
                result_clean = lines[0].strip()
            
            # Try to repair truncated JSON
            result_clean = repair_truncated_json(result_clean)
            
            events = json.loads(result_clean)
            print(f"✅ Found {len(events)} events for '{keywords}'")
            return events
        except json.JSONDecodeError as e:
            print(f"❌ Error parsing JSON response: {e}")
            print("Cleaned response:", result_clean[:200])
            return []
            
    except Exception as e:
        print(f"❌ Error processing with AI: {e}")
        return []

def repair_truncated_json(json_str):
    """Attempt to repair a truncated JSON string"""
    # Remove any trailing incomplete content
    json_str = json_str.strip()
    
    # If it doesn't end with ], try to close it
    if not json_str.endswith(']'):
        # Find the last complete object by looking for complete key-value pairs
        last_complete_object = json_str.rfind('}')
        if last_complete_object != -1:
            # Check if this object is complete (has all required fields)
            object_start = json_str.rfind('{', 0, last_complete_object)
            if object_start != -1:
                object_content = json_str[object_start:last_complete_object + 1]
                # If it looks like a complete event object, close the array
                if '"name"' in object_content and '"date"' in object_content:
                    json_str = json_str[:last_complete_object + 1] + ']'
                else:
                    # If incomplete, try to find a previous complete object
                    # Look backwards for complete objects
                    objects = []
                    start = 0
                    while True:
                        obj_start = json_str.find('{', start)
                        if obj_start == -1:
                            break
                        obj_end = json_str.find('}', obj_start)
                        if obj_end == -1:
                            break
                        obj_content = json_str[obj_start:obj_end + 1]
                        if '"name"' in obj_content and '"date"' in obj_content:
                            objects.append(obj_content)
                        start = obj_end + 1
                    
                    if objects:
                        json_str = '[' + ','.join(objects) + ']'
                    else:
                        json_str = '[]'
            else:
                json_str = '[]'
        else:
            # If no complete objects, return empty array
            json_str = '[]'
    
    return json_str

def filter_future_events(events):
    """Filter out past events, keep only future events"""
    future_events = []
    today = date.today()
    
    for event in events:
        event_date_str = event.get('date', '')
        if event_date_str and event_date_str != 'TBD':
            try:
                # Parse date in YYYY-MM-DD format
                event_date = datetime.strptime(event_date_str, '%Y-%m-%d').date()
                if event_date >= today:
                    future_events.append(event)
                else:
                    print(f"⏰ Skipping past event: {event.get('name', 'Unknown')} on {event_date_str}")
            except ValueError:
                # If date format is invalid, keep the event (might be a future date in different format)
                future_events.append(event)
        else:
            # If no date or TBD, keep the event
            future_events.append(event)
    
    return future_events

def remove_duplicates(events):
    """Remove duplicate events based on name and date"""
    unique_events = []
    seen_events = set()
    
    for event in events:
        # Create a unique key for each event
        event_key = (event.get('name', ''), event.get('date', ''))
        if event_key not in seen_events:
            unique_events.append(event)
            seen_events.add(event_key)
    
    return unique_events

def main():
    """Main function to run the meetup scraper"""
    print("🚀 Meetup Event Scraper with Together.ai")
    print("="*40)
    
    # Test with configured keywords and location
    events = scrape_meetup_events()
    
    if events:
        print("\n📅 Extracted Events:")
        print("-" * 40)
        for i, event in enumerate(events, 1):
            print(f"{i}. {event.get('name', 'Unknown')}")
            print(f"   📅 Date: {event.get('date', 'TBD')}")
            print(f"   🕐 Time: {event.get('time', 'TBD')}")
            print(f"   📍 Location: {event.get('location', 'TBD')}")
            if event.get('neighborhood'):
                print(f"   🏘️  Neighborhood: {event.get('neighborhood', 'TBD')}")
            if event.get('city'):
                print(f"   🏙️  City: {event.get('city', 'TBD')}")
            print()
    else:
        print("❌ No events extracted. Check the logs above for errors.")

if __name__ == "__main__":
    main()
