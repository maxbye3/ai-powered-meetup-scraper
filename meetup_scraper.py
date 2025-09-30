import os
import requests
from langchain_together import Together
from dotenv import load_dotenv
import json
from datetime import datetime, date

# Load env vars
load_dotenv()

# Configuration - Change city and keywords here
SEARCH_KEYWORDS = "tech"
SEARCH_LOCATION = "washington, dc" 
# london, uk

def scrape_meetup_events(keywords=SEARCH_KEYWORDS, location=SEARCH_LOCATION, try_variations=True):
    """
    Scrape Meetup events and extract structured data using Together.ai's Llama 3 8B Instruct Lite model
    
    Args:
        keywords (str): Search keywords for events
        location (str): Location to search in
        try_variations (bool): Whether to try multiple keyword variations
    
    Returns:
        list: Extracted events as JSON list
    """
    
    # api key check
    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        raise ValueError("TOGETHER_API_KEY not found in environment variables. Please set it in your .env file.")
    
    # generate keyword variations for better results
    if try_variations:
        keyword_variations = generate_keyword_variations(keywords)
        print(f"Searching for '{keywords}' events in {location}...")
        print(f"Trying variations: {', '.join(keyword_variations[:3])}...")
    else:
        keyword_variations = [keywords]
        print(f"Searching for '{keywords}' events in {location}...")
    
    all_events = []
    
    for search_keywords in keyword_variations[:3]:  # limit to first 3 variations
        print(f"\n🔍 Trying: '{search_keywords}'...")
        events = scrape_single_search(search_keywords, location, api_key)
        all_events.extend(events)
        
        if len(all_events) >= 10:  # only need 10 events
            break
    
    # remove duplicates and return
    unique_events = remove_duplicates(all_events)
    print(f"\n✅ Found {len(unique_events)} unique events total!")
    return unique_events

def generate_keyword_variations(keywords):
    """Generate multiple keyword variations for tech events"""
    variations = [keywords]  # Original keywords
    
    # Tech-specific variations
    if any(tech_word in keywords.lower() for tech_word in ["tech", "programming", "coding", "software", "developer", "react", "javascript", "python", "ai", "machine learning"]):
        variations.extend([
            f"{keywords} meetup",
            f"{keywords} group",
            f"{keywords} events",
            f"{keywords} react",
            f"{keywords} node",
            "javascript",
            "ai",
            "ui/ux",
            "react",
            "nodejs",
            "web development",
            "machine learning",
            "mobile development",
            "startup",
            "entrepreneurship",
            "typescript",
            "vue",
            "angular",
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
    
    # fetch page HTML with future events filter
    try:
      
        
        url = f"https://www.meetup.com/find/events/?keywords={keywords}&location={location}&radius=100&source=EVENTS&eventType=upcoming" # eventType=upcoming filters to future events only doesn't work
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
{html[:12000]}

JSON:"""

    # initialize Together.ai LLM
    print("🤖 Initializing Together.ai Llama model...")
    llm = Together(
        model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature=0,
        max_tokens=2042,  
        api_key=api_key
    )

    # process with AI
    try:
        result = llm.invoke(prompt)
        print("Raw AI response:")
        print(result)
        print("\n" + "="*50 + "\n")
        
        # parse JSON response
        try:
            # clean up the response - extract first valid JSON array
            result_clean = result.strip()
            
            # remove markdown code blocks
            if '```' in result_clean:
                result_clean = result_clean.split('```')[0]
            
            import re           
            json_match = re.search(r'\[.*?\]', result_clean, re.DOTALL)
            if json_match:  # find first JSON array
                result_clean = json_match.group(0)
            else:
                # fallback: take everything before first newline that contains extra text
                lines = result_clean.split('\n')
                result_clean = lines[0].strip()
            
            # try to repair truncated JSON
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
    # remove any trailing incomplete content
    json_str = json_str.strip()
    
    # if it doesn't end with ], try to close it
    if not json_str.endswith(']'):
        # find the last complete object by looking for complete key-value pairs
        last_complete_object = json_str.rfind('}')
        if last_complete_object != -1:
            object_start = json_str.rfind('{', 0, last_complete_object)
            if object_start != -1:
                object_content = json_str[object_start:last_complete_object + 1]
                # if it looks like a complete event object, close the array
                if '"name"' in object_content and '"date"' in object_content:
                    json_str = json_str[:last_complete_object + 1] + ']'
                else:
                    # if incomplete, try to find a previous complete object
                    # look backwards for complete objects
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
            # if no complete objects, return empty array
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
                # parse date in YYYY-MM-DD format
                event_date = datetime.strptime(event_date_str, '%Y-%m-%d').date()
                if event_date >= today:
                    future_events.append(event)
                else:
                    print(f"⏰ Skipping past event: {event.get('name', 'Unknown')} on {event_date_str}")
            except ValueError:
                # if date format is invalid, keep the event (might be a future date in different format)
                future_events.append(event)
        else:
            # if no date or TBD, keep the event
            future_events.append(event)
    
    return future_events

def remove_duplicates(events):
    """Remove duplicate events based on name only (same event on different days is considered duplicate)"""
    unique_events = []
    seen_events = set()
    
    for event in events:
        # create a unique key for each event based on name only
        event_key = event.get('name', '').strip().lower()
        if event_key and event_key not in seen_events:
            unique_events.append(event)
            seen_events.add(event_key)
    
    return unique_events

def main():
    """Main function to run the meetup scraper"""
    print("Meetup Event Scraper with Together.ai")
    print("="*40)
    
    # test with configured keywords and location
    events = scrape_meetup_events()
    
    if events:
        print("\n Extracted Events:")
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
