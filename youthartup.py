import os
import sys
import json
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from ddgs import DDGS


load_dotenv()

NVIDIA_NIM_API_KEY = os.getenv("NVIDIA_NIM_API_KEY")
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")

NIM_MODEL = "meta/llama-3.1-8b-instruct"
NIM_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

DEFAULT_SEARCH_RADIUS = 1000
MAX_COMPETITORS = 10
MAX_REVIEWS_PER_COMPETITOR = 5



def validate_api_keys():
    missing = []
    
    if not NVIDIA_NIM_API_KEY or NVIDIA_NIM_API_KEY == "your_nvidia_nim_api_key_here":
        missing.append("NVIDIA_NIM_API_KEY")
    
    if not GOOGLE_MAPS_API_KEY or GOOGLE_MAPS_API_KEY == "your_google_maps_api_key_here":
        missing.append("GOOGLE_MAPS_API_KEY")
    
    if missing:
        print("=" * 60)
        print("  ERROR: Missing Required API Keys")
        print("=" * 60)
        print()
        print("The following environment variables are not set:")
        for key in missing:
            print(f"  - {key}")
        print()
        print("Instructions:")
        print("  1. Copy .env.example to .env")
        print("  2. Add your API keys to the .env file")
        print()
        print("Get your keys at:")
        print("  - NVIDIA NIM: https://build.nvidia.com/")
        print("  - Google Maps: https://console.cloud.google.com/apis/credentials")
        print("=" * 60)
        sys.exit(1)



def call_nim(prompt: str, system_prompt: str = None, temperature: float = 0.3) -> str:
    messages = []
    
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    
    messages.append({"role": "user", "content": prompt})
    
    headers = {
        "Authorization": f"Bearer {NVIDIA_NIM_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": NIM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 4096
    }
    
    response = requests.post(NIM_API_URL, headers=headers, json=payload, timeout=90)
    response.raise_for_status()
    
    message = response.json()["choices"][0]["message"]
    content = message.get("content")
    
    if not content:
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        content = reasoning
    
    return content


def parse_json_response(response_text: str) -> dict:
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass
    
    import re
    json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response_text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    
    json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response_text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass
    
    raise ValueError(f"Could not parse JSON from response: {response_text[:200]}...")


def extract_location(query: str) -> dict:
    system = """You are a location parser. Extract business type and location from user queries.
Return ONLY valid JSON with no additional text or explanation."""
    
    prompt = f"""Parse this business query into JSON with these exact fields:
- business_type: the type of business (e.g., "coffee shop", "restaurant", "gym")
- location_name: the specific area/district (e.g., "Kadıköy", "Manhattan")
- city: the city name (e.g., "Istanbul", "New York")
- country: the country name (e.g., "Turkey", "USA")

Query: {query}

Return ONLY valid JSON in this format:
{{"business_type": "...", "location_name": "...", "city": "...", "country": "..."}}"""
    
    response = call_nim(prompt, system)
    return parse_json_response(response)



def geocode_location(location_name: str, city: str, country: str) -> tuple:
    address = f"{location_name}, {city}, {country}"
    
    url = "https://maps.googleapis.com/maps/api/geocode/json"
    params = {
        "address": address,
        "key": GOOGLE_MAPS_API_KEY
    }
    
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    
    data = response.json()
    
    if data["status"] != "OK" or not data.get("results"):
        raise ValueError(f"Could not geocode location: {address}")
    
    coords = data["results"][0]["geometry"]["location"]
    return coords["lat"], coords["lng"]



def competitor_agent(location: dict) -> list:
    lat, lng = geocode_location(
        location["location_name"],
        location["city"],
        location["country"]
    )
    
    type_mapping = {
        "coffee shop": "cafe",
        "cafe": "cafe",
        "restaurant": "restaurant",
        "bar": "bar",
        "pub": "bar",
        "gym": "gym",
        "fitness": "gym",
        "store": "store",
        "shop": "store",
        "bakery": "bakery",
        "hotel": "lodging",
        "hair salon": "hair_care",
        "dentist": "dentist",
        "clinic": "hospital"
    }
    
    business_lower = location["business_type"].lower()
    place_type = type_mapping.get(business_lower, "establishment")
    
    url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
    params = {
        "location": f"{lat},{lng}",
        "radius": DEFAULT_SEARCH_RADIUS,
        "type": place_type,
        "key": GOOGLE_MAPS_API_KEY
    }
    
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    
    data = response.json()
    
    if data["status"] not in ("OK", "ZERO_RESULTS"):
        raise ValueError(f"Google Places API error: {data['status']}")
    
    competitors = []
    for place in data.get("results", [])[:MAX_COMPETITORS]:
        competitors.append({
            "name": place.get("name", "Unknown"),
            "rating": place.get("rating", 0),
            "total_reviews": place.get("user_ratings_total", 0),
            "place_id": place.get("place_id", ""),
            "location": place.get("geometry", {}).get("location", {}),
            "vicinity": place.get("vicinity", "")
        })
    
    return competitors



def sentiment_agent(competitors: list) -> dict:
    all_reviews = []
    
    for comp in competitors[:5]:
        if not comp.get("place_id"):
            continue
        
        try:
            url = "https://maps.googleapis.com/maps/api/place/details/json"
            params = {
                "place_id": comp["place_id"],
                "fields": "reviews",
                "key": GOOGLE_MAPS_API_KEY
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code != 200:
                continue
            
            data = response.json()
            reviews = data.get("result", {}).get("reviews", [])
            
            for review in reviews[:MAX_REVIEWS_PER_COMPETITOR]:
                all_reviews.append({
                    "competitor": comp["name"],
                    "text": review.get("text", ""),
                    "rating": review.get("rating", 3),
                    "time": review.get("time", 0)
                })
        
        except Exception as e:
            continue
    
    if not all_reviews:
        return {
            "overall_sentiment": "neutral",
            "common_complaints": ["No reviews available for analysis"],
            "common_praises": ["No reviews available for analysis"],
            "sentiment_score": 0.5,
            "total_reviews_analyzed": 0
        }
    
    reviews_text = "\n".join([
        f"- [{r['competitor']}] ({r['rating']} stars): {r['text'][:300]}"
        for r in all_reviews[:20]
    ])
    
    system = """You are a customer sentiment analyst. Analyze Google Maps reviews
and extract key themes. Return ONLY valid JSON with no additional text."""
    
    prompt = f"""Analyze these Google Maps reviews from {len(competitors)} competing businesses:

{reviews_text}

Provide a sentiment analysis with these fields:
- overall_sentiment: "positive", "negative", or "mixed"
- common_complaints: list of top 3 customer complaints
- common_praises: list of top 3 customer praises
- sentiment_score: a number from 0.0 to 1.0 (1.0 = very positive)

Return ONLY valid JSON:
{{"overall_sentiment": "...", "common_complaints": ["...", "...", "..."], "common_praises": ["...", "...", "..."], "sentiment_score": 0.X}}"""
    
    try:
        response = call_nim(prompt, system)
        result = parse_json_response(response)
        result["total_reviews_analyzed"] = len(all_reviews)
        return result
    except Exception as e:
        return {
            "overall_sentiment": "mixed",
            "common_complaints": ["Analysis unavailable"],
            "common_praises": ["Analysis unavailable"],
            "sentiment_score": 0.5,
            "total_reviews_analyzed": len(all_reviews)
        }



def financial_research_agent(location: dict) -> dict:
    city = location["city"]
    country = location["country"]
    business = location["business_type"]
    
    queries = [
        f"average commercial rent per square meter {city} {country} 2025",
        f"cost to open {business} {city} {country}",
        f"small business startup costs {country} average"
    ]
    
    search_results = []
    
    try:
        with DDGS() as ddgs:
            for query in queries:
                try:
                    results = ddgs.text(query, max_results=3)
                    search_results.extend(results)
                except Exception as e:
                    continue
    except Exception as e:
        pass
    
    snippets = []
    for r in search_results[:10]:
        title = r.get("title", "")
        body = r.get("body", "")[:200]
        if title or body:
            snippets.append(f"- {title}: {body}")
    
    snippets_text = "\n".join(snippets) if snippets else "No web search results available."
    
    system = """You are a financial analyst specializing in small business costs.
Return ONLY valid JSON with numeric values in USD."""
    
    prompt = f"""Based on these web search results about opening a {business} in {city}, {country}:

{snippets_text}

Estimate these costs in USD (use reasonable estimates if data is unavailable):
- monthly_rent_per_sqm: average monthly rent per square meter
- setup_cost: total initial setup cost (licenses, permits, renovation)
- equipment_cost: essential equipment cost
- monthly_operating: monthly operating costs (staff, utilities, supplies)
- estimated_monthly_revenue: realistic monthly revenue estimate

Return ONLY valid JSON with numeric values (no currency symbols):
{{"monthly_rent_per_sqm": 0, "setup_cost": 0, "equipment_cost": 0, "monthly_operating": 0, "estimated_monthly_revenue": 0}}"""
    
    try:
        response = call_nim(prompt, system, temperature=0.2)
        result = parse_json_response(response)
        
        for key in result:
            if isinstance(result[key], str):
                import re
                result[key] = float(re.sub(r'[^\d.]', '', result[key]) or 0)
        
        return result
    
    except Exception as e:
        return {
            "monthly_rent_per_sqm": 50,
            "setup_cost": 50000,
            "equipment_cost": 20000,
            "monthly_operating": 15000,
            "estimated_monthly_revenue": 25000
        }



def aggregate_results(competitors: list, sentiment: dict, financial: dict) -> dict:
    num_competitors = len(competitors)
    competitor_score = max(0, 33 - (num_competitors * 5))
    
    if num_competitors == 0:
        avg_rating = 0
        sentiment_score = 0
    else:
        avg_rating = sum(c.get("rating", 3) for c in competitors) / num_competitors
        sentiment_score = max(0, min(33, ((avg_rating - 1.0) / 4.0) * 33))
    
    setup_cost = financial.get("setup_cost", 50000)
    financial_score = max(0, min(34, 34 - (setup_cost / 5000)))
    
    total_score = competitor_score + sentiment_score + financial_score
    
    return {
        "total_score": round(total_score),
        "competitor_score": round(competitor_score),
        "sentiment_score": round(sentiment_score),
        "financial_score": round(financial_score),
        "num_competitors": num_competitors,
        "avg_rating": round(avg_rating, 1),
        "setup_cost_estimate": setup_cost
    }



def generate_report(
    location: dict,
    competitors: list,
    sentiment: dict,
    financial: dict,
    score_data: dict
) -> str:
    score = score_data["total_score"]
    
    if score >= 80:
        verdict = "Excellent Opportunity"
    elif score >= 60:
        verdict = "Good Opportunity"
    elif score >= 40:
        verdict = "Moderate Opportunity"
    elif score >= 20:
        verdict = "Challenging"
    else:
        verdict = "Not Recommended"
    
    report = f"""# Business Feasibility Report

**Query:** Open a {location['business_type']} in {location['location_name']}, {location['city']}
**Overall Score:** {score}/100 - **{verdict}**

---

## Score Breakdown

| Factor | Score | Max | Notes |
|--------|-------|-----|-------|
| Competitor Density | {score_data['competitor_score']} | 33 | {'Low competition' if score_data['competitor_score'] > 20 else 'Moderate competition' if score_data['competitor_score'] > 10 else 'High competition'} |
| Market Sentiment | {score_data['sentiment_score']} | 33 | Avg rating: {score_data['avg_rating']}/5.0 |
| Financial Viability | {score_data['financial_score']} | 34 | Setup: ${score_data['setup_cost_estimate']:,.0f} |
| **Total** | **{score}** | **100** | **{verdict}** |

---

## Location Overview

- **Business Type:** {location['business_type'].title()}
- **Location:** {location['location_name']}, {location['city']}, {location['country']}
- **Competitors Found:** {score_data['num_competitors']} within {DEFAULT_SEARCH_RADIUS}m radius

---

## Competitor Analysis

| # | Name | Rating | Reviews | Distance |
|---|------|--------|---------|----------|
"""
    
    for i, comp in enumerate(competitors[:10], 1):
        name = comp['name'][:35] + ('...' if len(comp['name']) > 35 else '')
        rating = comp.get('rating', 'N/A')
        reviews = comp.get('total_reviews', 0)
        vicinity = comp.get('vicinity', '')[:25]
        report += f"| {i} | {name} | {rating} | {reviews:,} | {vicinity} |\n"
    
    if not competitors:
        report += "| - | No competitors found | - | - | - |\n"
    
    report += f"""
---

## Customer Sentiment Analysis

**Overall Sentiment:** {sentiment.get('overall_sentiment', 'N/A').title()}
**Reviews Analyzed:** {sentiment.get('total_reviews_analyzed', 0)}
**Sentiment Score:** {sentiment.get('sentiment_score', 0):.1%} positive

### Common Customer Complaints
"""
    
    for complaint in sentiment.get('common_complaints', []):
        report += f"- {complaint}\n"
    
    report += "\n### Common Customer Praises\n"
    
    for praise in sentiment.get('common_praises', []):
        report += f"- {praise}\n"
    
    report += f"""
---

## Financial Estimates (USD)

| Category | Estimate |
|----------|----------|
| Monthly Rent (per sqm) | ${financial.get('monthly_rent_per_sqm', 0):,.0f} |
| Initial Setup Cost | ${financial.get('setup_cost', 0):,.0f} |
| Equipment Cost | ${financial.get('equipment_cost', 0):,.0f} |
| Monthly Operating Cost | ${financial.get('monthly_operating', 0):,.0f} |
| Est. Monthly Revenue | ${financial.get('estimated_monthly_revenue', 0):,.0f} |

**Break-even Estimate:** {financial.get('setup_cost', 0) / max(financial.get('estimated_monthly_revenue', 1) - financial.get('monthly_operating', 1), 1):.0f} months

---

## Recommendations

"""
    
    recommendations = []
    
    if score_data['num_competitors'] > 5:
        recommendations.append(
            "High competition detected ({0} competitors). Consider differentiating "
            "with unique offerings, niche focus, or superior customer experience.".format(
                score_data['num_competitors']
            )
        )
    elif score_data['num_competitors'] < 3:
        recommendations.append(
            "Low competition in the area. This could indicate strong market opportunity "
            "or limited demand. Conduct additional market research."
        )
    
    if score_data['avg_rating'] < 3.5:
        recommendations.append(
            "Low competitor ratings ({0}/5.0) suggest quality gaps in the market. "
            "Focus on superior service to capture dissatisfied customers.".format(
                score_data['avg_rating']
            )
        )
    elif score_data['avg_rating'] > 4.2:
        recommendations.append(
            "High competitor ratings ({0}/5.0) indicate quality expectations. "
            "You'll need significant differentiation or equal quality to compete.".format(
                score_data['avg_rating']
            )
        )
    
    if sentiment.get('common_complaints'):
        top_complaint = sentiment['common_complaints'][0]
        recommendations.append(
            "Key opportunity: Address the common complaint - '{0}'. "
            "Solving this could differentiate your business.".format(top_complaint)
        )
    
    if financial.get('setup_cost', 0) > 100000:
        recommendations.append(
            "High setup costs (${0:,.0f}). Consider phased investment, "
            "seeking local partnerships, or starting with a smaller footprint.".format(
                financial['setup_cost']
            )
        )
    
    if financial.get('estimated_monthly_revenue', 0) < financial.get('monthly_operating', 0):
        recommendations.append(
            "Warning: Estimated revenue is below operating costs. "
            "Carefully validate demand before proceeding."
        )
    
    recommendations.append("Conduct on-site research during peak and off-peak hours.")
    recommendations.append("Consult with local business owners about seasonal patterns.")
    recommendations.append("Review local regulations and permit requirements.")
    
    for i, rec in enumerate(recommendations, 1):
        report += f"{i}. {rec}\n"
    
    report += f"""
---

## Methodology

- **Competitor Data:** Google Maps Places API (1km radius)
- **Sentiment Analysis:** Google Maps Reviews + NVIDIA NIM LLM classification
- **Financial Data:** DuckDuckGo web search + NVIDIA NIM extraction
- **Scoring:** Weighted composite (Competitor 33% + Sentiment 33% + Financial 34%)

---

*Report generated by YouthartUp Multi-Agent BI System*
*Timestamp: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    return report



def main():
    print("=" * 60)
    print("  YouthartUp - Multi-Agent Business Intelligence System")
    print("=" * 60)
    print()
    
    validate_api_keys()
    
    query = input("Enter your business query: ").strip()
    if not query:
        print("ERROR: No query provided.")
        sys.exit(1)
    
    print(f"\nAnalyzing: {query}")
    print("-" * 60)
    
    print("[1/5] Parsing location from query...")
    try:
        location = extract_location(query)
        print(f"  -> Business: {location['business_type']}")
        print(f"  -> Location: {location['location_name']}, {location['city']}, {location['country']}")
    except Exception as e:
        print(f"  ERROR: Failed to parse query: {e}")
        sys.exit(1)
    
    print("[2/5] Running agents...")
    
    competitors = []
    sentiment = {}
    financial = {}
    
    with ThreadPoolExecutor(max_workers=3) as executor:
        print("  -> Fetching competitors from Google Maps...")
        competitors_future = executor.submit(competitor_agent, location)
        
        try:
            competitors = competitors_future.result()
            print(f"  -> Found {len(competitors)} competitors")
        except Exception as e:
            print(f"  WARNING: Competitor search failed: {e}")
            competitors = []
        
        sentiment_future = None
        financial_future = None
        
        if competitors:
            print("  -> Analyzing review sentiment...")
            sentiment_future = executor.submit(sentiment_agent, competitors)
        
        print("  -> Researching financial data...")
        financial_future = executor.submit(financial_research_agent, location)
        
        if sentiment_future:
            try:
                sentiment = sentiment_future.result()
                print(f"  -> Analyzed {sentiment.get('total_reviews_analyzed', 0)} reviews")
            except Exception as e:
                print(f"  WARNING: Sentiment analysis failed: {e}")
                sentiment = {
                    "overall_sentiment": "unknown",
                    "common_complaints": ["Analysis failed"],
                    "common_praises": ["Analysis failed"],
                    "sentiment_score": 0.5,
                    "total_reviews_analyzed": 0
                }
        
        if financial_future:
            try:
                financial = financial_future.result()
                print(f"  -> Estimated setup cost: ${financial.get('setup_cost', 0):,.0f}")
            except Exception as e:
                print(f"  WARNING: Financial research failed: {e}")
                financial = {
                    "monthly_rent_per_sqm": 50,
                    "setup_cost": 50000,
                    "equipment_cost": 20000,
                    "monthly_operating": 15000,
                    "estimated_monthly_revenue": 25000
                }
    
    print("[3/5] Agents completed successfully")
    
    print("[4/5] Calculating feasibility score...")
    score_data = aggregate_results(competitors, sentiment, financial)
    print(f"  -> Total Score: {score_data['total_score']}/100")
    print(f"     - Competitor: {score_data['competitor_score']}/33")
    print(f"     - Sentiment: {score_data['sentiment_score']}/33")
    print(f"     - Financial: {score_data['financial_score']}/34")
    
    print("[5/5] Generating report...")
    report = generate_report(location, competitors, sentiment, financial, score_data)
    
    print("\n" + "=" * 60)
    print(report)
    
    output_file = "feasibility_report.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report)
    
    print(f"\nReport saved to: {output_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()
