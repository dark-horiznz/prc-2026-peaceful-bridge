import urllib.request
import json

base_url = 'https://datacomp.opensky-network.org/api/competitions/bb3693e1-26bc-4a9e-8619-4fe78b4eab0c/leaderboard'
cursor = None
rank = 1
found = False

print("Fetching leaderboard...")
while True:
    url = base_url + ('?cursor=' + cursor if cursor else '')
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        resp = urllib.request.urlopen(req)
        data = json.loads(resp.read().decode('utf-8'))
    except Exception as e:
        print('Error:', e)
        break

    for entry in data.get('items', []):
        if entry.get('teamName') == 'peaceful-bridge':
            print(f"Team: {entry.get('teamName')}, Rank: {rank}, Score: {entry.get('score')}")
            found = True
            break
        rank += 1
        
    if found or not data.get('nextCursor'):
        break
    cursor = data['nextCursor']

if not found:
    print('Team peaceful-bridge not found in the leaderboard.')
