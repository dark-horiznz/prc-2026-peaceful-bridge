import urllib.request
for path in ['/api/openapi', '/q/openapi', '/api/openapi.json', '/openapi.json', '/api/swagger.json', '/q/openapi?format=json']:
    try:
        url = 'https://datacomp.opensky-network.org' + path
        print("Trying", url)
        resp = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}))
        if resp.getcode() == 200:
            print('Found spec at:', path)
            with open('openapi.json', 'wb') as f:
                f.write(resp.read())
            break
    except Exception as e:
        pass
