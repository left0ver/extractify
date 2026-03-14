import requests

token = "eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI3MjAwODc2MyIsInJvbCI6IlJPTEVfUkVHSVNURVIiLCJpc3MiOiJPcGVuWExhYiIsImlhdCI6MTc2NTc5MjU1MCwiY2xpZW50SWQiOiJsa3pkeDU3bnZ5MjJqa3BxOXgydyIsInBob25lIjoiMTgyMTQ5ODk3NjkiLCJvcGVuSWQiOm51bGwsInV1aWQiOiJiZDY2NWFhNS1lN2I1LTQyYWQtOGViYS0yODhjNjJlMTU1NTAiLCJlbWFpbCI6IiIsImV4cCI6MTc2NzAwMjE1MH0.6uA7mlf2vrIzS2tKuk6nV3eTUswrZgOQrjgLkYpFSJgBJ1ziGwL99Yl3lz3YRvfFA6tdk3ghhOsZdrhqGqXhNw"

batch_id = "35037ce7-5374-4b7d-b0bc-bd726af8e96c"
url = f"https://mineru.net/api/v4/extract-results/batch/{batch_id}"
header = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {token}"
}

res = requests.get(url, headers=header)
print(res.status_code)
print(res.json())
print(res.json()["data"])
