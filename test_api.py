"""
Test script for the Identity Risk Scoring API
"""
import requests
import json

# Test health endpoint
print("Testing /health endpoint...")
try:
    response = requests.get("http://127.0.0.1:8000/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "="*60)
print("Testing /score endpoint...")

# Test score endpoint with example data
test_data = {
    "failedLoginAttempts": 1,
    "accessFrequency": 2,
    "loginConsistency": 10,
    "deviceConsistency": 0,
    "accessLocationConsistency": 0,
    "dwellTime": 217.58,
    "mouseMovements": 274.25,
    "scrollBehavior": 149.62,
    "incidentReports": 5,
    "passwordResets": 3,
    "sessionDuration": "1:16:01",
    "mfaEnabled": 1,
    "failedTransactions": 7,
    "accessToSensitiveData": 1
}

try:
    response = requests.post("http://127.0.0.1:8000/score", json=test_data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "="*60)
print("Testing root endpoint...")
try:
    response = requests.get("http://127.0.0.1:8000/")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"Error: {e}")
