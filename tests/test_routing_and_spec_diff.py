from routing import route_query
from openapi_diff import compare

def test_routes_oauth():
    assert route_query("Why am I getting 401 unauthorized? token expired") == "oauth_specialist"
def test_routes_rate_limit():
    assert route_query("API returns 429 too many requests") == "rate_limit_specialist"
def test_routes_webhook():
    assert route_query("Webhook events are duplicated") == "webhook_specialist"
def test_openapi_detects_removed_endpoint_and_required_param():
    old={"paths":{"/users":{"get":{"parameters":[],"responses":{"200":{}}}},"/jobs":{"post":{"parameters":[],"responses":{"200":{}}}}}}
    new={"paths":{"/users":{"get":{"parameters":[{"in":"query","name":"tenant","required":True}],"responses":{"200":{}}}}}}
    changes=compare(old,new)
    kinds={c["type"] for c in changes}
    assert "removed_endpoint" in kinds
    assert "new_required_parameter" in kinds
