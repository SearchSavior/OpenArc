package client

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestDoSendsJSONAndAuth(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer k" || r.Header.Get("Content-Type") != "application/json" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		var body map[string]any
		json.NewDecoder(r.Body).Decode(&body)
		json.NewEncoder(w).Encode(map[string]any{"echo": body["model_name"], "path": r.URL.Path})
	}))
	defer srv.Close()

	c := New(srv.URL + "/")
	c.APIKey = "k"
	resp, err := c.Post(context.Background(), "/openarc/unload", map[string]string{"model_name": "m"})
	if err != nil || !resp.OK() {
		t.Fatal(err, resp)
	}
	var out map[string]string
	if err := resp.JSON(&out); err != nil || out["echo"] != "m" || out["path"] != "/openarc/unload" {
		t.Fatal(out, err)
	}
}

func TestOrderedObjectKeepsOrder(t *testing.T) {
	kvs, err := OrderedObject([]byte(`{"z": 1, "a": {"x": 2}, "m": "s"}`))
	if err != nil {
		t.Fatal(err)
	}
	if len(kvs) != 3 || kvs[0].Key != "z" || kvs[1].Key != "a" || kvs[2].Key != "m" {
		t.Fatalf("%v", kvs)
	}
	if _, err := OrderedObject([]byte(`[1]`)); err == nil {
		t.Fatal("array accepted")
	}
}
