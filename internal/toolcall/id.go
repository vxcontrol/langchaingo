package toolcall

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"regexp"
)

func NewID() string {
	random := make([]byte, 12)
	_, _ = rand.Read(random)
	return "call_" + hex.EncodeToString(random)
}

var refusedInID = regexp.MustCompile(`[^a-zA-Z0-9_-]`)

// SpelledID writes the id of another vendor in the characters Claude and Bedrock take.
func SpelledID(id string) string {
	if spelled := refusedInID.ReplaceAllString(id, "_"); spelled != id {
		return spelled + digestOf(id)
	}
	return id
}

func ShortenedID(id string, limit int) string {
	if len(id) <= limit {
		return id
	}
	digest := digestOf(id)
	return id[:limit-len(digest)] + digest
}

// digestOf keeps two ids apart that read the same once they are changed.
func digestOf(id string) string {
	sum := sha256.Sum256([]byte(id))
	return "_" + hex.EncodeToString(sum[:4])
}
