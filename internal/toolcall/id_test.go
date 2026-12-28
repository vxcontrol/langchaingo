package toolcall

import (
	"regexp"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestAChangedIDStaysTheSameEverywhereAndApartFromTheOneItReadsLike(t *testing.T) {
	t.Parallel()

	taken := regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)
	assert.Equal(t, SpelledID("lookup:4"), SpelledID("lookup:4"))
	assert.NotEqual(t, SpelledID("lookup:4"), SpelledID("lookup_4"))
	assert.NotEqual(t, SpelledID("lookup:4"), SpelledID("lookup.4"))
	assert.Regexp(t, taken, SpelledID("функция lookup:4"))
	assert.Equal(t, "toolu_01A-b", SpelledID("toolu_01A-b"))

	long := strings.Repeat("a", 64)
	assert.Equal(t, long, ShortenedID(long, 64))
	assert.Len(t, ShortenedID(long+"b", 64), 64)
	assert.NotEqual(t, ShortenedID(long+"b", 64), ShortenedID(long+"c", 64))
}
