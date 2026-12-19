// Package modelinfo keeps what a vendor's API reports about a model for a while,
// so a door asks the vendor at most once per model and TTL.
package modelinfo

import (
	"context"
	"fmt"
	"sync"
	"time"

	"golang.org/x/sync/singleflight"
)

const DefaultTTL = time.Hour

const lookupTimeout = 5 * time.Second

type entry[T any] struct {
	value T
	until time.Time
}

type Cache[T any] struct {
	ttl     time.Duration
	now     func() time.Time
	group   singleflight.Group
	mu      sync.Mutex
	entries map[string]entry[T]
}

func New[T any](ttl time.Duration) *Cache[T] {
	if ttl <= 0 {
		ttl = DefaultTTL
	}
	return &Cache[T]{ttl: ttl, now: time.Now, entries: map[string]entry[T]{}}
}

func (c *Cache[T]) Get(ctx context.Context, key string, lookup func(context.Context) (T, error)) T {
	value, _ := c.get(ctx, key, lookup, true)
	return value
}

func (c *Cache[T]) Lookup(ctx context.Context, key string, lookup func(context.Context) (T, error)) (T, error) {
	return c.get(ctx, key, lookup, false)
}

func (c *Cache[T]) get(
	ctx context.Context, key string, lookup func(context.Context) (T, error), rememberFailure bool,
) (T, error) {
	if c == nil {
		var zero T
		return zero, nil
	}
	last, hasLast, fresh := c.stored(key)
	if fresh {
		return last, nil
	}
	done := c.group.DoChan(key, func() (any, error) {
		if value, _, fresh := c.stored(key); fresh {
			return value, nil
		}
		lookupCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), lookupTimeout)
		defer cancel()
		value, err := withoutPanic(lookupCtx, lookup)
		c.mu.Lock()
		defer c.mu.Unlock()
		if err != nil {
			prev, hasPrev := c.entries[key]
			if rememberFailure {
				c.entries[key] = entry[T]{value: prev.value, until: c.now().Add(c.ttl)}
			}
			if hasPrev {
				return prev.value, nil
			}
			return prev.value, err
		}
		c.entries[key] = entry[T]{value: value, until: c.now().Add(c.ttl)}
		return value, nil
	})
	wait := lookupTimeout
	if deadline, ok := ctx.Deadline(); ok {
		wait = min(wait, time.Until(deadline)/2)
	}
	timer := time.NewTimer(wait)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return last, ctx.Err()
	case <-timer.C:
		if hasLast {
			return last, nil
		}
		if err := ctx.Err(); err != nil {
			return last, err
		}
		return last, context.DeadlineExceeded
	case result := <-done:
		value, _ := result.Val.(T)
		return value, result.Err
	}
}

// A vendor SDK may panic on a malformed answer, and singleflight runs the lookup in
// a goroutine of its own, out of reach of the caller's recover.
func withoutPanic[T any](ctx context.Context, lookup func(context.Context) (T, error)) (value T, err error) {
	defer func() {
		if cause := recover(); cause != nil {
			err = fmt.Errorf("model lookup panicked: %v", cause)
		}
	}()
	return lookup(ctx)
}

func (c *Cache[T]) stored(key string) (value T, known, fresh bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	e, ok := c.entries[key]
	return e.value, ok, ok && c.now().Before(e.until)
}
