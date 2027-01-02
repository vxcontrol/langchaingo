package googleai

import (
	"context"
	"fmt"
	"strings"

	"github.com/vxcontrol/langchaingo/internal/vendorerr"
)

// ListModels returns the model ids the endpoint serves, with the resource
// prefix stripped so the names match the ones callers pass as a model.
func (g *GoogleAI) ListModels(ctx context.Context) ([]string, error) {
	var ids []string
	for model, err := range g.client.Models.All(ctx) {
		if err != nil {
			return nil, fmt.Errorf("googleai: list models: %w", vendorerr.Unsent(err))
		}
		if model == nil {
			continue
		}
		id := model.Name
		if idx := strings.LastIndex(id, "models/"); idx != -1 {
			id = id[idx+len("models/"):]
		}
		if id != "" {
			ids = append(ids, id)
		}
	}
	return ids, nil
}
