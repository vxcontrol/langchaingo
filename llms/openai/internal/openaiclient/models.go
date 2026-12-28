package openaiclient

import (
	"context"
	"encoding/json"
	"net/http"

	"github.com/vxcontrol/langchaingo/internal/vendorerr"
)

// GetJSON decodes the JSON the API answers to a GET on suffix, a path under the
// base URL.
func (c *Client) GetJSON(ctx context.Context, suffix string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.buildURL(suffix, ""), http.NoBody)
	if err != nil {
		return vendorerr.Unsent(err)
	}
	c.setHeaders(req)
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return sanitizeHTTPError(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return statusError(resp)
	}
	return json.NewDecoder(resp.Body).Decode(out)
}
