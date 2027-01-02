package imageutil

import (
	"context"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strings"

	"github.com/vxcontrol/langchaingo/httputil"
)

func DownloadImageData(ctx context.Context, url string) (string, []byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", nil, fmt.Errorf("failed to fetch image from url: %w", err)
	}
	resp, err := httputil.DefaultClient.Do(req)
	if err != nil {
		return "", nil, fmt.Errorf("failed to fetch image from url: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return "", nil, fmt.Errorf("failed to fetch image from url: %s", resp.Status)
	}

	urlData, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", nil, fmt.Errorf("failed to read image bytes: %w", err)
	}
	if len(urlData) == 0 {
		return "", nil, fmt.Errorf("url does not point to an image: empty body (%s)", resp.Status)
	}

	header := resp.Header.Get("Content-Type")
	mediaType, _, err := mime.ParseMediaType(header)
	if err != nil || !strings.HasPrefix(mediaType, "image/") {
		mediaType, _, _ = mime.ParseMediaType(http.DetectContentType(urlData))
	}
	subtype, isImage := strings.CutPrefix(mediaType, "image/")
	if !isImage {
		return "", nil, fmt.Errorf("url does not point to an image: content type %q, content sniffed as %q",
			header, mediaType)
	}

	return subtype, urlData, nil
}
